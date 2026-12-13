import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.pamoe_layers.expert_graph import RoutingInducedExpertGraph
from models.pamoe_layers.pamoe import PAMoE


def _install_nystrom_fallback():
    if importlib.util.find_spec("nystrom_attention") is not None:
        return
    module = types.ModuleType("nystrom_attention")

    class NystromAttention(nn.Module):
        def __init__(self, dim, heads=8, dropout=0.0, **kwargs):
            super().__init__()
            self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        def forward(self, x):
            return self.attn(x, x, x, need_weights=False)[0]

    module.NystromAttention = NystromAttention
    sys.modules["nystrom_attention"] = module


def _count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def test_graph_module(device):
    torch.manual_seed(0)
    batch_size, num_experts, capacity, hidden_dim, num_patches = 2, 6, 4, 16, 12
    expert_outputs = torch.randn(batch_size, num_experts, capacity, hidden_dim, device=device, requires_grad=True)
    weights = torch.rand(batch_size, num_experts, capacity, device=device)
    weights[:, 2, :] = 0.0
    selected_indices = torch.randint(0, num_patches, (batch_size, num_experts, capacity), device=device)
    sparse_usage = torch.zeros(batch_size, num_patches, num_experts, device=device)
    for b_idx in range(batch_size):
        for expert_idx in range(num_experts):
            if expert_idx == 2:
                continue
            sparse_usage[b_idx, selected_indices[b_idx, expert_idx], expert_idx] = weights[b_idx, expert_idx]
    coords = torch.stack(
        torch.meshgrid(torch.arange(3, device=device), torch.arange(4, device=device), indexing="ij"),
        dim=-1,
    ).reshape(1, num_patches, 2).repeat(batch_size, 1, 1).float()

    for mode in ["route", "identity", "complete", "semantic", "spatial"]:
        module = RoutingInducedExpertGraph(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            num_heads=2,
            num_layers=1,
            dropout=0.0,
            adjacency_mode=mode,
        ).to(device)
        feature, diagnostics, logs = module(
            expert_outputs,
            weights,
            sparse_usage,
            selected_patch_indices=selected_indices,
            coords=coords,
        )
        loss = feature.square().mean()
        loss.backward(retain_graph=True)

        assert feature.shape == (batch_size, hidden_dim)
        assert diagnostics["adjacency"].shape == (batch_size, num_experts, num_experts)
        assert diagnostics["expert_pool_weights"].shape == (batch_size, num_experts)
        assert torch.isfinite(feature).all()
        assert torch.isfinite(diagnostics["adjacency"]).all()
        assert diagnostics["expert_valid_mask"][:, 2].logical_not().all()
        assert module.layers[0].q_proj.weight.grad is not None
        assert module.graph_beta_raw.grad is not None
        if mode == "identity":
            offdiag = diagnostics["adjacency"].clone()
            offdiag.diagonal(dim1=-2, dim2=-1).zero_()
            assert offdiag.sum() == 0
        print(f"graph_module {mode} ok", sorted(logs.keys()))


def test_pamoe_optional_return(device):
    torch.manual_seed(1)
    model = PAMoE(
        dim=8,
        num_expert_proto=4,
        num_expert_extra=2,
        capacity_factor=1.0,
        dropout=0.0,
    ).to(device)
    model.eval()
    x = torch.randn(2, 12, 8, device=device)
    old_out, old_logits = model(x)
    new_out, new_logits, info = model(x, return_expert_info=True)
    assert torch.allclose(old_out, new_out)
    assert torch.allclose(old_logits, new_logits)
    assert info["expert_outputs"].shape[:3] == info["selected_route_weights"].shape
    assert info["sparse_usage"].shape == (2, 12, 6)
    print("pamoe_optional_return ok", tuple(info["expert_outputs"].shape))


def test_transmil_graph(device, prototype_path):
    _install_nystrom_fallback()
    from models.models_demo.model_transmil_pamoe import transmil_pmoe

    torch.manual_seed(2)
    base_model = transmil_pmoe(
        n_classes=1,
        capacity_factor=1.0,
        num_expert_proto=4,
        num_expert_extra=2,
        prototype_pth=prototype_path,
        expert_type_proto="mlp",
        expert_type_extra="mlp",
        use_expert_interaction_graph=False,
    ).to(device)
    graph_model = transmil_pmoe(
        n_classes=1,
        capacity_factor=1.0,
        num_expert_proto=4,
        num_expert_extra=2,
        prototype_pth=prototype_path,
        expert_type_proto="mlp",
        expert_type_extra="mlp",
        use_expert_interaction_graph=True,
        expert_graph_num_heads=2,
        expert_graph_num_layers=1,
        expert_graph_dropout=0.0,
        expert_graph_adjacency_mode="spatial",
    ).to(device)
    graph_model.train()
    x = torch.randn(2, 17, 1024, device=device)
    coords = torch.arange(17, device=device).view(1, 17, 1).repeat(2, 1, 2)
    base_out = base_model(x, coords=coords)
    graph_out = graph_model(x, coords=coords)
    assert len(base_out) == 4
    assert len(graph_out) == 5
    _, logits, loss_pamoe, _, graph_aux = graph_out
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss_pamoe).all()
    assert graph_aux["diagnostics"]["adjacency"].shape == (2, 6, 6)
    (logits.square().mean() + loss_pamoe.mean()).backward()
    assert graph_model.layer1.ffn.router.weight.grad is not None
    assert graph_model.expert_graph.layers[0].q_proj.weight.grad is not None
    assert graph_model.expert_graph.graph_beta_raw.grad is not None
    assert graph_model.graph_gamma.grad is not None
    print("transmil_graph ok", "base_params", _count_params(base_model), "graph_params", _count_params(graph_model))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prototype_path", default="./prototypes/COAD.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    test_graph_module(device)
    test_pamoe_optional_return(device)
    test_transmil_graph(device, args.prototype_path)


if __name__ == "__main__":
    main()
