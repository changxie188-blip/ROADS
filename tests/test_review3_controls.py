"""CPU-only controls preflight; no data, GPU, or training jobs are accessed.

Run: python tests/test_review3_controls.py --source-root ORIGINAL_COPY
The patched code root is inferred from this file. ORIGINAL_COPY is read only.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact(a, b, what):
    if not torch.equal(a, b):
        raise AssertionError(f"{what}: max error={float((a-b).abs().max())}")


def loss_and_grad(fn, s, t, times, events, **kwargs):
    student = s.detach().clone().requires_grad_(True)
    teacher = t.detach().clone().requires_grad_(True)
    rng_before = torch.random.get_rng_state().clone()
    value, stats = fn(student, teacher, times, events, **kwargs)
    value.backward()
    exact(rng_before, torch.random.get_rng_state(), "loss RNG preservation")
    assert teacher.grad is None, "Teacher must be detached"
    return value.detach(), student.grad.detach().clone(), stats


def loss_tests(new, old):
    torch.manual_seed(20261025)
    count = 0
    for i in range(48):
        n = (1, 2, 8, 12)[i % 4]
        s, t = torch.randn(n), torch.randn(n)
        times = torch.randint(1, 6, (n,)).float()
        events = torch.randint(0, 2, (n,)).bool()
        kwargs = dict(pair_filter=("correct", "all", "censor_naive")[i % 3],
                      confidence_gamma=(0., 1., 2.)[i % 3],
                      min_pair_confidence=(0., .1, .99)[i % 3],
                      teacher_temperature=(.5, 1., 2.)[i % 3],
                      student_temperature=(1., 2.)[i % 2])
        got = loss_and_grad(new.pairwise_risk_distillation_loss, s, t, times, events, **kwargs)
        if old is not None:
            expected = loss_and_grad(old.pairwise_risk_distillation_loss, s, t, times, events, **kwargs)
            exact(got[0], expected[0], "default loss unchanged")
            exact(got[1], expected[1], "default gradient unchanged")
            assert got[2] == expected[2], "Default statistics changed"
        count += 1

    s = torch.tensor([.3, -.8, .9, -.2, 1.2, -.4, .5, .1])
    t = torch.tensor([1.6, .5, -.2, 2.0, -1.0, .8, .1, -.6])
    times = torch.tensor([1., 2., 2., 3., 4., 4., 5., 6.])
    events = torch.tensor([1, 1, 0, 1, 0, 1, 1, 0]).bool()
    mask, _ = new.build_comparable_pair_mask(times, events)
    q = torch.sigmoid(t[:, None] - t[None, :])
    conf = (2 * (q - .5).abs()).clamp(0., 1.)
    retained = mask & (q > .5) & (conf >= .1)
    assert retained.any()
    weights = conf[retained]
    hard, hard_grad, hard_stats = loss_and_grad(new.pairwise_risk_distillation_loss, s, t, times, events,
                                               target_mode="hard_teacher_matched")
    soft, _, soft_stats = loss_and_grad(new.pairwise_risk_distillation_loss, s, t, times, events)
    assert hard_stats == soft_stats, "Matched hard control changed retained pairs/statistics"
    manual_s = s.clone().requires_grad_(True)
    logits = (manual_s[:, None] - manual_s[None, :])[retained]
    manual = (weights * F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="none")).sum() / weights.sum()
    manual.backward()
    exact(hard, manual.detach(), "matched hard manual loss")
    exact(hard_grad, manual_s.grad, "matched hard manual gradient")
    assert not torch.equal(hard, soft), "Hard and soft targets should differ in this fixture"

    a = loss_and_grad(new.pairwise_risk_distillation_loss, s, t, times, events,
                      target_mode="hard_all_comparable")
    b = loss_and_grad(new.pairwise_risk_distillation_loss, s, -3*t, times, events,
                      target_mode="hard_all_comparable", min_pair_confidence=.999)
    exact(a[0], b[0], "all-comparable hard loss independent of teacher")
    exact(a[1], b[1], "all-comparable hard gradient independent of teacher")
    assert a[2]["distilled_pair_count"] == float(mask.sum())
    expected = F.softplus(-(s[:, None] - s[None, :])[mask]).mean()
    assert torch.allclose(a[0], expected, atol=1e-7, rtol=0)
    for mode in ("teacher_soft", "hard_teacher_matched", "hard_all_comparable"):
        z = loss_and_grad(new.pairwise_risk_distillation_loss, s, t, times, torch.zeros_like(events), target_mode=mode)
        exact(z[0], torch.tensor(0.), "event-free zero pair loss")
        exact(z[1], torch.zeros_like(s), "event-free zero pair gradient")
    for kwargs in ({"target_mode": "bad"}, {"target_mode": "hard_teacher_matched", "pair_filter": "all"},
                   {"target_mode": "hard_all_comparable", "pair_filter": "censor_naive"}):
        try:
            new.pairwise_risk_distillation_loss(s, t, times, events, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid configuration accepted: {kwargs}")
    return {"default_regression_cases": count, "original_compared": old is not None,
            "matched_hard_same_pairs_and_weights": True, "matched_hard_manual_gradient": True,
            "all_hard_teacher_independent": True, "all_hard_manual_loss": True,
            "event_free_pair_zero_all_modes": True, "teacher_detached_and_rng_unchanged": True}


def integration_test(root, losses):
    tree = ast.parse((root / "utils/core_funcs.py").read_text(encoding="utf-8"))
    wanted = {"_crsd_loss_modes", "_compute_crsd_global_loss"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert len(nodes) == 2
    scope = {"torch": torch}
    for name in ("censorship_to_event_indicator", "pairwise_risk_distillation_loss", "representation_distillation_loss", "crsd_warmup_factor"):
        scope[name] = getattr(losses, name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "core_funcs_selected", "exec"), scope)
    torch.manual_seed(20261025)
    s = torch.randn(8, 1, requires_grad=True)
    t = torch.randn(8, 1, requires_grad=True)
    emb = torch.randn(8, 4, requires_grad=True)
    temb = torch.randn(8, 4, requires_grad=True)
    args = SimpleNamespace(crsd_ablation_mode="crsd_full", crsd_pair_target_mode="hard_teacher_matched")
    total, stats = scope["_compute_crsd_global_loss"](s, t, emb, temb, torch.arange(8).float(),
        torch.ones(8), args, {}, 20, lambda S, c, event_time: S.sum()*0)
    total.backward()
    assert stats["crsd_distilled_pair_count"] == 0
    assert stats["crsd_repr_loss"] > 0 and stats["crsd_repr_lambda_effective"] == .05
    assert emb.grad is not None and float(emb.grad.abs().sum()) > 0
    assert t.grad is None and temb.grad is None
    return {"core_target_passthrough": True, "repr_active_when_pair_empty": True}


def graph_tests(new, old):
    kwargs = dict(hidden_dim=8, num_experts=3, num_heads=2, dropout=0.)
    torch.manual_seed(20261025)
    outputs = torch.randn(2, 3, 4, 8)
    weights = torch.rand(2, 3, 4)
    weights[1, 2] = 0
    usage = torch.rand(2, 10, 3)
    torch.manual_seed(42)
    route = new.RoutingInducedExpertGraph(**kwargs)
    if old is not None:
        torch.manual_seed(42)
        original = old.RoutingInducedExpertGraph(**kwargs)
        assert route.state_dict().keys() == original.state_dict().keys()
        for name, value in route.state_dict().items():
            exact(value, original.state_dict()[name], f"default graph init {name}")
        x1 = outputs.clone().requires_grad_(True)
        x2 = outputs.clone().requires_grad_(True)
        out1, diag1, log1 = route(x1, weights, usage)
        out2, diag2, log2 = original(x2, weights, usage)
        exact(out1, out2, "default graph forward")
        out1.square().sum().backward()
        out2.square().sum().backward()
        exact(x1.grad, x2.grad, "default graph input gradients")
        for (name1, p1), (name2, p2) in zip(route.named_parameters(), original.named_parameters()):
            assert name1 == name2
            assert (p1.grad is None) == (p2.grad is None)
            if p1.grad is not None:
                exact(p1.grad, p2.grad, f"default graph parameter gradient {name1}")

    content = new.RoutingInducedExpertGraph(**kwargs, use_route_bias=False)
    content.load_state_dict(route.state_dict(), strict=True)
    out1, _, logs = content(outputs, weights, usage)
    out2, _, _ = content(outputs, weights, usage.flip(1).roll(1, 2))
    exact(out1, out2, "content-only independent of routing adjacency")
    assert logs["expert_graph_beta_effective"].item() == 0.
    route_count = sum(p.numel() for p in route.parameters())
    content_count = sum(p.numel() for p in content.parameters())
    assert route_count == content_count
    assert content.graph_beta_raw.requires_grad, "Retain raw scalar parameter for state/count compatibility"

    learned = new.RoutingInducedExpertGraph(**kwargs, adjacency_mode="learned_symmetric")
    learned_count = sum(p.numel() for p in learned.parameters())
    assert learned_count - route_count == 3
    out1, diag1, _ = learned(outputs, weights, usage)
    out2, diag2, _ = learned(outputs, weights, torch.zeros_like(usage))
    exact(out1, out2, "learned edges independent of routing overlap")
    adjacency = diag1["adjacency"]
    exact(adjacency, adjacency.transpose(1, 2), "symmetric learned edges")
    exact(adjacency.diagonal(dim1=-2, dim2=-1), torch.zeros(2, 3), "zero diagonal")
    exact(adjacency[1, 2], torch.zeros(3), "invalid learned expert row masked")
    out1.square().sum().backward()
    grad = learned.learned_edge_logits.grad
    assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0
    return {"original_compared": old is not None, "default_state_forward_gradient_unchanged": old is not None,
            "content_only_same_parameter_count": True, "content_only_effective_beta_zero": True,
            "learned_edge_gradient_finite_nonzero": True, "learned_edges_symmetric_masked_route_independent": True,
            "learned_extra_parameters_3_experts": learned_count-route_count,
            "learned_extra_parameters_6_experts": 15}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.code_root.resolve()
    losses = load_module("review3_patched_losses", root / "utils/crsd_losses.py")
    graph = load_module("review3_patched_graph", root / "models/pamoe_layers/expert_graph.py")
    old_losses = old_graph = None
    if args.source_root:
        old_losses = load_module("review3_original_losses", args.source_root / "utils/crsd_losses.py")
        old_graph = load_module("review3_original_graph", args.source_root / "models/pamoe_layers/expert_graph.py")
    report = {"status": "PASS", "device": "cpu", "torch_version": torch.__version__,
              "losses": loss_tests(losses, old_losses), "integration": integration_test(root, losses),
              "graph": graph_tests(graph, old_graph), "sha256": {}}
    for name in ("utils/crsd_losses.py", "utils/core_funcs.py", "models/pamoe_layers/expert_graph.py"):
        report["sha256"][name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
