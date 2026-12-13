'''
    Another ExpertChoiceMoE implementation based on https://github.com/swiss-ai/MoE
    Calculate gate score in each batch
    full parallel version with einsum
    faster but higher memory usage
    This is the implementation we most recommend.
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.pamoe_layers.mamba_expert import MambaExpert
from models.pamoe_layers.pamoe_utils import cal_prior_loss_ce, get_x_cos_similarity, FeedForwardNetwork


class PAMoE(nn.Module):
    """
    This is the MoE implementation that uses the expert choice method from
    https://arxiv.org/pdf/2202.09368v2.pdf.
    """

    def __init__(self,
                 dim: int,
                 num_expert_extra: int,
                 num_expert_proto: int = 4,
                 capacity_factor: float = 1.0,
                 out_dim=None,
                 ffn_mult=2,
                 dropout=0.1,
                 moe_softmax_order='softmax_topk',
                 expert_types=None,
                 expert_type_proto='mlp',
                 expert_type_extra='mlp',
                 expert_ffn_mults=None,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 mamba_dropout=0.0,
                 mamba_d_states=None,
                 mamba_d_convs=None,
                 mamba_expands=None,
                 mamba_depths=None,
                 mamba_orders=None,
                 routing_tau=1.0,
                 *args,
                 **kwargs,
                 ):
        super().__init__()
        print('init pamoe_inbatch')

        self.num_expert_proto = num_expert_proto
        self.num_expert_extra = num_expert_extra
        self.n_experts = num_expert_extra + num_expert_proto
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_dropout = mamba_dropout
        self.expert_types = self._expand_expert_types(expert_types, expert_type_proto, expert_type_extra)
        self.expert_ffn_mults = self._expand_expert_ffn_mults(expert_ffn_mults, ffn_mult)
        self.mamba_d_states = self._expand_expert_values(mamba_d_states, mamba_d_state, 'mamba_d_states')
        self.mamba_d_convs = self._expand_expert_values(mamba_d_convs, mamba_d_conv, 'mamba_d_convs')
        self.mamba_expands = self._expand_expert_values(mamba_expands, mamba_expand, 'mamba_expands')
        self.mamba_depths = self._expand_expert_values(mamba_depths, 1, 'mamba_depths')
        self.mamba_orders = self._expand_expert_values(mamba_orders, 'global', 'mamba_orders')
        self.routing_tau = float(routing_tau)
        if self.routing_tau <= 0:
            raise ValueError(f'routing_tau must be > 0, got {self.routing_tau}')
        self.experts = nn.ModuleList(
            [
                self.build_expert(
                    dim,
                    expert_idx=i,
                    mult=self.expert_ffn_mults[i],
                    out_dim=out_dim,
                    dropout=dropout,
                    expert_type=self.expert_types[i],
                )
                for i in range(self.n_experts)
            ]
        )

        self.router = nn.Linear(dim, self.n_experts, bias=False)
        self.capacity_factor = capacity_factor
        self.softmax_order = moe_softmax_order

    def forward(self, inputs: torch.Tensor, return_expert_info: bool = False):
        # Input shape: [batch_size, sequence_length, embed_dim]
        batch_size, seq_len, embed_dim = inputs.shape
        tokens_per_batch = seq_len
        top_k = max(1, int(self.capacity_factor * tokens_per_batch / self.n_experts))

        # Compute routing logits: [b, t, e] (e = num_experts)
        router_logits = self.router(inputs)
        router_logits_scaled = router_logits / self.routing_tau

        # Calculate routing weights and select top-k tokens per expert within each batch
        if self.softmax_order == "softmax_topk":
            probs = F.softmax(router_logits_scaled, dim=-1)  # [b, t, e]
            # Transpose to [b, e, t] for top-k selection per expert
            weights, selected_tokens = torch.topk(probs.transpose(1, 2), top_k, dim=2)  # [b, e, top_k]
        elif self.softmax_order == "topk_softmax":
            # Select top-k logits first, then apply softmax
            weights, selected_tokens = torch.topk(router_logits_scaled.transpose(1, 2), top_k, dim=2)
            weights = F.softmax(weights, dim=-1)
        else:
            raise ValueError(f"Unsupported softmax order: {self.softmax_order}")

        # FULLBAG_SPARSE_DISPATCH_V1: exact gather/scatter, no dense P
        # Flattening keeps the original batch-major, expert-major, top-k order.
        # torch.gather accumulates input gradients for tokens used by experts.
        batch_idx = torch.arange(batch_size, device=inputs.device).view(-1, 1, 1)
        expert_idx = torch.arange(self.n_experts, device=inputs.device).view(1, -1, 1)
        selected_flat = selected_tokens.reshape(batch_size, self.n_experts * top_k)
        selected_flat_expanded = selected_flat.unsqueeze(-1).expand(-1, -1, embed_dim)
        x_in_reshaped = torch.gather(inputs, 1, selected_flat_expanded).view(
            batch_size, self.n_experts, top_k, embed_dim
        )
        experts_out = []
        for i in range(self.n_experts):
            # Extract expert inputs for all batches: [b, top_k, d]
            expert_input = x_in_reshaped[:, i].contiguous()
            experts_out.append(self.experts[i](expert_input))  # Apply expert network

        # expert outputs: [b, e, top_k, d]
        experts_out = torch.stack(experts_out, dim=1)

        # Same sum over expert/top-k contributions, without [B,E,K,N].
        weighted_outputs = (experts_out * weights.unsqueeze(-1)).reshape(
            batch_size, self.n_experts * top_k, embed_dim
        )
        results = inputs.new_zeros((batch_size, tokens_per_batch, embed_dim))
        results.scatter_add_(1, selected_flat_expanded, weighted_outputs)

        if not return_expert_info:
            return results.contiguous(), router_logits.contiguous()

        sparse_usage = torch.zeros(
            batch_size,
            tokens_per_batch,
            self.n_experts,
            device=inputs.device,
            dtype=weights.dtype,
        )
        sparse_usage[batch_idx.to(inputs.device), selected_tokens, expert_idx.to(inputs.device)] = weights
        expert_info = {
            'expert_outputs': experts_out.contiguous(),
            'selected_route_weights': weights.contiguous(),
            'selected_patch_indices': selected_tokens.contiguous(),
            'sparse_usage': sparse_usage.contiguous(),
        }
        return results.contiguous(), router_logits.contiguous(), expert_info

    def build_ffn(self, embed_dim, mult, out_dim, dropout=0.1):
        ffn_dim = int(embed_dim * mult)
        return FeedForwardNetwork(
            embed_dim,
            ffn_dim,
            out_dim=out_dim,
            activation_fn='gelu',
            dropout=dropout,
            layernorm_eps=1e-5,
            subln=True,
        )

    def build_expert(self, embed_dim, expert_idx, mult, out_dim, dropout, expert_type):
        expert_type = str(expert_type).lower()
        if expert_type in ['mlp', 'ffn', 'feedforward']:
            return self.build_ffn(embed_dim, mult=mult, out_dim=out_dim, dropout=dropout)
        if expert_type in ['mamba', 'mamba_ssm']:
            return MambaExpert(
                embed_dim,
                d_state=self.mamba_d_states[expert_idx],
                d_conv=self.mamba_d_convs[expert_idx],
                expand=self.mamba_expands[expert_idx],
                dropout=self.mamba_dropout,
                out_dim=out_dim,
                depth=self.mamba_depths[expert_idx],
            )
        raise ValueError(f'Unsupported expert_type: {expert_type}')

    def _expand_expert_types(self, expert_types, expert_type_proto, expert_type_extra):
        if expert_types is None:
            return [expert_type_proto] * self.num_expert_proto + [expert_type_extra] * self.num_expert_extra
        if isinstance(expert_types, str):
            return [expert_types] * self.n_experts
        if len(expert_types) == self.n_experts:
            return list(expert_types)
        raise ValueError(f'expert_types length {len(expert_types)} does not match n_experts {self.n_experts}')

    def _expand_expert_ffn_mults(self, expert_ffn_mults, ffn_mult):
        if expert_ffn_mults is None:
            return [ffn_mult] * self.n_experts
        if isinstance(expert_ffn_mults, (int, float)):
            return [expert_ffn_mults] * self.n_experts
        if len(expert_ffn_mults) == 2:
            return [expert_ffn_mults[0]] * self.num_expert_proto + [expert_ffn_mults[1]] * self.num_expert_extra
        if len(expert_ffn_mults) == self.n_experts:
            return list(expert_ffn_mults)
        raise ValueError(
            f'expert_ffn_mults length {len(expert_ffn_mults)} does not match n_experts {self.n_experts}'
        )

    def _expand_expert_values(self, values, default_value, value_name):
        if values is None:
            return [default_value] * self.n_experts
        if isinstance(values, (int, float, str)):
            return [values] * self.n_experts
        if len(values) == self.n_experts:
            return list(values)
        raise ValueError(f'{value_name} length {len(values)} does not match n_experts {self.n_experts}')


if __name__ == "__main__":
    prototypes = torch.randn((4, 1024)).cuda()

    x = torch.randn((3, 5000, 1024)).cuda()  # input instances

    num_experts_w_super = 4
    similarity_scores = get_x_cos_similarity(x, num_experts_w_super, prototypes)

    my_moe = PAMoE(dim=1024, num_expert_extra=2, num_expert_proto=num_experts_w_super, capacity_factor=1.5).cuda()

    out, x_gated = my_moe(x)
    print(out.shape, x_gated.shape)

    non_zero_mask = ~torch.all(out[0] == 0, dim=1)
    non_zero_indices = torch.where(non_zero_mask)[0]
    print(torch.sum(non_zero_mask))

    loss_pamoe = cal_prior_loss_ce(similarity_scores, x_gated, num_experts_w_super)
    print(loss_pamoe)
