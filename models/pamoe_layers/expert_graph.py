import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_ADJACENCY_MODE_CODES = {
    "route": 0.0,
    "identity": 1.0,
    "complete": 2.0,
    "semantic": 3.0,
    "spatial": 4.0,
    "route_uniform": 5.0,
    "route_fixed_shuffle": 6.0,
    "learned_symmetric": 7.0,
}

_FIXED_ROUTE_SHUFFLE_SEED = 20261010


def _inverse_softplus(value):
    value = float(value)
    if value <= 0:
        raise ValueError(f"value must be > 0, got {value}")
    return math.log(math.expm1(value))


def _masked_mean(values, mask):
    mask = mask.to(dtype=values.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


class _ExpertGraphLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads=2, dropout=0.1, ffn_ratio=2.0):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        ffn_dim = max(hidden_dim, int(hidden_dim * ffn_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )

    def _split_heads(self, x):
        bsz, num_nodes, _ = x.shape
        return x.view(bsz, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        expert_tokens,
        adjacency,
        valid_mask,
        graph_beta,
        use_route_bias=True,
        hard_adjacency_mask=False,
    ):
        dtype = expert_tokens.dtype
        q = self._split_heads(self.q_proj(expert_tokens))
        k = self._split_heads(self.k_proj(expert_tokens))
        v = self._split_heads(self.v_proj(expert_tokens))

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if use_route_bias:
            scores = scores + graph_beta.to(dtype=dtype) * adjacency.unsqueeze(1).to(dtype=dtype)

        key_mask = valid_mask[:, None, None, :]
        query_mask = valid_mask[:, None, :, None]
        if hard_adjacency_mask:
            edge_mask = adjacency[:, None, :, :] > 0
            key_mask = key_mask & edge_mask
        neg_large = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~key_mask, neg_large)
        attention = torch.softmax(scores.float(), dim=-1).to(dtype=dtype)
        attention = attention.masked_fill(~key_mask, 0.0)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attention = attention.masked_fill(~query_mask, 0.0)
        attention = self.dropout(attention)

        updated = torch.matmul(attention, v)
        updated = updated.transpose(1, 2).contiguous().view(expert_tokens.shape)
        updated = self.out_proj(updated)
        updated = updated.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        expert_tokens = self.norm1(expert_tokens + self.dropout(updated))
        ffn_out = self.ffn(expert_tokens).masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        expert_tokens = self.norm2(expert_tokens + self.dropout(ffn_out))
        expert_tokens = expert_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        return expert_tokens


class RoutingInducedExpertGraph(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_experts=6,
        num_heads=2,
        dropout=0.1,
        beta_init=1.0,
        num_layers=1,
        ffn_ratio=2.0,
        pooling="attention",
        use_route_bias=True,
        use_identity_embedding=True,
        adjacency_mode="route",
        hard_adjacency_mask=False,
        detach_adjacency=False,
        shuffle_adjacency=False,
        eps=1e-8,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.num_layers = int(num_layers)
        self.pooling = str(pooling).lower()
        self.use_route_bias = bool(use_route_bias)
        self.use_identity_embedding = bool(use_identity_embedding)
        self.adjacency_mode = str(adjacency_mode).lower()
        self.hard_adjacency_mask = bool(hard_adjacency_mask) or self.adjacency_mode == "identity"
        self.detach_adjacency = bool(detach_adjacency)
        self.shuffle_adjacency = bool(shuffle_adjacency)
        if self.adjacency_mode == "route_fixed_shuffle" and self.shuffle_adjacency:
            raise ValueError("route_fixed_shuffle cannot be combined with stochastic shuffle_adjacency=True")
        self.eps = float(eps)

        self.expert_embeddings = nn.Parameter(torch.zeros(1, num_experts, hidden_dim))
        nn.init.normal_(self.expert_embeddings, std=0.02)
        self.graph_beta_raw = nn.Parameter(torch.tensor(_inverse_softplus(beta_init), dtype=torch.float32))
        if self.adjacency_mode == "learned_symmetric":
            # One free logit per unordered off-diagonal expert pair. This
            # deliberately uses no routing overlap and is static across
            # patients; content attention in every graph layer remains.
            self.learned_edge_logits = nn.Parameter(torch.zeros(num_experts * (num_experts - 1) // 2))
        self.layers = nn.ModuleList(
            [
                _ExpertGraphLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    ffn_ratio=ffn_ratio,
                )
                for _ in range(max(0, self.num_layers))
            ]
        )
        self.pool_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    @property
    def graph_beta(self):
        return F.softplus(self.graph_beta_raw)

    def _mask_adjacency(self, adjacency, valid_mask, zero_diagonal=True):
        adjacency = adjacency.clamp(0.0, 1.0).clone()
        if zero_diagonal:
            adjacency.diagonal(dim1=-2, dim2=-1).zero_()
        pair_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
        return adjacency.masked_fill(~pair_mask, 0.0)

    def _route_adjacency(self, sparse_usage, valid_mask):
        usage = sparse_usage.transpose(1, 2)
        usage_norm = usage / usage.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        adjacency = torch.matmul(usage_norm, usage_norm.transpose(-1, -2))
        return self._mask_adjacency(adjacency, valid_mask, zero_diagonal=True)

    def _semantic_adjacency(self, expert_tokens, valid_mask):
        tokens_norm = F.normalize(expert_tokens.float(), dim=-1, eps=self.eps)
        adjacency = torch.matmul(tokens_norm, tokens_norm.transpose(-1, -2)).to(dtype=expert_tokens.dtype)
        return self._mask_adjacency(adjacency, valid_mask, zero_diagonal=True)

    def _learned_symmetric_adjacency(self, sparse_usage, valid_mask):
        batch_size, _, num_experts = sparse_usage.shape
        row, col = torch.triu_indices(num_experts, num_experts, offset=1, device=sparse_usage.device)
        values = torch.sigmoid(self.learned_edge_logits).to(dtype=sparse_usage.dtype)
        adjacency = sparse_usage.new_zeros(batch_size, num_experts, num_experts)
        adjacency[:, row, col] = values
        adjacency[:, col, row] = values
        return self._mask_adjacency(adjacency, valid_mask, zero_diagonal=True)

    def _complete_adjacency(self, sparse_usage, valid_mask):
        batch_size, _, num_experts = sparse_usage.shape
        adjacency = torch.ones(batch_size, num_experts, num_experts, device=sparse_usage.device, dtype=sparse_usage.dtype)
        return self._mask_adjacency(adjacency, valid_mask, zero_diagonal=True)

    def _identity_adjacency(self, sparse_usage, valid_mask):
        batch_size, _, num_experts = sparse_usage.shape
        eye = torch.eye(num_experts, device=sparse_usage.device, dtype=sparse_usage.dtype).unsqueeze(0)
        adjacency = eye.expand(batch_size, -1, -1)
        pair_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
        return adjacency.masked_fill(~pair_mask, 0.0)

    def _fixed_shuffle_route_adjacency(self, adjacency, valid_mask):
        # This separate control keeps a fixed valid-expert label mapping.  It
        # does not permute the node tokens and does not consume the global RNG.
        # Existing shuffle_adjacency remains the original stochastic control.
        shuffled = []
        for b_idx in range(adjacency.shape[0]):
            valid_indices = torch.nonzero(valid_mask[b_idx], as_tuple=False).flatten()
            num_valid = valid_indices.numel()
            if num_valid > 1:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(_FIXED_ROUTE_SHUFFLE_SEED)
                perm = torch.randperm(num_valid, generator=generator, device="cpu")
                identity = torch.arange(num_valid, device="cpu")
                if torch.equal(perm, identity):
                    # Predefined fallback, independent of inputs or outcomes.
                    perm = identity.roll(1)
                full_perm = torch.arange(adjacency.shape[1], device=adjacency.device)
                full_perm[valid_indices] = valid_indices.index_select(0, perm.to(valid_indices.device))
                shuffled.append(adjacency[b_idx].index_select(0, full_perm).index_select(1, full_perm))
            else:
                shuffled.append(adjacency[b_idx])
        return torch.stack(shuffled, dim=0)

    def _spatial_adjacency(self, coords, selected_patch_indices, selected_route_weights, valid_mask, sparse_usage):
        if coords is None or selected_patch_indices is None:
            raise ValueError("expert_graph_adjacency_mode='spatial' requires coords and selected_patch_indices")

        batch_size, num_experts, capacity = selected_patch_indices.shape
        num_patches = coords.shape[1]
        safe_indices = selected_patch_indices.clamp(min=0, max=max(num_patches - 1, 0))
        coords_expanded = coords[:, None, :, :].expand(batch_size, num_experts, num_patches, coords.shape[-1])
        selected_coords = torch.gather(
            coords_expanded,
            dim=2,
            index=safe_indices.unsqueeze(-1).expand(-1, -1, -1, coords.shape[-1]),
        ).float()

        coord_valid = (selected_coords >= 0).all(dim=-1)
        route_weights = selected_route_weights.float().masked_fill(~coord_valid, 0.0)
        coord_weight_sum = route_weights.sum(dim=-1, keepdim=True)
        spatial_valid = valid_mask & (coord_weight_sum.squeeze(-1) > self.eps)
        norm_weights = route_weights / coord_weight_sum.clamp_min(self.eps)
        centroids = torch.einsum("bkc,bkcd->bkd", norm_weights, selected_coords)

        all_coord_valid = (coords >= 0).all(dim=-1, keepdim=True)
        safe_coords = torch.where(all_coord_valid, coords.float(), torch.zeros_like(coords, dtype=torch.float32))
        min_xy = safe_coords.masked_fill(~all_coord_valid, float("inf")).amin(dim=1)
        max_xy = safe_coords.masked_fill(~all_coord_valid, float("-inf")).amax(dim=1)
        min_xy = torch.where(torch.isfinite(min_xy), min_xy, torch.zeros_like(min_xy))
        max_xy = torch.where(torch.isfinite(max_xy), max_xy, min_xy + 1.0)
        spatial_scale = (max_xy - min_xy).norm(dim=-1).clamp_min(1.0)

        dist = torch.cdist(centroids, centroids, p=2)
        adjacency = torch.exp(-dist / spatial_scale[:, None, None])
        adjacency = adjacency.to(dtype=sparse_usage.dtype)
        return self._mask_adjacency(adjacency, spatial_valid, zero_diagonal=True)

    def _build_adjacency(
        self,
        sparse_usage,
        valid_mask,
        expert_tokens=None,
        selected_patch_indices=None,
        selected_route_weights=None,
        coords=None,
    ):
        if self.adjacency_mode == "route":
            adjacency = self._route_adjacency(sparse_usage, valid_mask)
        elif self.adjacency_mode == "route_fixed_shuffle":
            adjacency = self._fixed_shuffle_route_adjacency(
                self._route_adjacency(sparse_usage, valid_mask), valid_mask
            )
        elif self.adjacency_mode == "route_uniform":
            # Retain the exact nonzero routing-overlap edge support and the
            # attention mask, but replace every positive edge weight by one.
            adjacency = (self._route_adjacency(sparse_usage, valid_mask) > 0).to(sparse_usage.dtype)
        elif self.adjacency_mode == "identity":
            adjacency = self._identity_adjacency(sparse_usage, valid_mask)
        elif self.adjacency_mode == "complete":
            adjacency = self._complete_adjacency(sparse_usage, valid_mask)
        elif self.adjacency_mode == "learned_symmetric":
            adjacency = self._learned_symmetric_adjacency(sparse_usage, valid_mask)
        elif self.adjacency_mode == "semantic":
            adjacency = self._semantic_adjacency(expert_tokens, valid_mask)
        elif self.adjacency_mode == "spatial":
            adjacency = self._spatial_adjacency(coords, selected_patch_indices, selected_route_weights, valid_mask, sparse_usage)
        else:
            raise ValueError(f"Unsupported expert_graph_adjacency_mode: {self.adjacency_mode}")

        if self.shuffle_adjacency and adjacency.shape[1] > 1:
            shuffled = []
            for b_idx in range(adjacency.shape[0]):
                perm = torch.randperm(adjacency.shape[1], device=adjacency.device)
                shuffled.append(adjacency[b_idx].index_select(0, perm).index_select(1, perm))
            adjacency = torch.stack(shuffled, dim=0)
        if self.detach_adjacency:
            adjacency = adjacency.detach()
        return adjacency

    def _pool_tokens(self, expert_tokens, valid_mask):
        if self.pooling == "mean":
            weights = valid_mask.to(dtype=expert_tokens.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)
        elif self.pooling == "attention":
            scores = self.pool_attn(expert_tokens).squeeze(-1)
            scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores.float(), dim=1).to(dtype=expert_tokens.dtype)
            weights = weights.masked_fill(~valid_mask, 0.0)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)
        else:
            raise ValueError(f"Unsupported expert_graph_pooling: {self.pooling}")
        graph_slide_feature = torch.einsum("bk,bkd->bd", weights, expert_tokens)
        return graph_slide_feature, weights

    def _logs(self, adjacency, pool_weights, valid_mask):
        bsz, num_experts, _ = adjacency.shape
        eye = torch.eye(num_experts, dtype=torch.bool, device=adjacency.device).unsqueeze(0)
        pair_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
        offdiag_mask = pair_mask & ~eye
        pool_entropy = -(pool_weights.clamp_min(self.eps) * pool_weights.clamp_min(self.eps).log()).sum(dim=1)
        return {
            "expert_graph_adjacency_mode_code": adjacency.new_tensor(_ADJACENCY_MODE_CODES.get(self.adjacency_mode, -1.0)),
            "expert_graph_hard_adjacency_mask": adjacency.new_tensor(float(self.hard_adjacency_mask)),
            "expert_graph_use_route_bias": adjacency.new_tensor(float(self.use_route_bias)),
            "expert_graph_beta": self.graph_beta.detach(),
            # beta_raw is retained even in capacity-matched content-only mode;
            # this additional field records the coefficient actually applied.
            "expert_graph_beta_effective": self.graph_beta.detach() if self.use_route_bias else self.graph_beta.detach() * 0.0,
            "expert_graph_adj_mean": _masked_mean(adjacency.detach(), pair_mask),
            "expert_graph_adj_std": adjacency.detach()[pair_mask].std(unbiased=False) if pair_mask.any() else adjacency.new_tensor(0.0),
            "expert_graph_adj_offdiag_mean": _masked_mean(adjacency.detach(), offdiag_mask),
            "expert_graph_adj_positive_offdiag_fraction": _masked_mean((adjacency.detach() > 0).to(adjacency.dtype), offdiag_mask),
            "expert_graph_adj_max": adjacency.detach().max() if adjacency.numel() else adjacency.new_tensor(0.0),
            "expert_graph_pool_entropy": pool_entropy.detach().mean(),
            "expert_graph_valid_expert_count": valid_mask.detach().float().sum(dim=1).mean(),
        }

    def forward(self, expert_outputs, selected_route_weights, sparse_usage, selected_patch_indices=None, coords=None):
        weight_sum = selected_route_weights.sum(dim=-1, keepdim=True)
        valid_mask = weight_sum.squeeze(-1) > self.eps
        weights = selected_route_weights / weight_sum.clamp_min(self.eps)
        weights = weights.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        expert_tokens = torch.einsum("bkc,bkcd->bkd", weights, expert_outputs)
        expert_tokens = expert_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        if self.use_identity_embedding:
            expert_tokens = expert_tokens + self.expert_embeddings.to(dtype=expert_tokens.dtype, device=expert_tokens.device)
            expert_tokens = expert_tokens.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        adjacency = self._build_adjacency(
            sparse_usage,
            valid_mask,
            expert_tokens=expert_tokens,
            selected_patch_indices=selected_patch_indices,
            selected_route_weights=selected_route_weights,
            coords=coords,
        )
        updated_tokens = expert_tokens
        for layer in self.layers:
            updated_tokens = layer(
                updated_tokens,
                adjacency,
                valid_mask,
                graph_beta=self.graph_beta,
                use_route_bias=self.use_route_bias,
                hard_adjacency_mask=self.hard_adjacency_mask,
            )

        graph_slide_feature, pool_weights = self._pool_tokens(updated_tokens, valid_mask)
        logs = self._logs(adjacency, pool_weights, valid_mask)
        diagnostics = {
            "adjacency": adjacency.detach(),
            "expert_pool_weights": pool_weights.detach(),
            "expert_valid_mask": valid_mask.detach(),
            "expert_tokens": expert_tokens.detach(),
            "updated_expert_tokens": updated_tokens.detach(),
            "graph_slide_feature": graph_slide_feature.detach(),
            "adjacency_mode": self.adjacency_mode,
        }
        return graph_slide_feature, diagnostics, logs
