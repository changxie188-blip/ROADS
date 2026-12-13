import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pamoe_layers.pamoe import PAMoE
from models.pamoe_layers.pamoe_utils import drop_patch_cal_ce, get_x_cos_similarity, FeedForwardNetwork


class CoordPositionEmbedding(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, coords):
        if coords is None:
            return None
        coords = coords.float()
        valid = (coords >= 0).all(dim=-1, keepdim=True)
        safe_coords = torch.where(valid, coords, torch.zeros_like(coords))
        min_xy = safe_coords.masked_fill(~valid, float("inf")).amin(dim=1, keepdim=True)
        max_xy = safe_coords.masked_fill(~valid, float("-inf")).amax(dim=1, keepdim=True)
        min_xy = torch.where(torch.isfinite(min_xy), min_xy, torch.zeros_like(min_xy))
        max_xy = torch.where(torch.isfinite(max_xy), max_xy, min_xy + 1.0)
        norm_coords = (safe_coords - min_xy) / (max_xy - min_xy).clamp_min(1.0)
        return self.proj(norm_coords) * valid.float()


class LongViTSparseSelfAttention(nn.Module):
    """
    Feature-level LongViT-style sparse attention.

    The local branch keeps block-level token interactions. The landmark branch
    gives each token a low-rank global context without materializing N x N
    attention, which is necessary for the existing 4k-token H5 feature pipeline.
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1, block_size=256, num_landmarks=64, global_weight=0.5):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.block_size = int(block_size)
        self.num_landmarks = int(num_landmarks)
        self.global_weight = float(global_weight)

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def _split_heads(self, x):
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)

    def _local_attention(self, q, k, v):
        bsz, num_heads, seq_len, head_dim = q.shape
        block_size = min(self.block_size, seq_len)
        pad_len = (block_size - seq_len % block_size) % block_size
        if pad_len:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))

        padded_len = q.size(2)
        num_blocks = padded_len // block_size
        q = q.reshape(bsz, num_heads, num_blocks, block_size, head_dim).reshape(-1, block_size, head_dim)
        k = k.reshape(bsz, num_heads, num_blocks, block_size, head_dim).reshape(-1, block_size, head_dim)
        v = v.reshape(bsz, num_heads, num_blocks, block_size, head_dim).reshape(-1, block_size, head_dim)

        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = torch.bmm(attn, v)
        out = out.reshape(bsz, num_heads, num_blocks, block_size, head_dim).reshape(bsz, num_heads, padded_len, head_dim)
        return out[:, :, :seq_len, :]

    def _global_landmark_attention(self, q, k, v):
        bsz, num_heads, seq_len, _ = q.shape
        landmark_count = min(self.num_landmarks, seq_len)
        if landmark_count <= 0:
            return torch.zeros_like(q)

        k_landmarks = F.adaptive_avg_pool1d(
            k.reshape(bsz * num_heads, seq_len, self.head_dim).transpose(1, 2),
            landmark_count,
        ).transpose(1, 2).reshape(bsz, num_heads, landmark_count, self.head_dim)
        v_landmarks = F.adaptive_avg_pool1d(
            v.reshape(bsz * num_heads, seq_len, self.head_dim).transpose(1, 2),
            landmark_count,
        ).transpose(1, 2).reshape(bsz, num_heads, landmark_count, self.head_dim)

        attn = torch.matmul(q, k_landmarks.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        return torch.matmul(attn, v_landmarks)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        local_out = self._local_attention(q, k, v)
        if self.num_landmarks > 0 and self.global_weight > 0:
            global_out = self._global_landmark_attention(q, k, v)
            out = local_out + self.global_weight * global_out
        else:
            out = local_out

        out = self._merge_heads(out)
        return self.proj_drop(self.proj(out))


class LongViTBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim_mult=4,
        dropout=0.1,
        block_size=256,
        num_landmarks=64,
        global_weight=0.5,
        use_pamoe=False,
        capacity_factor=1.0,
        num_expert_proto=4,
        num_expert_extra=2,
        pamoe_use_residual=True,
        expert_types=None,
        expert_type_proto="mlp",
        expert_type_extra="mlp",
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
    ):
        super().__init__()
        self.use_pamoe = use_pamoe
        self.pamoe_use_residual = pamoe_use_residual

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = LongViTSparseSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            block_size=block_size,
            num_landmarks=num_landmarks,
            global_weight=global_weight,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        if use_pamoe:
            self.ffn = PAMoE(
                dim=embed_dim,
                num_expert_proto=num_expert_proto,
                num_expert_extra=num_expert_extra,
                capacity_factor=capacity_factor,
                ffn_mult=ff_dim_mult,
                dropout=dropout,
                expert_types=expert_types,
                expert_type_proto=expert_type_proto,
                expert_type_extra=expert_type_extra,
                expert_ffn_mults=expert_ffn_mults,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                mamba_dropout=mamba_dropout,
                mamba_d_states=mamba_d_states,
                mamba_d_convs=mamba_d_convs,
                mamba_expands=mamba_expands,
                mamba_depths=mamba_depths,
                mamba_orders=mamba_orders,
                routing_tau=routing_tau,
            )
            self.cls_ffn = FeedForwardNetwork(
                embed_dim,
                embed_dim * ff_dim_mult,
                activation_fn="gelu",
                dropout=dropout,
                layernorm_eps=1e-5,
                subln=True,
            )
        else:
            self.ffn = FeedForwardNetwork(
                embed_dim,
                embed_dim * ff_dim_mult,
                activation_fn="gelu",
                dropout=dropout,
                layernorm_eps=1e-5,
                subln=True,
            )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x_norm = self.norm2(x)
        if self.use_pamoe:
            residual = x_norm
            cls_token = self.cls_ffn(x_norm[:, 0:1, :])
            patch_tokens, gate_scores = self.ffn(x_norm[:, 1:, :])
            x_out = torch.cat([cls_token, patch_tokens], dim=1)
            x_index = x_out.clone()
            if self.pamoe_use_residual:
                x_out = residual + x_out
            return x_out, gate_scores, x_index

        x = x + self.dropout(self.ffn(x_norm))
        return x, None, None


class longvit_pmoe(nn.Module):
    def __init__(
        self,
        n_classes,
        input_dim=1024,
        embed_dim=512,
        layer_type=None,
        num_heads=8,
        ff_dim_mult=4,
        dropout=0.1,
        longvit_block_size=256,
        longvit_num_landmarks=64,
        longvit_global_weight=0.5,
        longvit_use_coord_pos=True,
        capacity_factor=1.0,
        num_expert_proto=4,
        num_expert_extra=2,
        prototype_pth="./prototypes/BRCA.pt",
        drop_zeros=True,
        pamoe_use_residual=True,
        expert_types=None,
        expert_type_proto="mlp",
        expert_type_extra="mlp",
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
    ):
        super().__init__()
        if layer_type is None:
            layer_type = ["pamoe", "ffn", "pamoe", "ffn", "pamoe", "ffn"]

        self.drop_zeros = drop_zeros
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.coord_pos = CoordPositionEmbedding(embed_dim) if longvit_use_coord_pos else None

        self.layers = nn.ModuleList()
        for layer_name in layer_type:
            use_pamoe = layer_name.lower() == "pamoe"
            if not use_pamoe and layer_name.lower() != "ffn":
                raise ValueError(f"Unsupported LongViT layer type: {layer_name}")
            self.layers.append(
                LongViTBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ff_dim_mult=ff_dim_mult,
                    dropout=dropout,
                    block_size=longvit_block_size,
                    num_landmarks=longvit_num_landmarks,
                    global_weight=longvit_global_weight,
                    use_pamoe=use_pamoe,
                    capacity_factor=capacity_factor,
                    num_expert_proto=num_expert_proto,
                    num_expert_extra=num_expert_extra,
                    pamoe_use_residual=pamoe_use_residual,
                    expert_types=expert_types,
                    expert_type_proto=expert_type_proto,
                    expert_type_extra=expert_type_extra,
                    expert_ffn_mults=expert_ffn_mults,
                    mamba_d_state=mamba_d_state,
                    mamba_d_conv=mamba_d_conv,
                    mamba_expand=mamba_expand,
                    mamba_dropout=mamba_dropout,
                    mamba_d_states=mamba_d_states,
                    mamba_d_convs=mamba_d_convs,
                    mamba_expands=mamba_expands,
                    mamba_depths=mamba_depths,
                    mamba_orders=mamba_orders,
                    routing_tau=routing_tau,
                )
            )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)
        self.proto_types = torch.load(prototype_pth, map_location="cpu")
        self.num_experts_w_super = num_expert_proto

    def forward(self, x, coords=None, **kwargs):
        x_raw = x.clone().detach()
        similarity_scores = get_x_cos_similarity(x_raw, self.num_experts_w_super, self.proto_types)

        x = self.input_proj(x)
        if self.coord_pos is not None:
            pos = self.coord_pos(coords)
            if pos is not None:
                x = x + pos

        bsz = x.shape[0]
        cls_tokens = self.cls_token.expand(bsz, -1, -1).to(x.device)
        x = torch.cat((cls_tokens, x), dim=1)

        pamoe_loss_list = []
        gate_scores_list = []
        for layer in self.layers:
            x, gate_scores, x_index = layer(x)
            pamoe_loss, x, similarity_scores = drop_patch_cal_ce(
                x,
                similarity_scores,
                gate_scores,
                self.num_experts_w_super,
                index_x=x_index,
                use_cls_token=True,
                drop_zeros=self.drop_zeros,
            )
            pamoe_loss_list.append(pamoe_loss)
            gate_scores_list.append(gate_scores)

        x = self.norm(x)[:, 0]
        logits = self.head(x)

        pamoe_loss_list = [loss for loss in pamoe_loss_list if loss is not None]
        loss_pamoe = torch.stack(pamoe_loss_list).mean() if pamoe_loss_list else None
        return gate_scores_list, logits, loss_pamoe
