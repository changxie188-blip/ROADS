import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except Exception:
    Mamba = None


class MambaExpert(nn.Module):
    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.0,
        out_dim=None,
        depth=1,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "mamba_ssm is not available. Install it to use Mamba experts "
                "(e.g., `pip install mamba-ssm`)."
            )
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.blocks = nn.ModuleList(
            [Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(depth)]
        )
        self.dropout = nn.Dropout(dropout)
        self.proj = None
        if (out_dim is not None) and (out_dim != dim):
            self.proj = nn.Linear(dim, out_dim)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        x = self.dropout(x)
        if self.proj is not None:
            x = self.proj(x)
        return x
