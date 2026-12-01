import torch
import torch.nn.functional as F
from torch import nn

from loopear.d.model import _trunc, patchify
from loopear.d.spec import D_MODEL, GRID_F, N_LAYERS, N_MELS, PATCH_DIM

GATED_HIDDEN: int = 372
GATED_KERNEL: int = 4


def _reset_owned(module: nn.Module) -> None:
    for mod in module.modules():
        if isinstance(mod, nn.Linear):
            _trunc(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Conv1d):
            _trunc(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.LayerNorm):
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)


class CausalConvGLU(nn.Module):
    def __init__(
        self,
        d_model: int = D_MODEL,
        hidden: int = GATED_HIDDEN,
        kernel: int = GATED_KERNEL,
    ) -> None:
        super().__init__()
        if int(kernel) < 2:
            raise ValueError("the causal kernel has to include the current step and a past step")
        self.kernel = int(kernel)
        self.ln = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * int(hidden))
        self.dw = nn.Conv1d(
            2 * int(hidden),
            2 * int(hidden),
            self.kernel,
            groups=2 * int(hidden),
        )
        self.out_proj = nn.Linear(int(hidden), d_model)

    def forward(self, x: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        b, t, f, _d = x.shape
        mask = visible.to(dtype=x.dtype).unsqueeze(-1)
        u = self.ln(x) * mask
        z = self.in_proj(u)
        channels = int(z.shape[-1])
        z = z.permute(0, 2, 3, 1).reshape(b * f, channels, t)
        z = F.pad(z, (self.kernel - 1, 0))
        z = self.dw(z)
        z = z.reshape(b, f, channels, t).permute(0, 3, 1, 2).contiguous()
        value, gate = z.chunk(2, dim=-1)
        y = x + self.out_proj(value * torch.sigmoid(gate))
        return y * mask


class ConvGLUStem(nn.Module):
    def __init__(self, n_layers: int = N_LAYERS) -> None:
        super().__init__()
        self.patch = nn.Linear(PATCH_DIM, D_MODEL)
        self.pos_freq = nn.Parameter(torch.empty(GRID_F, D_MODEL))
        self.blocks = nn.ModuleList([CausalConvGLU() for _ in range(int(n_layers))])
        self.norm = nn.LayerNorm(D_MODEL)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _trunc(self.patch.weight)
        nn.init.zeros_(self.patch.bias)
        _trunc(self.pos_freq)
        _reset_owned(self.blocks)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, mel: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        if mel.shape[-1] != N_MELS:
            raise ValueError(f"mel bins {mel.shape[-1]} are not {N_MELS}")
        if visible.dtype != torch.bool:
            raise ValueError("visible must be boolean")
        tokens = self.patch(patchify(mel)) + self.pos_freq[None, None, :, :]
        mask = visible.to(dtype=tokens.dtype).unsqueeze(-1)
        tokens = tokens * mask
        for block in self.blocks:
            tokens = block(tokens, visible)
        tokens = self.norm(tokens) * mask
        return tokens.masked_fill(~visible.unsqueeze(-1), 0.0)
