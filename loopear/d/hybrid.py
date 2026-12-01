import torch
from torch import nn

from loopear.d.causal import _future_disallow
from loopear.d.convglu import CausalConvGLU
from loopear.d.model import Block, _trunc, patchify
from loopear.d.slot import NUM_ITERS, NUM_SLOTS, SLOT_MLP_RATIO, CausalSlotLayer, scene_summary
from loopear.d.spec import D_MODEL, FFN_RATIO, GRID_F, N_HEADS, N_MELS, PATCH_DIM


STEM_SCHEDULE = ("conv", "attn", "conv", "attn", "conv")


def align_stem(stem_tokens: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    if stem_tokens.ndim != 4 or visible.shape != stem_tokens.shape[:3]:
        raise ValueError("stem alignment needs tokens [B, T, F, D] and boolean visible")
    mask = visible.to(dtype=stem_tokens.dtype)
    denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pooled = (stem_tokens * mask.unsqueeze(-1)).sum(dim=2) / denom
    return pooled.unsqueeze(2)


class CausalTokenAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = Block(D_MODEL, N_HEADS, FFN_RATIO)

    def forward(self, tokens: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        b, t, f, d = tokens.shape
        flat = tokens.reshape(b, t * f, d)
        vis = visible.reshape(b, t * f)
        flat = self.block(flat, ~vis, disallow=_future_disallow(flat.device))
        return flat.view(b, t, f, d) * visible.to(dtype=flat.dtype).unsqueeze(-1)


class HybridStem(nn.Module):
    def __init__(self, schedule: tuple[str, ...] = STEM_SCHEDULE) -> None:
        super().__init__()
        kinds = tuple(schedule)
        if not kinds or any(kind not in ("conv", "attn") for kind in kinds):
            raise ValueError("the hybrid stem is conv and attn layers")
        attn_count = sum(kind == "attn" for kind in kinds)
        if attn_count not in (1, 2):
            raise ValueError("the hybrid stem uses one or two attention layers")
        if any(left == "attn" and right == "attn" for left, right in zip(kinds, kinds[1:])):
            raise ValueError("causal attention layers must not be adjacent")
        self.schedule = kinds
        self.patch = nn.Linear(PATCH_DIM, D_MODEL)
        self.pos_freq = nn.Parameter(torch.empty(GRID_F, D_MODEL))
        self.blocks = nn.ModuleList(
            [CausalConvGLU() if kind == "conv" else CausalTokenAttention() for kind in kinds]
        )
        self.norm = nn.LayerNorm(D_MODEL)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _trunc(self.patch.weight)
        nn.init.zeros_(self.patch.bias)
        _trunc(self.pos_freq)
        for block in self.blocks:
            for mod in block.modules():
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


class HybridSlotEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = HybridStem()
        self.slot_layer = CausalSlotLayer(D_MODEL, NUM_SLOTS, NUM_ITERS, SLOT_MLP_RATIO)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, mel: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stem_tokens = self.stem(mel, visible)
        slot_out = self.slot_layer(stem_tokens, visible)
        stem_out = align_stem(stem_tokens, visible)
        out = slot_out + torch.sigmoid(self.gate) * stem_out
        time_ok = visible.any(dim=-1).to(dtype=out.dtype)
        slots = out * time_ok[:, :, None, None]
        return slots, scene_summary(slots, visible)
