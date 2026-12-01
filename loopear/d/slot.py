from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from loopear.d.causal import (
    HORIZONS,
    TAU,
    MultiHorizonPredictor,
    OrderHead,
    _future_disallow,
    frequency_pool,
    horizon_logits,
    l2_normalize,
    lambda_mix_at,
    make_order_negative,
    mix_at_snr,
    order_bce,
    pit_cosine_loss,
    sample_snr,
    teacher_target,
    time_valid_from_frames,
    visible_from_frames,
)
from loopear.d.diagnostics import embedding_diagnostics
from loopear.d.fsd import MelCache
from loopear.d.model import Block, _trunc, patchify
from loopear.d.spec import (
    D_MODEL,
    FFN_RATIO,
    GRID_F,
    GRID_T,
    N_FRAMES,
    N_HEADS,
    N_MELS,
    PATCH_DIM,
    PATCH_FRAMES,
    block_params,
)
from loopear.losses import set_seed


NUM_SLOTS: int = 4
NUM_ITERS: int = 2
STEM_LAYERS: int = 5
SLOT_MLP_RATIO: int = 4
SLOT_EPS: float = 1e-6
ORDER_WEIGHT: float = 0.5
DIV_WEIGHT: float = 0.05
DIV_COSINE_MAX: float = 0.2
SLOT_MIX_MAX: float = 0.15
SLOT_MIX_RAMP: int = 2000
MIX_RATE: float = 0.5
LOG_SIGMA_INIT: float = -2.0


def slot_mix_weight(step: int) -> float:
    return lambda_mix_at(step, SLOT_MIX_RAMP, SLOT_MIX_MAX)


def slot_encoder_param_count(
    stem_layers: int = STEM_LAYERS,
    mlp_ratio: int = SLOT_MLP_RATIO,
    dim: int = D_MODEL,
    num_slots: int = NUM_SLOTS,
) -> int:
    patch = PATCH_DIM * dim + dim
    pos = GRID_F * dim
    blocks = int(stem_layers) * block_params(dim, FFN_RATIO)
    final_ln = 2 * dim
    gauss = 2 * int(num_slots) * dim
    proj = 3 * (dim * dim + dim)
    gru = 2 * (3 * dim * dim) + 2 * (3 * dim)
    hidden = int(mlp_ratio) * dim
    mlp = (2 * dim) + (dim * hidden + hidden) + (hidden * dim + dim)
    return patch + pos + blocks + final_ln + gauss + proj + gru + mlp


SLOT_ENCODER_PARAMS: int = slot_encoder_param_count()


class SlotUpdateMLP(nn.Module):
    def __init__(self, dim: int, ratio: int) -> None:
        super().__init__()
        hidden = int(ratio) * int(dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class CausalFrameStem(nn.Module):
    def __init__(self, n_layers: int = STEM_LAYERS) -> None:
        super().__init__()
        self.n_layers = int(n_layers)
        self.patch = nn.Linear(PATCH_DIM, D_MODEL)
        self.pos_freq = nn.Parameter(torch.empty(GRID_F, D_MODEL))
        self.blocks = nn.ModuleList(
            [Block(D_MODEL, N_HEADS, FFN_RATIO) for _ in range(self.n_layers)]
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
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.ones_(mod.weight)
                    nn.init.zeros_(mod.bias)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, mel: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        if visible.shape[:3] != (mel.shape[0], GRID_T, GRID_F):
            raise ValueError(
                f"visible {tuple(visible.shape)} does not match mel {tuple(mel.shape)}"
            )
        if visible.dtype != torch.bool:
            raise ValueError("visible must be boolean")
        if not bool(visible.flatten(1).any(dim=1).all()):
            raise ValueError("a crop has no visible patches")
        tokens = self.patch(patchify(mel)) + self.pos_freq[None, None, :, :]
        b, t, f, d = tokens.shape
        flat = tokens.reshape(b, t * f, d)
        vis = visible.reshape(b, t * f)
        key_pad = ~vis
        disallow = _future_disallow(flat.device)
        for block in self.blocks:
            flat = block(flat, key_pad, disallow=disallow)
        flat = self.norm(flat)
        flat = flat.masked_fill(~vis.unsqueeze(-1), 0.0)
        return flat.view(b, t, f, d)


class CausalSlotLayer(nn.Module):
    def __init__(
        self,
        dim: int = D_MODEL,
        num_slots: int = NUM_SLOTS,
        num_iters: int = NUM_ITERS,
        mlp_ratio: int = SLOT_MLP_RATIO,
    ) -> None:
        super().__init__()
        if int(num_slots) < 2:
            raise ValueError("slot attention needs at least two slots")
        if int(num_iters) < 1:
            raise ValueError("slot attention needs at least one iteration")
        self.dim = int(dim)
        self.num_slots = int(num_slots)
        self.num_iters = int(num_iters)
        self.eps = float(SLOT_EPS)
        self.scale = float(dim) ** -0.5
        self.slot_mu = nn.Parameter(torch.empty(self.num_slots, self.dim))
        self.slot_log_sigma = nn.Parameter(torch.empty(self.num_slots, self.dim))
        self.query = nn.Linear(self.dim, self.dim)
        self.key = nn.Linear(self.dim, self.dim)
        self.value = nn.Linear(self.dim, self.dim)
        self.gru = nn.GRUCell(self.dim, self.dim)
        self.mlp = SlotUpdateMLP(self.dim, int(mlp_ratio))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _trunc(self.slot_mu)
        nn.init.constant_(self.slot_log_sigma, LOG_SIGMA_INIT)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                _trunc(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mu = self.slot_mu.to(dtype=dtype)
        sigma = self.slot_log_sigma.to(dtype=dtype).exp()
        shape = (int(batch), self.num_slots, self.dim)
        if self.training:
            noise = torch.randn(*shape, device=device, dtype=dtype)
        else:
            noise = torch.zeros(*shape, device=device, dtype=dtype)
        return mu + sigma * noise

    def attention(
        self,
        slots: torch.Tensor,
        frame: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if slots.ndim != 3 or frame.ndim != 3:
            raise ValueError("slots and frame must be [B, K, D] and [B, F, D]")
        if valid.shape != frame.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("frequency validity must be boolean [B, F]")
        dtype = slots.dtype
        device_type = slots.device.type if slots.device.type in ("cpu", "cuda") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            query = F.linear(slots.float(), self.query.weight.float(), self.query.bias.float())
            key = F.linear(frame.float(), self.key.weight.float(), self.key.bias.float())
            value = F.linear(frame.float(), self.value.weight.float(), self.value.bias.float())
            logits = torch.einsum("bkd,bfd->bfk", query, key) * self.scale
            logits = logits.masked_fill(~valid.unsqueeze(-1), -1.0e9)
            competition = torch.softmax(logits, dim=-1)
            competition = competition * valid.to(dtype=torch.float32).unsqueeze(-1)
            denom = competition.sum(dim=1, keepdim=True).clamp_min(1e-6)
            weights = competition / denom
            updates = torch.einsum("bfk,bfd->bkd", weights, value)
        return updates.to(dtype=dtype), competition.to(dtype=dtype), weights.to(dtype=dtype)

    def iterate(self, slots: torch.Tensor, frame: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        updates, _competition, _weights = self.attention(slots, frame, valid)
        b, k, d = slots.shape
        hidden = self.gru(updates.reshape(b * k, d), slots.reshape(b * k, d)).view(b, k, d)
        return hidden + self.mlp(hidden)

    def step(self, slots: torch.Tensor, frame: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        live = valid.any(dim=-1)
        if not bool(live.any()):
            return slots
        updated = slots
        for _ in range(self.num_iters):
            updated = self.iterate(updated, frame, valid)
        if bool(live.all()):
            return updated
        return torch.where(live[:, None, None], updated, slots)

    def forward(self, frames: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 4:
            raise ValueError("frames must be [B, T, F, D]")
        if valid.shape != frames.shape[:3] or valid.dtype != torch.bool:
            raise ValueError("validity must be boolean [B, T, F]")
        b, t, _f, d = frames.shape
        if d != self.dim:
            raise ValueError(f"frame dim {d} does not match {self.dim}")
        state = self.initial_state(b, frames.device, frames.dtype)
        outputs = []
        for index in range(t):
            state = self.step(state, frames[:, index], valid[:, index])
            outputs.append(state)
        return torch.stack(outputs, dim=1)


def scene_summary(slots: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    scene = slots.mean(dim=2)
    weights = visible.any(dim=-1).to(scene.dtype).unsqueeze(-1)
    return (scene * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


class BackgroundSlotLayer(CausalSlotLayer):
    def __init__(self) -> None:
        super().__init__()
        self.update_bias = nn.Parameter(torch.zeros(self.num_slots, self.dim))
        with torch.no_grad():
            self.update_bias[0].fill_(4.0)

    def iterate(self, slots: torch.Tensor, frame: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        updates, _competition, _weights = self.attention(slots, frame, valid)
        hidden = self._gru(updates, slots)
        return hidden + self.mlp(hidden)

    def _gru(self, updates: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        b, k, d = slots.shape
        gi = F.linear(updates, self.gru.weight_ih, self.gru.bias_ih)
        gh = F.linear(slots, self.gru.weight_hh, self.gru.bias_hh)
        gi_r, gi_z, gi_n = gi.chunk(3, dim=-1)
        gh_r, gh_z, gh_n = gh.chunk(3, dim=-1)
        bias = self.update_bias.view(1, k, d)
        reset = torch.sigmoid(gi_r + gh_r)
        update = torch.sigmoid(gi_z + gh_z + bias)
        new = torch.tanh(gi_n + reset * gh_n)
        return (1.0 - update) * new + update * slots


class SlotEncoder(nn.Module):
    def __init__(
        self,
        slot_layer: nn.Module | None = None,
        stem: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.stem = CausalFrameStem(STEM_LAYERS) if stem is None else stem
        self.slot_layer = (
            CausalSlotLayer(D_MODEL, NUM_SLOTS, NUM_ITERS, SLOT_MLP_RATIO)
            if slot_layer is None
            else slot_layer
        )

    def forward(self, mel: torch.Tensor, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self.stem(mel, visible)
        state = self.slot_layer(grid, visible)
        time_ok = visible.any(dim=-1).to(state.dtype)
        slots = state * time_ok[:, :, None, None]
        return slots, scene_summary(slots, visible)


def scene_horizon(slots: torch.Tensor, head: nn.Module, delta: int) -> torch.Tensor:
    if slots.ndim != 4:
        raise ValueError("slots must be [B, T, K, D]")
    if int(delta) < 1 or int(delta) >= int(slots.shape[1]):
        raise ValueError("horizon does not fit the slot sequence")
    window = slots[:, : -int(delta)]
    b, t_len, k, d = window.shape
    pred = head(window.reshape(b * t_len * k, d)).view(b, t_len, k, d)
    return F.normalize(pred.sum(dim=2), dim=-1, eps=1e-6)


def slot_predictive_terms(
    slots: torch.Tensor,
    y_teacher: torch.Tensor,
    heads: nn.ModuleList,
    horizons: tuple[int, ...] = HORIZONS,
    temp: float = TAU,
) -> dict[str, torch.Tensor]:
    if slots.ndim != 4:
        raise ValueError("slots must be [B, T, K, D]")
    b, t, d = y_teacher.shape
    if int(slots.shape[0]) != b or int(slots.shape[1]) != t or int(slots.shape[3]) != d:
        raise ValueError("teacher frame must be [B, T, D] beside slots [B, T, K, D]")
    y_norm = F.normalize(F.layer_norm(y_teacher, (d,)), dim=-1)
    total_concat = slots.sum() * 0.0
    total_within = slots.sum() * 0.0
    valid_h = 0
    per_horizon: dict[str, torch.Tensor] = {}
    for h_idx, delta in enumerate(horizons):
        if int(delta) >= t - 2:
            continue
        valid_h += 1
        pred = scene_horizon(slots, heads[h_idx], int(delta))
        logits, targets = horizon_logits(pred, y_norm, int(delta), temp)
        nce_concat = F.cross_entropy(logits.reshape(-1, t + b), targets.reshape(-1))
        nce_within = F.cross_entropy(logits[:, :, :t].reshape(-1, t), targets.reshape(-1))
        total_concat = total_concat + nce_concat
        total_within = total_within + nce_within
        per_horizon[f"loss_h{int(delta)}"] = 0.5 * nce_within + 0.5 * nce_concat
    denom = max(valid_h, 1)
    loss_concat = total_concat / denom
    loss_within = total_within / denom
    loss_nce = 0.5 * loss_within + 0.5 * loss_concat
    scene = slots.mean(dim=2)
    std = torch.sqrt(scene.reshape(-1, d).var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(1.0 - std).mean()
    info = {
        "nce": loss_nce,
        "nce_within": loss_within,
        "nce_concat": loss_concat,
        "var": loss_var,
    }
    info.update(per_horizon)
    return info


def group_mixit(
    slots: torch.Tensor,
    target_a: torch.Tensor,
    target_b: torch.Tensor,
    valid_time: torch.Tensor,
) -> torch.Tensor:
    if slots.ndim != 4 or int(slots.shape[2]) != NUM_SLOTS:
        raise ValueError("mixit slots must be [B, T, 4, D]")
    if target_a.shape != target_b.shape or target_a.shape != (slots.shape[0], slots.shape[1], slots.shape[3]):
        raise ValueError("mixit targets must be [B, T, D]")
    group_a = l2_normalize(slots[:, :, :2].sum(dim=2))
    group_b = l2_normalize(slots[:, :, 2:].sum(dim=2))
    return pit_cosine_loss(group_a, group_b, l2_normalize(target_a), l2_normalize(target_b), valid_time)


def slot_diversity_stats(slots: torch.Tensor, valid_time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if slots.ndim != 4:
        raise ValueError("slots must be [B, T, K, D]")
    if valid_time.shape != slots.shape[:2] or valid_time.dtype != torch.bool:
        raise ValueError("diversity validity must be boolean [B, T]")
    z = F.normalize(slots, dim=-1, eps=1e-6)
    sim = torch.einsum("btkd,btjd->btkj", z, z)
    k = int(slots.shape[2])
    eye = torch.eye(k, device=slots.device, dtype=torch.bool)
    mask = valid_time[:, :, None, None] & ~eye.view(1, 1, k, k)
    if not bool(mask.any()):
        zero = slots.sum() * 0.0
        return zero, zero
    mean_cos = sim[mask].mean()
    hinge = F.relu(mean_cos - float(DIV_COSINE_MAX))
    return hinge, mean_cos


def mix_selection(batch: int, generator: torch.Generator, rate: float = MIX_RATE) -> tuple[torch.Tensor, torch.Tensor]:
    if int(batch) < 2:
        raise ValueError("a mixture partner needs a second row")
    draw = torch.rand(int(batch), generator=generator)
    rows = (draw < float(rate)).nonzero(as_tuple=False).flatten()
    partners = (rows + 1) % int(batch)
    return rows, partners


def mix_selected_waveforms(
    waves: torch.Tensor,
    rows: torch.Tensor,
    partners: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if waves.ndim != 2:
        raise ValueError("waveforms must be [B, samples]")
    if int(rows.numel()) == 0:
        empty = waves.new_zeros((0, int(waves.shape[1])))
        return empty, empty.new_zeros((0,)), empty.new_zeros((0,))
    snr = sample_snr(int(rows.shape[0]), generator)
    mixed, scale = mix_at_snr(waves[rows], waves[partners], snr)
    return mixed, scale, snr


class SlotLoopEar(nn.Module):
    def __init__(self, encoder_builder: Any = None) -> None:
        super().__init__()
        build = SlotEncoder if encoder_builder is None else encoder_builder
        self.encoder = build()
        self.teacher_encoder = build()
        self.predictor = MultiHorizonPredictor(HORIZONS)
        self.order_head = OrderHead(D_MODEL)
        self.reset_teacher()

    def train(self, mode: bool = True) -> "SlotLoopEar":
        super().train(mode)
        self.teacher_encoder.eval()
        return self

    def reset_teacher(self) -> None:
        self.teacher_encoder.load_state_dict(self.encoder.state_dict())
        self.teacher_encoder.eval()
        for param in self.teacher_encoder.parameters():
            param.requires_grad_(False)

    def student_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in (self.encoder, self.predictor, self.order_head):
            params.extend(p for p in module.parameters() if p.requires_grad)
        return params

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        pairs = zip(self.encoder.parameters(), self.teacher_encoder.parameters())
        for student, teacher in pairs:
            teacher.mul_(momentum).add_(student.detach(), alpha=1.0 - momentum)


def slot_step_loss(
    model: SlotLoopEar,
    mel: torch.Tensor,
    frame_valid: torch.Tensor,
    step: int = 0,
    mix_mel: torch.Tensor | None = None,
    mix_frame_valid: torch.Tensor | None = None,
    mix_rows: torch.Tensor | None = None,
    mix_partners: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    visible = visible_from_frames(frame_valid)
    slots, _summary = model.encoder(mel, visible)
    with torch.no_grad():
        teacher_grid = model.teacher_encoder.stem(mel, visible)
    y_teacher = frequency_pool(teacher_grid)
    info = slot_predictive_terms(slots, y_teacher, model.predictor.heads, model.predictor.horizons)
    loss_nce = info["nce"]
    scene = slots.mean(dim=2)
    scrambled = make_order_negative(mel, PATCH_FRAMES, frame_valid)
    if not isinstance(scrambled, tuple):
        raise RuntimeError("order negative did not return the validity mask")
    mel_perm, valid_perm = scrambled
    perm_slots, _perm_summary = model.encoder(mel_perm, visible_from_frames(valid_perm))
    loss_order = order_bce(model.order_head(scene), model.order_head(perm_slots.mean(dim=2)))
    valid_time = time_valid_from_frames(frame_valid)
    loss_div, mean_cos = slot_diversity_stats(slots, valid_time)
    loss_slot_mix = slots.sum() * 0.0
    if mix_mel is not None:
        if mix_frame_valid is None or mix_rows is None or mix_partners is None:
            raise ValueError("mixture loss needs the mel, the validity, and both source rows")
        if int(mix_rows.numel()) != int(mix_mel.shape[0]) or int(mix_partners.numel()) != int(mix_mel.shape[0]):
            raise ValueError("mixture rows do not match the mixture mel")
        if int(mix_rows.numel()) > 0:
            mix_slots, _mix_summary = model.encoder(mix_mel, visible_from_frames(mix_frame_valid))
            target = teacher_target(teacher_grid).detach()
            mix_time = time_valid_from_frames(mix_frame_valid)
            pit_valid = mix_time & valid_time[mix_rows] & valid_time[mix_partners]
            loss_slot_mix = group_mixit(mix_slots, target[mix_rows], target[mix_partners], pit_valid)
    lam = slot_mix_weight(step)
    loss = loss_nce + ORDER_WEIGHT * loss_order + float(lam) * loss_slot_mix + DIV_WEIGHT * loss_div
    b, t, _d = scene.shape
    out = {
        "loss": loss,
        "loss_nce": loss_nce,
        "loss_order": loss_order,
        "loss_slot_mix": loss_slot_mix,
        "loss_div": loss_div,
        "mean_slot_cosine": mean_cos,
        "loss_within": info["nce_within"],
        "loss_concat": info["nce_concat"],
        "loss_var": info["var"],
        "lambda_slot_mix": loss.new_tensor(float(lam)),
    }
    for delta in model.predictor.horizons:
        n_h = 0 if int(delta) >= t - 2 else b * (t - int(delta))
        out[f"n_h{int(delta)}"] = loss.new_tensor(float(n_h))
        key = f"loss_h{int(delta)}"
        out[key] = info[key] if key in info else loss.new_zeros(())
    return out


@torch.no_grad()
def slot_predictive_nce(model: SlotLoopEar, mel: torch.Tensor, frame_valid: torch.Tensor) -> torch.Tensor:
    visible = visible_from_frames(frame_valid)
    slots, _summary = model.encoder(mel, visible)
    teacher_grid = model.teacher_encoder.stem(mel, visible)
    info = slot_predictive_terms(
        slots,
        frequency_pool(teacher_grid),
        model.predictor.heads,
        horizons=model.predictor.horizons,
    )
    return info["nce"]


def zero_mel_slot_nce(batch: int = 64, seed: int = 42) -> float:
    set_seed(int(seed))
    model = SlotLoopEar()
    model.eval()
    mel = torch.zeros(int(batch), N_FRAMES, N_MELS)
    valid = torch.ones(int(batch), N_FRAMES, dtype=torch.bool)
    out = slot_step_loss(model, mel, valid, step=0)
    return float(out["loss_nce"])


def _upper_cosine(vectors: torch.Tensor, valid: torch.Tensor) -> tuple[float, int]:
    sim = torch.einsum("btd,bsd->bts", vectors, vectors)
    both = valid[:, :, None] & valid[:, None, :]
    upper = torch.triu(torch.ones(GRID_T, GRID_T, dtype=torch.bool, device=vectors.device), diagonal=1)
    mask = both & upper.view(1, GRID_T, GRID_T)
    count = int(mask.sum())
    if count == 0:
        return float("nan"), 0
    return float(sim[mask].sum()), count


@torch.no_grad()
def slot_teacher_stats(
    encoder: SlotEncoder,
    cache: MelCache,
    n_batches: int,
    batch: int,
    seed: int,
) -> dict[str, float | int | None | str]:
    if n_batches < 1 or batch < 2:
        raise ValueError("temporal stats need at least one batch of two crops")
    encoder.eval()
    order_gen = torch.Generator().manual_seed(int(seed) + 10007)
    crop_gen = torch.Generator().manual_seed(int(seed) + 10007 + 17)
    order: list[int] = []
    cursor = 0
    pooled_sum = 0.0
    pooled_n = 0
    ranks: list[float] = []
    cosine_sum = 0.0
    cosine_n = 0
    n_crops = 0
    for _ in range(int(n_batches)):
        if cursor + int(batch) > len(order):
            order = torch.randperm(len(cache), generator=order_gen).tolist()
            cursor = 0
        chosen = order[cursor : cursor + int(batch)]
        cursor += int(batch)
        crops = cache.crop_once(chosen, crop_gen)
        visible = visible_from_frames(crops["frame_valid"])
        slots, _summary = encoder(crops["mel"], visible)
        valid = time_valid_from_frames(crops["frame_valid"])
        pooled = teacher_target(slots)
        part, count = _upper_cosine(pooled, valid)
        if count:
            pooled_sum += part
            pooled_n += count
        _hinge, mean_cos = slot_diversity_stats(slots, valid)
        if bool(valid.any()):
            n_valid = int(valid.sum())
            cosine_sum += float(mean_cos) * n_valid
            cosine_n += n_valid
        for row in range(int(slots.shape[0])):
            kept = slots[row][valid[row]]
            flat = kept.reshape(-1, int(kept.shape[-1]))
            if int(flat.shape[0]) >= 2:
                ranks.append(float(embedding_diagnostics(flat)["effective_rank"]))
        n_crops += int(slots.shape[0])
    return {
        "n_crops": n_crops,
        "n_batches": int(n_batches),
        "batch": int(batch),
        "seed": int(seed) + 10007,
        "teacher_offdiag_temporal_cosine": None if pooled_n == 0 else pooled_sum / float(pooled_n),
        "mean_within_crop_effective_rank": None if not ranks else float(sum(ranks) / len(ranks)),
        "min_within_crop_effective_rank": None if not ranks else float(min(ranks)),
        "n_ranked_crops": len(ranks),
        "n_pooled_pairs": pooled_n,
        "mean_slot_cosine": None if cosine_n == 0 else cosine_sum / float(cosine_n),
        "representation": "EMA teacher scene, the mean of the four slots, L2-normalized across time; rank is the slot tokens at valid steps",
    }
