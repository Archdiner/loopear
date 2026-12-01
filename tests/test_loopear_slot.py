import torch
import torch.nn.functional as F

from loopear.d.causal import HORIZONS, HorizonMLP, chance_nce_combined, visible_from_frames
from loopear.d.slot import (
    DIV_WEIGHT,
    NUM_ITERS,
    NUM_SLOTS,
    ORDER_WEIGHT,
    SLOT_ENCODER_PARAMS,
    CausalSlotLayer,
    SlotEncoder,
    SlotLoopEar,
    group_mixit,
    mix_selection,
    scene_horizon,
    slot_diversity_stats,
    slot_encoder_param_count,
    slot_mix_weight,
    slot_step_loss,
    zero_mel_slot_nce,
)
from loopear.d.spec import D_MODEL, GRID_F, GRID_T, N_FRAMES, N_MELS, PATCH_FRAMES


def test_deployed_slot_encoder_lands_in_band():
    encoder = SlotEncoder()
    count = sum(p.numel() for p in encoder.parameters())
    assert count == slot_encoder_param_count() == SLOT_ENCODER_PARAMS
    assert 680_000 <= count <= 750_000
    assert encoder.stem.n_layers == 5
    assert encoder.slot_layer.num_slots == NUM_SLOTS == 4
    assert encoder.slot_layer.num_iters == NUM_ITERS == 2
    assert isinstance(encoder.slot_layer.gru, torch.nn.GRUCell)
    assert not hasattr(encoder.stem, "pos_time")
    assert all("pos_time" not in name for name in encoder.state_dict())


def test_slot_attention_competes_over_slots_then_normalizes_frequency():
    layer = CausalSlotLayer()
    layer.eval()
    slots = torch.randn(2, 4, D_MODEL)
    frame = torch.randn(2, GRID_F, D_MODEL)
    valid = torch.ones(2, GRID_F, dtype=torch.bool)
    valid[0, 0] = False
    _updates, competition, weights = layer.attention(slots, frame, valid)
    assert competition.shape == (2, GRID_F, 4)
    assert torch.allclose(competition[valid].sum(dim=-1), torch.ones(int(valid.sum())), atol=1e-5)
    assert torch.allclose(competition[~valid], torch.zeros_like(competition[~valid]))
    mass = competition.sum(dim=1)
    expected = mass / mass.clamp_min(layer.eps)
    assert torch.allclose(weights.sum(dim=1), expected, atol=1e-5)


def test_slot_attention_softmax_stays_fp32_for_bf16_inputs():
    layer = CausalSlotLayer().eval()
    slots = torch.randn(2, 4, D_MODEL)
    frame = torch.randn(2, GRID_F, D_MODEL)
    valid = torch.ones(2, GRID_F, dtype=torch.bool)
    valid[:, 0] = False
    reference, _, _ = layer.attention(slots, frame, valid)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        updates, _competition, _weights = layer.attention(slots.bfloat16(), frame.bfloat16(), valid)
    assert updates.dtype == torch.bfloat16
    assert torch.isfinite(updates).all()
    assert torch.allclose(updates.float(), reference, atol=2e-2, rtol=2e-2)


def test_invalid_frame_carries_state_and_gru_runs_twice():
    layer = CausalSlotLayer()
    layer.eval()
    frames = torch.randn(2, 4, GRID_F, D_MODEL)
    valid = torch.ones(2, 4, GRID_F, dtype=torch.bool)
    valid[:, 1] = False
    calls = {"n": 0}
    inner = layer.gru.forward

    def _count(inputs, hidden):
        calls["n"] += 1
        return inner(inputs, hidden)

    layer.gru.forward = _count
    state = layer(frames, valid)
    assert calls["n"] == 3 * NUM_ITERS
    assert torch.allclose(state[:, 1], state[:, 0])
    assert state.shape == (2, 4, NUM_SLOTS, D_MODEL)


def test_published_slots_are_causal_and_silent_steps_are_zero():
    encoder = SlotEncoder()
    encoder.eval()
    mel = torch.randn(2, N_FRAMES, N_MELS)
    frame_valid = torch.ones(2, N_FRAMES, dtype=torch.bool)
    visible = visible_from_frames(frame_valid)
    first, summary = encoder(mel, visible)
    changed = mel.clone()
    changed[:, 20 * PATCH_FRAMES :] = torch.randn_like(changed[:, 20 * PATCH_FRAMES :])
    second, _summary = encoder(changed, visible)
    assert first.shape == (2, GRID_T, NUM_SLOTS, D_MODEL)
    assert summary.shape == (2, D_MODEL)
    assert torch.allclose(first[:, :20], second[:, :20], atol=1e-5)
    assert not torch.allclose(first[:, 20], second[:, 20], atol=1e-4)
    masked = visible.clone()
    masked[:, 10] = False
    silent, _summary = encoder(mel, masked)
    assert torch.count_nonzero(silent[:, 10]) == 0
    assert torch.count_nonzero(silent[:, 9]) > 0


def test_scene_prediction_is_the_normalized_sum_of_shared_heads():
    head = HorizonMLP()
    slots = torch.randn(2, 8, NUM_SLOTS, D_MODEL)
    pred = scene_horizon(slots, head, 4)
    window = slots[:, :-4]
    manual = head(window.reshape(-1, D_MODEL)).view(2, 4, NUM_SLOTS, D_MODEL).sum(dim=2)
    manual = F.normalize(manual, dim=-1, eps=1e-6)
    assert torch.allclose(pred, manual, atol=1e-5)
    assert torch.allclose(pred.norm(dim=-1), torch.ones(2, 4), atol=1e-5)


def test_mix_weight_ramps_and_groups_take_the_better_permutation():
    assert slot_mix_weight(0) == 0.0
    assert abs(slot_mix_weight(1000) - 0.075) < 1e-12
    assert slot_mix_weight(2000) == 0.15
    assert slot_mix_weight(9000) == 0.15
    generator = torch.Generator().manual_seed(42)
    rows, partners = mix_selection(64, generator)
    assert int(rows.numel()) > 0
    assert torch.equal(partners, (rows + 1) % 64)
    direction_a = F.normalize(torch.randn(D_MODEL), dim=0)
    direction_b = F.normalize(torch.randn(D_MODEL), dim=0)
    direction_b = direction_b - direction_a * torch.dot(direction_b, direction_a)
    direction_b = F.normalize(direction_b, dim=0)
    slots = torch.zeros(2, 5, NUM_SLOTS, D_MODEL)
    slots[:, :, 0] = direction_a
    slots[:, :, 1] = direction_a
    slots[:, :, 2] = direction_b
    slots[:, :, 3] = direction_b
    target_a = direction_a.view(1, 1, D_MODEL).expand(2, 5, D_MODEL).contiguous()
    target_b = direction_b.view(1, 1, D_MODEL).expand(2, 5, D_MODEL).contiguous()
    valid = torch.ones(2, 5, dtype=torch.bool)
    assert float(group_mixit(slots, target_a, target_b, valid)) < 1e-4
    assert float(group_mixit(slots, target_b, target_a, valid)) < 1e-4
    collapsed = direction_a.view(1, 1, 1, D_MODEL).expand(2, 5, NUM_SLOTS, D_MODEL).contiguous()
    assert float(group_mixit(collapsed, target_a, target_b, valid)) > 0.5


def test_diversity_hinge_is_zero_at_or_below_the_cosine_cap():
    tied = torch.randn(D_MODEL)
    slots = tied.view(1, 1, 1, D_MODEL).expand(2, 3, NUM_SLOTS, D_MODEL).contiguous()
    valid = torch.ones(2, 3, dtype=torch.bool)
    hinge, mean_cos = slot_diversity_stats(slots, valid)
    assert float(mean_cos) > 0.99
    assert abs(float(hinge) - (float(mean_cos) - 0.2)) < 1e-5
    orthogonal = torch.zeros(1, 1, NUM_SLOTS, D_MODEL)
    orthogonal[0, 0] = torch.eye(NUM_SLOTS, D_MODEL)
    hinge0, mean0 = slot_diversity_stats(orthogonal, torch.ones(1, 1, dtype=torch.bool))
    assert float(mean0) < 1e-5
    assert float(hinge0) == 0.0


def test_slot_loss_keeps_the_order_head_and_drops_the_variance_hinge():
    torch.manual_seed(42)
    model = SlotLoopEar()
    assert model.predictor.horizons == HORIZONS == (4, 10, 20)
    assert not any(name.startswith("order") for name in model.encoder.state_dict())
    before = {key: value.clone() for key, value in model.order_head.state_dict().items()}
    model.encoder.slot_layer.slot_mu.data.add_(0.1)
    model.ema_update(0.0)
    assert torch.allclose(model.teacher_encoder.slot_layer.slot_mu, model.encoder.slot_layer.slot_mu)
    for key, value in model.order_head.state_dict().items():
        assert torch.equal(value, before[key])
    mel = torch.randn(2, N_FRAMES, N_MELS)
    valid = torch.ones(2, N_FRAMES, dtype=torch.bool)
    rows = torch.tensor([0])
    partners = torch.tensor([1])
    out = slot_step_loss(
        model,
        mel,
        valid,
        step=1000,
        mix_mel=mel[:1],
        mix_frame_valid=valid[:1],
        mix_rows=rows,
        mix_partners=partners,
    )
    expected = (
        out["loss_nce"]
        + ORDER_WEIGHT * out["loss_order"]
        + out["lambda_slot_mix"] * out["loss_slot_mix"]
        + DIV_WEIGHT * out["loss_div"]
    )
    assert torch.allclose(out["loss"], expected)
    assert float(out["loss_var"]) > 0.0
    assert not torch.allclose(out["loss"], expected + out["loss_var"])
    assert abs(float(out["lambda_slot_mix"]) - 0.075) < 1e-6
    assert "loss_h1" not in out
    for key in ("loss", "loss_nce", "loss_order", "loss_slot_mix", "loss_div", "mean_slot_cosine", "loss_h4", "loss_h10", "loss_h20"):
        assert torch.isfinite(out[key])
    out["loss"].backward()
    assert model.order_head.fc2.weight.grad is not None
    assert model.predictor.heads[0].fc2.weight.grad is not None
    assert model.encoder.slot_layer.slot_mu.grad is not None
    assert model.teacher_encoder.slot_layer.slot_mu.grad is None


def test_zero_mel_slot_nce_starts_near_chance():
    measured = zero_mel_slot_nce(batch=4, seed=42)
    chance = chance_nce_combined(4)
    assert abs(measured - chance) < 0.15
