import random

import numpy as np
import torch

from loopear.d.causal import CausalLoopEarD, causal_step_loss
from loopear.d.spec import N_FRAMES, N_MELS
from scripts.train_akash_20000 import (
    HUGE_GRAD_NORM,
    capture_checkpoint,
    checkpoint_is_full,
    restore_checkpoint,
    update_allowed,
)


class _Crops:
    def __init__(self) -> None:
        self.generator = torch.Generator().manual_seed(11)
        self._draw = 0


def _step(model: CausalLoopEarD, opt: torch.optim.Optimizer, scaler: torch.amp.GradScaler, mix: torch.Generator, crops: _Crops) -> None:
    mel = torch.randn(2, N_FRAMES, N_MELS)
    valid = torch.ones(2, N_FRAMES, dtype=torch.bool)
    valid[:, -4:] = False
    model.train()
    out = causal_step_loss(model, mel, valid)
    opt.zero_grad(set_to_none=True)
    scaler.scale(out["loss"]).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.student_parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    model.ema_update(0.99)
    crops._draw += 2
    torch.randn(1)
    np.random.rand()
    random.random()
    mix.manual_seed(int(mix.initial_seed()) + 1)


def _flat(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([param.detach().flatten().cpu() for param in module.parameters()])


def test_full_state_roundtrip_and_encoder_only_refusal() -> None:
    torch.manual_seed(3)
    first = CausalLoopEarD(separation=False)
    opt = torch.optim.AdamW(first.student_parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    mix = torch.Generator().manual_seed(5)
    crops = _Crops()
    _step(first, opt, scaler, mix, crops)
    blob = capture_checkpoint(first, opt, scaler, mix, crops, 4, "run1_attn", 2)
    assert checkpoint_is_full(blob)
    saved_encoder = _flat(first.encoder).clone()
    saved_teacher = _flat(first.teacher_encoder).clone()
    saved_predictor = _flat(first.predictor).clone()
    saved_order = _flat(first.order_head).clone()
    saved_moment = opt.state_dict()["state"][0]["exp_avg"].clone()
    saved_crop = crops.generator.get_state().clone()

    second = CausalLoopEarD(separation=False)
    opt2 = torch.optim.AdamW(second.student_parameters(), lr=1e-3)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    mix2 = torch.Generator().manual_seed(99)
    crops2 = _Crops()
    restore_checkpoint(second, opt2, scaler2, mix2, crops2, blob, "run1_attn", 4)
    assert torch.equal(saved_encoder, _flat(second.encoder))
    assert torch.equal(saved_teacher, _flat(second.teacher_encoder))
    assert torch.equal(saved_predictor, _flat(second.predictor))
    assert torch.equal(saved_order, _flat(second.order_head))
    assert torch.equal(saved_moment, opt2.state_dict()["state"][0]["exp_avg"])
    assert torch.equal(saved_crop, crops2.generator.get_state())
    assert crops2._draw == 2
    assert all(not param.requires_grad for param in second.teacher_encoder.parameters())

    encoder_only = {"encoder": blob["encoder"], "name": "run1_attn", "step": 4}
    assert not checkpoint_is_full(encoder_only)
    try:
        restore_checkpoint(second, opt2, scaler2, mix2, crops2, encoder_only, "run1_attn", 4)
    except SystemExit as exc:
        assert "not a resume" in str(exc)
    else:
        raise AssertionError("encoder-only checkpoint was accepted")


def test_huge_gradient_is_skipped() -> None:
    assert update_allowed(2.5)
    assert update_allowed(HUGE_GRAD_NORM)
    assert not update_allowed(HUGE_GRAD_NORM * 10)
    assert not update_allowed(float("inf"))
    assert not update_allowed(float("nan"))


if __name__ == "__main__":
    test_full_state_roundtrip_and_encoder_only_refusal()
    test_huge_gradient_is_skipped()
    print("ok")
