import torch

from loopear.d.causal import visible_from_frames
from loopear.d.convglu import CausalConvGLU
from loopear.d.hybrid import STEM_SCHEDULE, CausalTokenAttention, HybridSlotEncoder, align_stem
from loopear.d.slot import NUM_SLOTS, SlotEncoder
from loopear.d.spec import D_MODEL, N_FRAMES, N_MELS


def test_showdown_encoders_stay_near_700k():
    hybrid = HybridSlotEncoder()
    slots = SlotEncoder()
    hybrid_count = sum(p.numel() for p in hybrid.parameters())
    slot_count = sum(p.numel() for p in slots.parameters())
    assert 680_000 <= hybrid_count <= 750_000
    assert 680_000 <= slot_count <= 750_000
    assert hybrid.slot_layer.num_slots == NUM_SLOTS == 4
    assert float(hybrid.gate.detach()) == -2.0
    assert STEM_SCHEDULE == ("conv", "attn", "conv", "attn", "conv")
    kinds = [type(block) for block in hybrid.stem.blocks]
    assert kinds == [CausalConvGLU, CausalTokenAttention, CausalConvGLU, CausalTokenAttention, CausalConvGLU]


def test_gated_residual_matches_the_published_formula():
    encoder = HybridSlotEncoder().eval()
    mel = torch.randn(2, N_FRAMES, N_MELS)
    frame_valid = torch.ones(2, N_FRAMES, dtype=torch.bool)
    frame_valid[:, -4:] = False
    visible = visible_from_frames(frame_valid)
    with torch.no_grad():
        stem_tokens = encoder.stem(mel, visible)
        slot_out = encoder.slot_layer(stem_tokens, visible)
        stem_out = align_stem(stem_tokens, visible)
        expected = slot_out + torch.sigmoid(encoder.gate) * stem_out
        time_ok = visible.any(dim=-1).to(dtype=expected.dtype)
        expected = expected * time_ok[:, :, None, None]
        slots, _summary = encoder(mel, visible)
    assert slots.shape == (2, visible.shape[1], NUM_SLOTS, D_MODEL)
    assert torch.allclose(slots, expected, atol=1e-5)
    assert torch.count_nonzero(encoder.gate + 2.0) == 0


def test_hybrid_slots_do_not_read_the_future():
    encoder = HybridSlotEncoder().eval()
    left = torch.randn(1, N_FRAMES, N_MELS)
    right = left.clone()
    right[:, N_FRAMES // 2 :] = torch.randn(1, N_FRAMES // 2, N_MELS)
    valid = torch.ones(1, N_FRAMES, dtype=torch.bool)
    visible = visible_from_frames(valid)
    with torch.no_grad():
        early, _left_summary = encoder(left, visible)
        later, _right_summary = encoder(right, visible)
    cutoff = visible.shape[1] // 2
    assert torch.allclose(early[:, :cutoff], later[:, :cutoff], atol=1e-5)


if __name__ == "__main__":
    test_showdown_encoders_stay_near_700k()
    test_gated_residual_matches_the_published_formula()
    test_hybrid_slots_do_not_read_the_future()
    print("ok")
