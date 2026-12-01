"""Causal hold, sealed-path refusal, and the reported operating point."""

from pathlib import Path

import numpy as np
import pytest

from benchmarks.tinyear_bench.adapters import SpectralSubtractionFlux
from benchmarks.tinyear_bench.data import causal_resample, refuse_sealed
from benchmarks.tinyear_bench.grid import hold_to_grid
from benchmarks.tinyear_bench.metrics import recall_at_fpr
from loopear.d.spec import SR


def test_hold_ignores_a_future_frame() -> None:
    grid, held = hold_to_grid(np.array([0.032, 0.064]), np.array([1.0, 2.0]), 0.08)
    assert np.allclose(grid, [0.02, 0.04, 0.06, 0.08])
    assert np.allclose(held, [0.0, 1.0, 1.0, 2.0])


def test_spectral_prefix_matches() -> None:
    rng = np.random.default_rng(0)
    wave = rng.standard_normal(3 * SR).astype(np.float32)
    model = SpectralSubtractionFlux()
    model.calibrate(wave[:SR])
    full = model.stream(wave)
    cut = 2 * SR
    prefix = model.stream(wave[:cut])
    kept = full.times_s <= (cut / SR) + 1e-9
    assert int(kept.sum()) >= 2
    assert np.allclose(full.score[kept], prefix.score[: int(kept.sum())])


def test_resample_does_not_read_the_future() -> None:
    wave = np.zeros(4800, dtype=np.float32)
    wave[-1] = 50.0
    early = causal_resample(wave[:-20], 24000, SR)
    full = causal_resample(wave, 24000, SR)
    assert np.allclose(full[: len(early)], early)


def test_sealed_label_path_is_refused() -> None:
    with pytest.raises(PermissionError):
        refuse_sealed(Path("labels/test/fold4_room1.csv"))


def test_recall_at_five_percent_uses_the_real_negatives() -> None:
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.2, 0.1, 0.0])
    found = recall_at_fpr(labels, scores, 0.05)
    assert found is not None
    assert found["fpr"] <= 0.05
    assert found["recall"] == pytest.approx(0.75)
