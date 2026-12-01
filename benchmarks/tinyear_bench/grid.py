"""Shared 20 ms grid and causal sample-and-hold."""

from __future__ import annotations

import importlib
import math

import numpy as np

SR = 16000
GRID_HOP_S = 0.020
SILENT_NCE_MIN = 4.290
NATIVE_HOPS = {
    "silero_vad_v6": 512 / SR,
    "ten_vad": 0.016,
    "firered_vad": 0.010,
    "spectral_subtraction_flux": 0.020,
    "run5_attn_slots": 0.040,
    "run1_attn": 0.040,
}

_GRID_MODULES = (
    "loopear.d.spec",
    "loopear.d.causal",
    "loopear.d.slot",
    "loopear.d.frontend",
    "loopear.d.model",
    "loopear.d.objective",
    "loopear.d.convglu",
)
_GRID_ATTRS = ("N_FRAMES", "GRID_T", "CROP_SAMPLES", "CROP_SECONDS")


def snapshot_grid() -> dict[str, dict[str, int | float]]:
    saved: dict[str, dict[str, int | float]] = {}
    for name in _GRID_MODULES:
        module = importlib.import_module(name)
        saved[name] = {
            attr: getattr(module, attr) for attr in _GRID_ATTRS if hasattr(module, attr)
        }
    return saved


def restore_grid(saved: dict[str, dict[str, int | float]]) -> None:
    for name, values in saved.items():
        module = importlib.import_module(name)
        for attr, value in values.items():
            setattr(module, attr, value)


def hold_to_grid(
    times_s: np.ndarray,
    values: np.ndarray,
    duration_s: float,
    hop_s: float = GRID_HOP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold the latest value whose native frame has already ended.

    Grid bin i ends at (i + 1) * hop. A native frame that ends after that time
    is not visible yet. Bins before the first completed frame stay zero.
    """
    times = np.asarray(times_s, dtype=np.float64)
    raw = np.asarray(values)
    if times.ndim != 1:
        raise ValueError("frame times must be one-dimensional")
    if len(times) != len(raw):
        raise ValueError("times and values must have the same length")
    if hop_s <= 0:
        raise ValueError("grid hop must be positive")
    n_bins = int(math.floor(float(duration_s) / hop_s))
    grid_t = (np.arange(n_bins, dtype=np.float64) + 1.0) * hop_s
    if n_bins == 0:
        empty = np.zeros((0,) + raw.shape[1:], dtype=np.float64)
        return grid_t, empty
    if len(times) == 0:
        return grid_t, np.zeros((n_bins,) + raw.shape[1:], dtype=np.float64)
    if np.any(np.diff(times) < -1e-9):
        raise ValueError("frame times must be sorted")
    index = np.searchsorted(times, grid_t, side="right") - 1
    out = np.zeros((n_bins,) + raw.shape[1:], dtype=np.float64)
    valid = index >= 0
    out[valid] = raw[index[valid]]
    return grid_t, out


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value
