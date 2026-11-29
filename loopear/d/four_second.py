import importlib

RAW_SAMPLES: int = 64000
HOP_SAMPLES: int = 160
WIN_SAMPLES: int = 400
N_FFT: int = 400
PATCH_FRAMES: int = 4
RAW_FRAMES: int = 1 + (RAW_SAMPLES - N_FFT) // HOP_SAMPLES
PAD_FRAMES: int = (PATCH_FRAMES - (RAW_FRAMES % PATCH_FRAMES)) % PATCH_FRAMES
N_FRAMES: int = RAW_FRAMES + PAD_FRAMES
GRID_T: int = N_FRAMES // PATCH_FRAMES
CROP_SAMPLES: int = RAW_SAMPLES

_MODULES = (
    "loopear.d.spec",
    "loopear.d.causal",
    "loopear.d.slot",
    "loopear.d.frontend",
    "loopear.d.model",
    "loopear.d.objective",
    "loopear.d.convglu",
)


def apply_four_second_grid() -> dict[str, int]:
    if RAW_FRAMES != 398 or PAD_FRAMES != 2 or N_FRAMES != 400 or GRID_T != 100:
        raise RuntimeError("4.0 s grid constants drifted")
    if CROP_SAMPLES != 64000:
        raise RuntimeError("crop is not 64000 samples")
    for name in _MODULES:
        module = importlib.import_module(name)
        if hasattr(module, "N_FRAMES"):
            module.N_FRAMES = N_FRAMES
        if hasattr(module, "GRID_T"):
            module.GRID_T = GRID_T
        if hasattr(module, "CROP_SAMPLES"):
            module.CROP_SAMPLES = CROP_SAMPLES
        if hasattr(module, "CROP_SECONDS"):
            module.CROP_SECONDS = CROP_SAMPLES / float(module.SR)
    return {
        "crop_samples": CROP_SAMPLES,
        "raw_frames": RAW_FRAMES,
        "padded_frames": N_FRAMES,
        "grid_t": GRID_T,
        "invalid_pad_frames": PAD_FRAMES,
    }
