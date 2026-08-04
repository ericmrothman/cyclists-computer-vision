"""Inference device selection.

Ultralytics auto-detects and uses a CUDA GPU on its own with zero code
changes, but it does NOT do the equivalent auto-detection for Apple's MPS
backend — a model loaded with plain `YOLO(weights)` on an Apple Silicon
Mac will silently run on CPU even though a usable GPU is sitting right
there. Calling `model.to(select_device())` once, right after loading each
model, is enough: every downstream `.predict()`/`.track()` call on that
model — including ones buried in other modules — picks up the model's
device automatically without needing a `device=` argument threaded
through every call site.

Ported verbatim from the pre-rebuild codebase — spec.md says explicitly
to keep this as-is.
"""

import torch


def select_device(preferred=None):
    """Best available inference device.

    Pass `preferred` (e.g. from a --device CLI flag) to force a specific
    device; otherwise picks CUDA > MPS > CPU, in that order, based on
    what's actually available on this machine.
    """
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
