"""Turn raw MediaPipe landmark sequences into fixed-size model inputs.

Pipeline per sequence ``(frames, 21, 3)``:

1. **fill gaps** - frames where tracking was lost (all zeros / NaN) are
   linearly interpolated from their neighbours.
2. **hand shape** - every frame is made wrist-relative and divided by the palm
   size (wrist -> middle-MCP distance), so position and camera distance vanish.
3. **wrist trajectory** - the wrist path relative to the first frame, in palm
   units, is kept as 3 extra features so *motion* gestures (circles, forward
   pushes) are not erased by step 2.
4. **resample** - linear interpolation in time to a fixed ``seq_len`` so the
   LSTM (and a TFLite export) sees a static input shape.

Output: ``(seq_len, 66)`` float32 = 63 shape features + 3 trajectory features.
"""
from __future__ import annotations

import numpy as np

from .landmarks import MIDDLE_MCP, NUM_LANDMARKS, WRIST

FEATURE_DIM = NUM_LANDMARKS * 3 + 3
DEFAULT_SEQ_LEN = 32


def missing_mask(seq: np.ndarray) -> np.ndarray:
    """True for frames where the hand was not detected (all zeros or any NaN)."""
    flat = seq.reshape(len(seq), -1)
    return np.isnan(flat).any(axis=1) | np.all(flat == 0, axis=1)


def fill_missing(seq: np.ndarray) -> np.ndarray:
    """Linearly interpolate lost frames; edges copy the nearest valid frame."""
    seq = np.asarray(seq, dtype=np.float64).copy()
    miss = missing_mask(seq)
    if not miss.any():
        return seq
    valid = np.flatnonzero(~miss)
    if valid.size == 0:
        return np.zeros_like(seq)
    t = np.arange(len(seq))
    flat = seq.reshape(len(seq), -1)
    for k in range(flat.shape[1]):
        flat[miss, k] = np.interp(t[miss], valid, flat[valid, k])
    return flat.reshape(seq.shape)


def palm_size(frame: np.ndarray) -> float:
    return float(np.linalg.norm(frame[MIDDLE_MCP, :2] - frame[WRIST, :2]))


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linear time resampling of ``(frames, features)`` to ``(length, features)``."""
    if len(x) == length:
        return x.copy()
    if len(x) == 1:
        return np.repeat(x, length, axis=0)
    src = np.linspace(0.0, 1.0, len(x))
    dst = np.linspace(0.0, 1.0, length)
    return np.stack([np.interp(dst, src, x[:, k]) for k in range(x.shape[1])], axis=1)


def mirror(seq: np.ndarray) -> np.ndarray:
    """Flip a sequence horizontally (left hand <-> right hand)."""
    out = np.asarray(seq, dtype=np.float64).copy()
    miss = missing_mask(out)
    out[..., 0] = 1.0 - out[..., 0]
    out[miss] = 0.0
    return out


def to_features(seq: np.ndarray, seq_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    """Convert one raw ``(frames, 21, 3)`` sequence to ``(seq_len, 66)``."""
    seq = np.asarray(seq)
    if seq.ndim != 3 or seq.shape[1:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"expected (frames, 21, 3), got {seq.shape}")
    if len(seq) == 0:
        raise ValueError("empty sequence")
    seq = fill_missing(seq)
    wrist = seq[:, WRIST:WRIST + 1, :]
    sizes = np.array([palm_size(f) for f in seq])
    ref = float(np.median(sizes)) if np.any(sizes > 0) else 1.0
    ref = ref if ref > 1e-6 else 1.0
    sizes = np.where(sizes > 1e-6, sizes, ref)
    shape = (seq - wrist) / sizes[:, None, None]
    traj = (seq[:, WRIST, :] - seq[0, WRIST, :]) / ref
    feats = np.concatenate([shape.reshape(len(seq), -1), traj], axis=1)
    return resample(feats, seq_len).astype(np.float32)


def batch_features(seqs, seq_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    return np.stack([to_features(s, seq_len) for s in seqs])
