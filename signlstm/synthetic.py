"""Synthetic MediaPipe-style landmark sequences for six gesture classes.

Real sign-language datasets are large and often licence-restricted, so the
pipeline ships with a generator that produces *plausible* hand-landmark
sequences: each class combines a hand shape (finger curls) with a motion
primitive (wave, nod, circle, ...). Every sample is randomised in position,
size, rotation, speed, phase, handedness and sensor noise, and some frames are
dropped exactly like MediaPipe does when tracking is lost (all-zero frame).

These are motion primitives *inspired by* common signs, not a linguistic
dataset. Swap in real captures (``signlstm capture``) for a real deployment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import hand_pose, place_in_image, rotation_matrix

OPEN = [0.0, 0.0, 0.0, 0.0, 0.0]
FIST = [0.9, 1.0, 1.0, 1.0, 1.0]

GESTURES: dict[str, str] = {
    "hello": "open palm waving side to side (roll oscillation)",
    "yes": "closed fist nodding up and down",
    "no": "index + middle fingers snapping shut against the thumb",
    "thanks": "flat hand moving forward and down from the chin",
    "please": "open palm circling on the chest",
    "stop": "open palm held still facing the camera",
}
LABELS = list(GESTURES)


@dataclass
class SynthConfig:
    min_frames: int = 24
    max_frames: int = 48
    noise: float = 0.006          # landmark jitter, in hand-size units
    drop_prob: float = 0.05       # chance a frame is lost (all zeros)
    mirror_prob: float = 0.3      # chance of a left hand (mirrored x)


def _frame(label: str, t: float, amp: float, rng_curls: np.ndarray):
    """Return (curls, roll, pitch, dx, dy, dz) for normalised time t in [0, 1]."""
    two_pi = 2 * np.pi
    if label == "hello":
        return OPEN + rng_curls, 0.45 * amp * np.sin(two_pi * 2 * t), 0.0, 0.0, 0.0, 0.0
    if label == "yes":
        nod = np.sin(two_pi * 2 * t)
        return FIST + rng_curls, 0.0, 0.5 * amp * nod, 0.0, 0.35 * amp * nod, 0.0
    if label == "no":
        snap = 0.5 - 0.5 * np.cos(two_pi * 2 * t)  # 0 -> 1 -> 0 twice
        curls = np.array([0.35, snap * 0.85, snap * 0.85, 1.0, 1.0])
        return curls + rng_curls, 0.0, 0.0, 0.0, 0.0, 0.0
    if label == "thanks":
        return OPEN + rng_curls, 0.0, -0.6 * t, 0.0, 1.6 * amp * t, -0.8 * t
    if label == "please":
        ang = two_pi * 1.5 * t
        return OPEN + rng_curls, 0.0, 0.0, 0.9 * amp * np.cos(ang), 0.9 * amp * np.sin(ang), 0.0
    if label == "stop":
        return OPEN + rng_curls, 0.0, 0.0, 0.0, 0.0, 0.0
    raise KeyError(f"unknown gesture {label!r}; choose from {LABELS}")


def generate_sequence(label: str, rng: np.random.Generator,
                      cfg: SynthConfig | None = None) -> np.ndarray:
    """Generate one raw sequence of shape (frames, 21, 3) in image coordinates."""
    cfg = cfg or SynthConfig()
    n = int(rng.integers(cfg.min_frames, cfg.max_frames + 1))
    scale = rng.uniform(0.12, 0.25)
    wrist = (rng.uniform(0.35, 0.65), rng.uniform(0.55, 0.8))
    base_rot = (rng.normal(0, 0.15), rng.normal(0, 0.15), rng.normal(0, 0.2))
    amp = rng.uniform(0.7, 1.3)
    phase = rng.uniform(0, 0.15)
    speed = rng.uniform(0.85, 1.15)
    curl_jitter = rng.normal(0, 0.05, size=5)
    mirror = rng.random() < cfg.mirror_prob

    seq = np.zeros((n, 21, 3))
    for i in range(n):
        t = min(1.0, phase + speed * i / max(n - 1, 1))
        curls, roll, pitch, dx, dy, dz = _frame(label, t, amp, curl_jitter)
        local = hand_pose(curls)
        local[:, 2] += dz
        rot = rotation_matrix(base_rot[0] + roll, base_rot[1] + pitch, base_rot[2])
        pts = place_in_image(local, (wrist[0] + dx * scale, wrist[1] + dy * scale), scale, rot)
        pts += rng.normal(0, cfg.noise * scale, size=pts.shape)
        if mirror:
            pts[:, 0] = 1.0 - pts[:, 0]
        seq[i] = pts
    drop = rng.random(n) < cfg.drop_prob
    drop[0] = drop[-1] = False  # keep endpoints so interpolation has anchors
    seq[drop] = 0.0
    return seq.astype(np.float32)


def make_dataset(per_class: int = 100, seed: int = 0, cfg: SynthConfig | None = None,
                 labels: list[str] | None = None):
    """Return (list of variable-length sequences, int labels array, label names)."""
    labels = labels or LABELS
    rng = np.random.default_rng(seed)
    seqs, ys = [], []
    for y, name in enumerate(labels):
        for _ in range(per_class):
            seqs.append(generate_sequence(name, rng, cfg))
            ys.append(y)
    order = rng.permutation(len(seqs))
    return [seqs[i] for i in order], np.asarray(ys, dtype=np.int64)[order], list(labels)
