"""Dataset file format: variable-length landmark sequences in one ``.npz``.

Keys: ``frames`` (total_frames, 21, 3) float32, ``lengths`` (N,) int,
``labels`` (N,) str. No pickling, so files are safe to share and load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_sequences(path: str | Path, seqs, label_names) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(seqs) != len(label_names):
        raise ValueError("seqs and label_names must have the same length")
    frames = np.concatenate([np.asarray(s, np.float32) for s in seqs]) if seqs else \
        np.zeros((0, 21, 3), np.float32)
    np.savez_compressed(path, frames=frames,
                        lengths=np.array([len(s) for s in seqs], dtype=np.int64),
                        labels=np.array(list(label_names), dtype=str))
    return path


def load_sequences(path: str | Path):
    """Return (list of sequences, list of label names)."""
    with np.load(path, allow_pickle=False) as data:
        frames, lengths, labels = data["frames"], data["lengths"], data["labels"]
    bounds = np.cumsum(np.concatenate([[0], lengths]))
    seqs = [frames[bounds[i]:bounds[i + 1]] for i in range(len(lengths))]
    return seqs, [str(x) for x in labels]


def encode_labels(names, classes: list[str] | None = None):
    """Map label names to ints. Returns (y, classes)."""
    classes = classes or sorted(set(names))
    index = {c: i for i, c in enumerate(classes)}
    missing = set(names) - set(index)
    if missing:
        raise ValueError(f"labels not in class list: {sorted(missing)}")
    return np.array([index[n] for n in names], dtype=np.int64), list(classes)
