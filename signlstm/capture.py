"""Optional webcam capture with MediaPipe Hands.

Not needed for training or tests. Requires ``pip install mediapipe opencv-python``
and a camera. Records labelled sequences into an ``.npz`` compatible with
``signlstm train --data``, or runs live recognition with a trained model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataio import load_sequences, save_sequences


def _open():
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - hardware path
        raise SystemExit("capture needs: pip install mediapipe opencv-python") from exc
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.5,
                                     min_tracking_confidence=0.5)
    return cv2, hands


def landmarks_from_result(result) -> np.ndarray | None:
    """Convert a MediaPipe Hands result to a (21, 3) array (None if no hand)."""
    if not getattr(result, "multi_hand_landmarks", None):
        return None
    lm = result.multi_hand_landmarks[0].landmark
    return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)


def frames(camera: int = 0, max_frames: int | None = None):  # pragma: no cover - hardware
    cv2, hands = _open()
    cap = cv2.VideoCapture(camera)
    n = 0
    try:
        while cap.isOpened() and (max_frames is None or n < max_frames):
            ok, img = cap.read()
            if not ok:
                break
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            yield landmarks_from_result(res)
            n += 1
    finally:
        cap.release()


def record(label: str, samples: int, frames_per_sample: int, out: str | Path,
           camera: int = 0) -> Path:  # pragma: no cover - hardware
    """Record ``samples`` sequences of one gesture and append them to ``out``."""
    out = Path(out)
    seqs, labels = load_sequences(out) if out.exists() else ([], [])
    for i in range(samples):
        input(f"[{label}] sample {i + 1}/{samples} - press Enter and perform the sign")
        seq = [f if f is not None else np.zeros((21, 3), np.float32)
               for f in frames(camera, frames_per_sample)]
        seqs.append(np.stack(seq))
        labels.append(label)
    return save_sequences(out, seqs, labels)
