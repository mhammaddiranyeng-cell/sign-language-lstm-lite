"""Inference: single-sequence prediction and a real-time streaming recogniser."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .model import SignLSTM
from .preprocess import missing_mask, to_features
from .train import load_checkpoint


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: dict[str, float]


class Predictor:
    def __init__(self, model: SignLSTM, labels: list[str]):
        self.model = model.eval()
        self.labels = labels
        self.seq_len = model.cfg.seq_len

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "Predictor":
        model, labels, _ = load_checkpoint(path)
        return cls(model, labels)

    @torch.no_grad()
    def predict(self, seq: np.ndarray) -> Prediction:
        """Classify one raw landmark sequence ``(frames, 21, 3)``."""
        x = torch.from_numpy(to_features(seq, self.seq_len)[None])
        probs = torch.softmax(self.model(x), dim=-1)[0].numpy()
        i = int(probs.argmax())
        return Prediction(self.labels[i], float(probs[i]),
                          {n: float(p) for n, p in zip(self.labels, probs)})


@dataclass
class GestureEvent:
    frame: int
    label: str
    confidence: float


class StreamingRecognizer:
    """Sliding-window recogniser for a live landmark stream.

    Every ``stride`` frames the last ``window`` frames are classified. Runs of
    ``gap`` or more no-hand frames split the stream: only the segment after the
    most recent gap is classified, so a window never blends two gestures through
    an interpolated gap, and a hand that just left resets the recogniser.
    A gesture is *emitted* once ``votes`` consecutive windows agree with
    confidence >= ``min_conf`` (debouncing flicker between similar classes), and
    the same label is not re-emitted until a different label or a gap is seen.
    """

    def __init__(self, predictor: Predictor, window: int = 36, stride: int = 4,
                 min_conf: float = 0.75, votes: int = 2, gap: int = 4,
                 min_frames: int = 16):
        self.p = predictor
        self.window, self.stride = window, stride
        self.min_conf, self.votes = min_conf, votes
        self.gap, self.min_frames = gap, min_frames
        self.buf: deque[np.ndarray] = deque(maxlen=window)
        self.recent: deque[str | None] = deque(maxlen=votes)
        self.frame = 0
        self.last_emitted: str | None = None

    def _current_segment(self, seq: np.ndarray) -> np.ndarray | None:
        """Frames after the last no-hand gap; None if the hand is currently gone."""
        miss = missing_mask(seq)
        if miss[-self.gap:].all():
            return None
        run, start = 0, 0
        for i, m in enumerate(miss):
            run = run + 1 if m else 0
            if run >= self.gap:
                start = i + 1
        return seq[start:]

    def push(self, frame_landmarks: np.ndarray | None) -> GestureEvent | None:
        """Feed one frame (21x3, or None when no hand was detected)."""
        if frame_landmarks is None:
            frame_landmarks = np.zeros((21, 3), dtype=np.float32)
        self.buf.append(np.asarray(frame_landmarks, dtype=np.float32))
        self.frame += 1
        if len(self.buf) < self.min_frames or self.frame % self.stride:
            return None
        seg = self._current_segment(np.stack(self.buf))
        if seg is None:  # hand left the frame: reset so the next sign can repeat
            self.recent.clear()
            self.last_emitted = None
            return None
        if len(seg) < self.min_frames:
            return None
        pred = self.p.predict(seg)
        self.recent.append(pred.label if pred.confidence >= self.min_conf else None)
        counts = Counter(self.recent)
        label, n = counts.most_common(1)[0]
        if label is not None and n >= self.votes and label != self.last_emitted:
            self.last_emitted = label
            return GestureEvent(self.frame, label, pred.confidence)
        return None

    def run(self, frames) -> list[GestureEvent]:
        return [e for f in frames if (e := self.push(f)) is not None]
