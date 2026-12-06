"""A small, edge-friendly LSTM classifier.

Design choices for edge deployment (Raspberry Pi / TFLite):
- unidirectional LSTM -> can run frame-by-frame and converts cleanly;
- fixed input shape ``(1, seq_len, 66)``;
- ~33k parameters with the defaults (~145 KB TorchScript fp32, ~64 KB dynamic int8).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .preprocess import DEFAULT_SEQ_LEN, FEATURE_DIM


@dataclass
class ModelConfig:
    num_classes: int
    input_dim: int = FEATURE_DIM
    seq_len: int = DEFAULT_SEQ_LEN
    proj_dim: int = 48
    hidden: int = 64
    layers: int = 1
    dropout: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)


class SignLSTM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = nn.LayerNorm(cfg.input_dim)
        self.proj = nn.Sequential(nn.Linear(cfg.input_dim, cfg.proj_dim), nn.ReLU())
        self.lstm = nn.LSTM(cfg.proj_dim, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                            dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, input_dim) -> logits (batch, num_classes)."""
        h = self.proj(self.norm(x))
        out, _ = self.lstm(h)
        return self.head(self.drop(out[:, -1]))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
