"""Training, evaluation and checkpoint I/O."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import ModelConfig, SignLSTM
from .preprocess import DEFAULT_SEQ_LEN, batch_features


@dataclass
class TrainConfig:
    epochs: int = 25
    batch_size: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.2
    patience: int = 6
    crop_copies: int = 1      # extra random temporal crops per training sequence
    crop_range: tuple[float, float] = (0.5, 0.9)
    seed: int = 0


@dataclass
class TrainResult:
    model: SignLSTM
    labels: list[str]
    history: list[dict] = field(default_factory=list)
    best_val_acc: float = 0.0
    seconds: float = 0.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def temporal_crops(seqs, y: np.ndarray, rng: np.random.Generator, copies: int,
                   frac: tuple[float, float] = (0.5, 0.9)):
    """Random contiguous crops of each sequence (same label).

    A live recogniser classifies a gesture while it is still being performed, so
    the model must also recognise the first half of a wave or a circle.
    """
    out_s, out_y = [], []
    for s, label in zip(seqs, y):
        for _ in range(copies):
            n = max(2, int(round(len(s) * rng.uniform(*frac))))
            start = int(rng.integers(0, len(s) - n + 1))
            out_s.append(s[start:start + n])
            out_y.append(label)
    return out_s, np.asarray(out_y, dtype=np.int64)


def _split(n: int, val_fraction: float, rng: np.random.Generator):
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction))) if val_fraction > 0 else 0
    return idx[n_val:], idx[:n_val]


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outs = [model(torch.from_numpy(x[i:i + batch_size])).numpy()
            for i in range(0, len(x), batch_size)]
    return np.concatenate(outs) if outs else np.zeros((0, 0), dtype=np.float32)


def train_model(seqs, y: np.ndarray, labels: list[str], seq_len: int = DEFAULT_SEQ_LEN,
                tcfg: TrainConfig | None = None, mcfg: ModelConfig | None = None,
                verbose: bool = True) -> TrainResult:
    """Train on raw landmark sequences. Keeps the best validation checkpoint."""
    tcfg = tcfg or TrainConfig()
    set_seed(tcfg.seed)
    rng = np.random.default_rng(tcfg.seed)
    y = np.asarray(y, dtype=np.int64)
    tr, va = _split(len(seqs), tcfg.val_fraction, rng)
    train_seqs, train_y = [seqs[i] for i in tr], y[tr]
    if tcfg.crop_copies:
        cs, cy = temporal_crops(train_seqs, train_y, rng, tcfg.crop_copies, tcfg.crop_range)
        train_seqs, train_y = train_seqs + cs, np.concatenate([train_y, cy])
    x_val, y_val = batch_features([seqs[i] for i in va], seq_len), y[va]
    mcfg = mcfg or ModelConfig(num_classes=len(labels), seq_len=seq_len)
    model = SignLSTM(mcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    xt = torch.from_numpy(batch_features(train_seqs, seq_len))
    yt = torch.from_numpy(train_y)

    result = TrainResult(model=model, labels=list(labels))
    best_state, bad_epochs, t0 = None, 0, time.perf_counter()
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt))
        total = 0.0
        for i in range(0, len(xt), tcfg.batch_size):
            b = perm[i:i + tcfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        train_loss = total / max(len(xt), 1)
        val_acc = (float((predict_logits(model, x_val).argmax(1) == y_val).mean())
                   if len(va) else 0.0)
        result.history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                               "val_acc": round(val_acc, 4)})
        if verbose:
            print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val_acc {val_acc:.3f}")
        if val_acc > result.best_val_acc or best_state is None:
            result.best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg.patience:
                if verbose:
                    print(f"early stop: no val improvement for {tcfg.patience} epochs")
                break
    model.load_state_dict(best_state)
    model.eval()
    result.seconds = time.perf_counter() - t0
    return result


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def evaluate(model: nn.Module, seqs, y: np.ndarray, labels: list[str],
             seq_len: int = DEFAULT_SEQ_LEN) -> dict:
    """Accuracy, macro-F1, per-class precision/recall and confusion matrix."""
    x = batch_features(seqs, seq_len)
    pred = predict_logits(model, x).argmax(1)
    y = np.asarray(y)
    cm = confusion_matrix(y, pred, len(labels))
    per_class = {}
    for i, name in enumerate(labels):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1)}
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion": cm.tolist(),
        "labels": list(labels),
    }


def format_report(metrics: dict) -> str:
    """Render evaluation metrics as a Markdown report."""
    labels = metrics["labels"]
    lines = [f"**Accuracy:** {metrics['accuracy']:.3f}  |  **Macro-F1:** {metrics['macro_f1']:.3f}",
             "", "| class | precision | recall | f1 |", "|---|---|---|---|"]
    for name, m in metrics["per_class"].items():
        lines.append(f"| {name} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} |")
    lines += ["", "Confusion matrix (rows = true, cols = predicted):", "",
              "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for name, row in zip(labels, metrics["confusion"]):
        lines.append(f"| **{name}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def save_checkpoint(path: str | Path, model: SignLSTM, labels: list[str], extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.cfg.to_dict(),
                "labels": list(labels), "extra": extra or {}}, path)
    return path


def load_checkpoint(path: str | Path) -> tuple[SignLSTM, list[str], dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = SignLSTM(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, list(ckpt["labels"]), dict(ckpt.get("extra", {}))
