"""Export a trained checkpoint for edge deployment and benchmark it on CPU.

Always produced:
- TorchScript (``.ts.pt``) - loads with plain ``torch.jit.load`` on a Pi;
- dynamic int8 quantised TorchScript - LSTM/Linear weights in int8.

Produced when the optional toolchain is installed (skipped with a reason
otherwise, so the pipeline never hard-fails on a minimal install):
- ONNX (``pip install onnx onnxscript``);
- TFLite via Google's AI Edge Torch (``pip install ai-edge-torch``).
"""
from __future__ import annotations

import inspect
import io
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from .model import SignLSTM, count_parameters


def _example_input(model: SignLSTM) -> torch.Tensor:
    return torch.zeros(1, model.cfg.seq_len, model.cfg.input_dim)


def serialized_size(model: torch.nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell()


def quantize_int8(model: SignLSTM) -> torch.nn.Module:
    """Dynamic int8 quantisation of LSTM + Linear layers (CPU inference)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)


def export_torchscript(model: torch.nn.Module, example: torch.Tensor, path: Path) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(model.eval(), example)
    traced.save(str(path))
    return path


def export_onnx(model: SignLSTM, path: Path) -> Path:
    kwargs = {"input_names": ["landmarks"], "output_names": ["logits"], "opset_version": 17}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model.eval(), (_example_input(model),), str(path), **kwargs)
    return path


def export_tflite(model: SignLSTM, path: Path) -> Path:
    import ai_edge_torch  # optional dependency

    edge = ai_edge_torch.convert(model.eval(), (_example_input(model),))
    edge.export(str(path))
    return path


def export_all(model: SignLSTM, out_dir: str | Path, stem: str = "signlstm") -> dict:
    """Run every exporter; return {format: path or 'skipped: reason'}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    example = _example_input(model)
    results: dict[str, str] = {}
    results["torchscript"] = str(export_torchscript(model, example, out / f"{stem}.ts.pt"))
    try:
        q = quantize_int8(model)
        results["torchscript_int8"] = str(export_torchscript(q, example, out / f"{stem}.int8.ts.pt"))
    except Exception as exc:  # quantised engines are missing on some platforms
        results["torchscript_int8"] = f"skipped: {type(exc).__name__}: {exc}"
    for name, fn, suffix in (("onnx", export_onnx, "onnx"), ("tflite", export_tflite, "tflite")):
        try:
            results[name] = str(fn(model, out / f"{stem}.{suffix}"))
        except ImportError as exc:
            results[name] = f"skipped: optional dependency missing ({exc.name})"
        except Exception as exc:
            results[name] = f"skipped: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    return results


@torch.no_grad()
def benchmark(model: torch.nn.Module, seq_len: int, input_dim: int, runs: int = 200,
              warmup: int = 20, threads: int | None = 1) -> dict:
    """Batch-1 CPU latency (the real-time case). Single thread mimics a busy Pi core."""
    if threads:
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
    x = torch.randn(1, seq_len, input_dim)
    model.eval()
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    if threads:
        torch.set_num_threads(prev)
    t = np.asarray(times)
    return {"mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95)), "windows_per_s": float(1000 / t.mean())}


def model_card(model: SignLSTM) -> dict:
    return {"parameters": count_parameters(model),
            "fp32_kb": round(serialized_size(model) / 1024, 1),
            "input_shape": [1, model.cfg.seq_len, model.cfg.input_dim]}
