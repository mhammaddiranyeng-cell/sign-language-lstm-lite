"""Command line interface: ``python -m signlstm <command>``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dataio import encode_labels, load_sequences, save_sequences
from .synthetic import LABELS, SynthConfig, generate_sequence, make_dataset

TEST_SEED_OFFSET = 10_000  # synthetic test data never overlaps training seeds


def _load_or_synth(args, seed: int, classes: list[str] | None = None):
    if getattr(args, "data", None):
        seqs, names = load_sequences(args.data)
        y, classes = encode_labels(names, classes)
        return seqs, y, classes
    seqs, y, names = make_dataset(args.per_class, seed=seed, labels=classes)
    return seqs, y, names


def cmd_generate(args):
    seqs, y, labels = make_dataset(args.per_class, seed=args.seed)
    path = save_sequences(args.out, seqs, [labels[i] for i in y])
    print(f"wrote {len(seqs)} sequences ({len(labels)} classes) -> {path}")


def cmd_train(args):
    from .train import TrainConfig, evaluate, format_report, save_checkpoint, train_model

    seqs, y, labels = _load_or_synth(args, args.seed)
    print(f"training on {len(seqs)} sequences, classes: {', '.join(labels)}")
    res = train_model(seqs, y, labels, seq_len=args.seq_len,
                      tcfg=TrainConfig(epochs=args.epochs, seed=args.seed, lr=args.lr))
    print(f"best val acc {res.best_val_acc:.3f} in {res.seconds:.1f}s")
    extra = {"history": res.history, "source": args.data or "synthetic"}
    if not args.data:
        t_seqs, t_y, _ = make_dataset(max(10, args.per_class // 4), seed=args.seed + TEST_SEED_OFFSET)
        metrics = evaluate(res.model, t_seqs, t_y, labels, args.seq_len)
        extra["test_accuracy"] = metrics["accuracy"]
        report = Path(args.out).with_suffix(".report.md")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("# Held-out synthetic test set\n\n" + format_report(metrics) + "\n")
        print(f"held-out test accuracy {metrics['accuracy']:.3f} (report: {report})")
    path = save_checkpoint(args.out, res.model, labels, extra)
    print(f"saved checkpoint -> {path}")


def cmd_evaluate(args):
    from .train import evaluate, format_report, load_checkpoint

    model, labels, _ = load_checkpoint(args.model)
    seqs, y, _ = _load_or_synth(args, args.seed, labels)
    metrics = evaluate(model, seqs, y, labels, model.cfg.seq_len)
    print(json.dumps(metrics) if args.json else format_report(metrics))


def _bar(p: float, width: int = 30) -> str:
    return "#" * int(round(p * width)) + "." * (width - int(round(p * width)))


def cmd_predict(args):
    from .infer import Predictor

    pred = Predictor.from_checkpoint(args.model)
    if args.data:
        seqs, names = load_sequences(args.data)
        seq, truth = seqs[args.index], names[args.index]
    else:
        truth = args.gesture
        seq = generate_sequence(truth, np.random.default_rng(args.seed))
    out = pred.predict(seq)
    print(f"input: {len(seq)} frames  (ground truth: {truth})")
    for name, p in sorted(out.probs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:>8} {_bar(p)} {p:6.1%}")
    print(f"prediction: {out.label} ({out.confidence:.1%})")


def build_stream(gestures: list[str], seed: int, gap: int = 12, frames: int = 40):
    """A synthetic live stream: no-hand gaps between gestures. Returns (frames, truth)."""
    rng = np.random.default_rng(seed)
    cfg = SynthConfig(min_frames=frames, max_frames=frames)
    stream: list = []
    for g in gestures:
        stream += [None] * gap
        stream += list(generate_sequence(g, rng, cfg))
    stream += [None] * gap
    return stream, gestures


def cmd_stream_demo(args):
    from .infer import Predictor, StreamingRecognizer

    rng = np.random.default_rng(args.seed)
    gestures = [str(g) for g in rng.permutation(LABELS)]
    stream, truth = build_stream(gestures, args.seed)
    rec = StreamingRecognizer(Predictor.from_checkpoint(args.model))
    events = rec.run(stream)
    print(f"simulated stream: {len(stream)} frames @30fps = {len(stream) / 30:.1f}s")
    print(f"performed: {' -> '.join(truth)}")
    for e in events:
        print(f"  t={e.frame / 30:5.2f}s  frame {e.frame:4d}  {e.label:>8}  ({e.confidence:.0%})")
    remaining = iter(e.label for e in events)
    hits = sum(any(lbl == t for lbl in remaining) for t in truth)
    print(f"recognised {hits}/{len(truth)} gestures in order, {len(events)} events emitted")


def cmd_export(args):
    from .export import benchmark, export_all, model_card, quantize_int8
    from .train import load_checkpoint

    model, labels, _ = load_checkpoint(args.model)
    results = export_all(model, args.out_dir)
    card = model_card(model)
    card["labels"] = labels
    card["exports"] = results
    card["latency_fp32"] = benchmark(model, model.cfg.seq_len, model.cfg.input_dim, runs=args.runs)
    try:
        card["latency_int8"] = benchmark(quantize_int8(model), model.cfg.seq_len,
                                         model.cfg.input_dim, runs=args.runs)
    except Exception as exc:
        card["latency_int8"] = f"skipped: {exc}"
    Path(args.out_dir, "labels.json").write_text(json.dumps(labels))
    Path(args.out_dir, "model_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))


def cmd_capture(args):  # pragma: no cover - needs a webcam
    from . import capture
    if args.mode == "record":
        print(capture.record(args.label, args.samples, args.frames, args.out, args.camera))
        return
    from .infer import Predictor, StreamingRecognizer
    rec = StreamingRecognizer(Predictor.from_checkpoint(args.model))
    for frame in capture.frames(args.camera):
        if (e := rec.push(frame)) is not None:
            print(f"{e.label} ({e.confidence:.0%})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="signlstm", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic landmark dataset (.npz)")
    g.add_argument("--per-class", type=int, default=150)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="data/synthetic.npz")
    g.set_defaults(fn=cmd_generate)

    t = sub.add_parser("train", help="train the LSTM (synthetic data unless --data)")
    t.add_argument("--data", help=".npz from `generate` or `capture record`")
    t.add_argument("--per-class", type=int, default=150)
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seq-len", type=int, default=32)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="artifacts/model.pt")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="accuracy, F1 and confusion matrix")
    e.add_argument("model")
    e.add_argument("--data")
    e.add_argument("--per-class", type=int, default=40)
    e.add_argument("--seed", type=int, default=TEST_SEED_OFFSET + 1)
    e.add_argument("--json", action="store_true")
    e.set_defaults(fn=cmd_evaluate)

    pr = sub.add_parser("predict", help="classify one sequence")
    pr.add_argument("model")
    pr.add_argument("--data")
    pr.add_argument("--index", type=int, default=0)
    pr.add_argument("--gesture", default="hello", choices=LABELS)
    pr.add_argument("--seed", type=int, default=123)
    pr.set_defaults(fn=cmd_predict)

    s = sub.add_parser("stream-demo", help="real-time recogniser on a simulated stream")
    s.add_argument("model")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_stream_demo)

    x = sub.add_parser("export", help="TorchScript / int8 / ONNX / TFLite + CPU benchmark")
    x.add_argument("model")
    x.add_argument("--out-dir", default="artifacts")
    x.add_argument("--runs", type=int, default=200)
    x.set_defaults(fn=cmd_export)

    c = sub.add_parser("capture", help="webcam: record a dataset or run live (needs mediapipe)")
    c.add_argument("mode", choices=["record", "live"])
    c.add_argument("--label")
    c.add_argument("--samples", type=int, default=20)
    c.add_argument("--frames", type=int, default=40)
    c.add_argument("--out", default="data/captured.npz")
    c.add_argument("--model", default="artifacts/model.pt")
    c.add_argument("--camera", type=int, default=0)
    c.set_defaults(fn=cmd_capture)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.fn(args)
