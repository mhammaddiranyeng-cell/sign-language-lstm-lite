import json

import numpy as np
import pytest
import torch

from signlstm.cli import build_stream, main
from signlstm.export import benchmark, export_all, model_card
from signlstm.infer import Predictor, StreamingRecognizer
from signlstm.model import ModelConfig, SignLSTM, count_parameters
from signlstm.preprocess import FEATURE_DIM
from signlstm.synthetic import LABELS, SynthConfig, generate_sequence, make_dataset
from signlstm.train import (TrainConfig, confusion_matrix, evaluate, format_report,
                            load_checkpoint, save_checkpoint, train_model)


@pytest.fixture(scope="module")
def trained():
    """Train once on a small synthetic set; shared by the tests below."""
    seqs, y, labels = make_dataset(per_class=100, seed=0)
    res = train_model(seqs, y, labels, tcfg=TrainConfig(epochs=25, seed=0), verbose=False)
    return res


def test_forward_shape_and_size():
    model = SignLSTM(ModelConfig(num_classes=6))
    out = model(torch.zeros(3, 32, FEATURE_DIM))
    assert out.shape == (3, 6)
    assert count_parameters(model) < 60_000  # stays edge-sized


def test_confusion_matrix():
    cm = confusion_matrix(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]


def test_training_learns_synthetic_gestures(trained):
    assert trained.best_val_acc >= 0.9
    test_seqs, test_y, labels = make_dataset(per_class=15, seed=999)
    metrics = evaluate(trained.model, test_seqs, test_y, labels)
    assert metrics["accuracy"] >= 0.9, format_report(metrics)
    assert set(metrics["per_class"]) == set(LABELS)
    assert "Confusion matrix" in format_report(metrics)


def test_checkpoint_roundtrip_gives_identical_outputs(trained, tmp_path):
    path = save_checkpoint(tmp_path / "m.pt", trained.model, trained.labels, {"note": "x"})
    model, labels, extra = load_checkpoint(path)
    x = torch.randn(2, 32, FEATURE_DIM)
    assert labels == trained.labels and extra == {"note": "x"}
    assert torch.allclose(model(x), trained.model.eval()(x), atol=1e-6)


def test_left_and_right_hands_recognised_equally(trained):
    accs = {}
    for name, prob in (("right", 0.0), ("left", 1.0)):
        seqs, y, labels = make_dataset(per_class=10, seed=77, cfg=SynthConfig(mirror_prob=prob))
        accs[name] = evaluate(trained.model, seqs, y, labels)["accuracy"]
    assert accs["left"] >= 0.85 and accs["right"] >= 0.85, accs


def test_predictor_probabilities(trained):
    pred = Predictor(trained.model, trained.labels)
    out = pred.predict(generate_sequence("yes", np.random.default_rng(3)))
    assert out.label == max(out.probs, key=out.probs.get)
    assert out.confidence == pytest.approx(out.probs[out.label])
    assert abs(sum(out.probs.values()) - 1) < 1e-5


def test_streaming_recognizer_emits_gestures_in_order(trained):
    pred = Predictor(trained.model, trained.labels)
    order = ["hello", "please", "yes", "thanks"]
    stream, truth = build_stream(order, seed=5)
    events = StreamingRecognizer(pred).run(stream)
    labels = [e.label for e in events]
    # every performed gesture is detected, in order
    it = iter(labels)
    assert all(any(lbl == g for lbl in it) for g in truth), labels
    assert len(events) <= len(truth) + 1  # at most one spurious event


def test_streaming_ignores_no_hand(trained):
    rec = StreamingRecognizer(Predictor(trained.model, trained.labels))
    assert rec.run([None] * 120) == []


def test_export_and_benchmark(trained, tmp_path):
    results = export_all(trained.model, tmp_path)
    ts = torch.jit.load(results["torchscript"])
    x = torch.randn(1, 32, FEATURE_DIM)
    assert torch.allclose(ts(x), trained.model(x), atol=1e-5)
    for fmt in ("onnx", "tflite", "torchscript_int8"):
        assert fmt in results  # exported or skipped with a reason, never crashes
    card = model_card(trained.model)
    assert card["input_shape"] == [1, 32, FEATURE_DIM] and card["fp32_kb"] < 250
    bench = benchmark(trained.model, 32, FEATURE_DIM, runs=10, warmup=2)
    assert bench["mean_ms"] > 0 and bench["windows_per_s"] > 0


def test_cli_end_to_end(tmp_path, capsys):
    data = tmp_path / "d.npz"
    model = tmp_path / "m.pt"
    main(["generate", "--per-class", "8", "--out", str(data)])
    main(["train", "--data", str(data), "--epochs", "2", "--out", str(model)])
    main(["evaluate", str(model), "--data", str(data), "--json"])
    metrics = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert 0 <= metrics["accuracy"] <= 1
    main(["predict", str(model), "--gesture", "stop"])
    assert "prediction:" in capsys.readouterr().out
    main(["stream-demo", str(model)])
    assert "recognised" in capsys.readouterr().out


def test_temporal_crops_are_contiguous_slices():
    from signlstm.train import temporal_crops

    seq = np.arange(40 * 63, dtype=np.float32).reshape(40, 21, 3)
    crops, ys = temporal_crops([seq], np.array([4]), np.random.default_rng(0), copies=5)
    assert ys.tolist() == [4] * 5
    for c in crops:
        assert 20 <= len(c) <= 36
        start = int(c[0, 0, 0] // 63)
        assert np.array_equal(c, seq[start:start + len(c)])


def test_same_sign_repeated_after_a_gap_is_emitted_twice(trained):
    stream, _ = build_stream(["hello", "hello"], seed=11)
    labels = [e.label for e in StreamingRecognizer(Predictor(trained.model, trained.labels)).run(stream)]
    assert labels.count("hello") == 2, labels
