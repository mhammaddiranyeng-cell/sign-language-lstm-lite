import numpy as np
import pytest

from signlstm.dataio import encode_labels, load_sequences, save_sequences
from signlstm.synthetic import LABELS, SynthConfig, generate_sequence, make_dataset


def test_dataset_is_balanced_shuffled_and_deterministic():
    seqs, y, labels = make_dataset(per_class=5, seed=3)
    assert labels == LABELS
    assert len(seqs) == 5 * len(LABELS)
    assert np.bincount(y).tolist() == [5] * len(LABELS)
    assert y.tolist() != sorted(y.tolist())  # shuffled
    seqs2, y2, _ = make_dataset(per_class=5, seed=3)
    assert np.array_equal(y, y2) and all(np.array_equal(a, b) for a, b in zip(seqs, seqs2))


def test_sequence_lengths_respect_config_and_drop_frames():
    cfg = SynthConfig(min_frames=30, max_frames=30, drop_prob=1.0)
    seq = generate_sequence("please", np.random.default_rng(0), cfg)
    assert seq.shape == (30, 21, 3) and seq.dtype == np.float32
    # every interior frame dropped, endpoints kept as interpolation anchors
    assert np.all(seq[1:-1] == 0) and np.any(seq[0] != 0) and np.any(seq[-1] != 0)


def test_unknown_gesture_raises():
    with pytest.raises(KeyError):
        generate_sequence("dance", np.random.default_rng(0))


def test_npz_roundtrip_variable_lengths(tmp_path):
    rng = np.random.default_rng(0)
    seqs = [generate_sequence(g, rng) for g in ("hello", "stop", "yes")]
    path = save_sequences(tmp_path / "d.npz", seqs, ["hello", "stop", "yes"])
    loaded, names = load_sequences(path)
    assert names == ["hello", "stop", "yes"]
    assert [len(s) for s in loaded] == [len(s) for s in seqs]
    assert all(np.array_equal(a, b) for a, b in zip(seqs, loaded))


def test_save_rejects_mismatched_labels(tmp_path):
    with pytest.raises(ValueError):
        save_sequences(tmp_path / "x.npz", [np.zeros((3, 21, 3))], [])


def test_encode_labels():
    y, classes = encode_labels(["b", "a", "b"])
    assert classes == ["a", "b"] and y.tolist() == [1, 0, 1]
    y, _ = encode_labels(["stop"], classes=LABELS)
    assert y.tolist() == [LABELS.index("stop")]
    with pytest.raises(ValueError):
        encode_labels(["zzz"], classes=LABELS)
