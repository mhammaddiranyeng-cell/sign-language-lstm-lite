import numpy as np
import pytest

from signlstm.landmarks import hand_pose, place_in_image, rotation_matrix
from signlstm.preprocess import (FEATURE_DIM, fill_missing, missing_mask, mirror, resample,
                                 to_features)
from signlstm.synthetic import LABELS, generate_sequence


def _static_seq(n=20, wrist=(0.5, 0.7), scale=0.2):
    frame = place_in_image(hand_pose([0] * 5), wrist, scale)
    return np.repeat(frame[None], n, axis=0)


def test_hand_pose_shape_and_palm_unit():
    pts = hand_pose([0, 0, 0, 0, 0])
    assert pts.shape == (21, 3)
    assert np.allclose(pts[0], 0)
    assert np.isclose(np.linalg.norm(pts[9, :2]), 1.0)  # wrist -> middle MCP = 1 unit


def test_curling_shortens_projected_finger():
    open_tip = hand_pose([0, 0, 0, 0, 0])[8]
    fist_tip = hand_pose([0, 1, 0, 0, 0])[8]
    assert abs(fist_tip[1]) < abs(open_tip[1])
    assert fist_tip[2] > open_tip[2]


def test_hand_pose_rejects_wrong_curls():
    with pytest.raises(ValueError):
        hand_pose([0, 0, 0])


def test_features_invariant_to_position_and_scale():
    a = to_features(_static_seq(wrist=(0.3, 0.6), scale=0.15))
    b = to_features(_static_seq(wrist=(0.7, 0.8), scale=0.28))
    assert a.shape == (32, FEATURE_DIM)
    assert np.allclose(a, b, atol=1e-5)


def test_trajectory_features_capture_motion():
    seq = _static_seq(n=10)
    seq[:, :, 0] += np.linspace(0, 0.2, 10)[:, None]  # slide right by one palm size
    feats = to_features(seq, seq_len=10)
    traj_x = feats[:, -3]
    assert traj_x[0] == pytest.approx(0, abs=1e-6)
    assert traj_x[-1] == pytest.approx(1.0, rel=1e-3)
    # shape part is unchanged by pure translation
    assert np.allclose(feats[:, :-3], feats[0, :-3], atol=1e-5)


def test_rotation_changes_shape_features():
    base = _static_seq(n=4)
    rot = place_in_image(hand_pose([0] * 5), (0.5, 0.7), 0.2, rotation_matrix(roll=0.5))
    rotated = np.repeat(rot[None], 4, axis=0)
    assert not np.allclose(to_features(base, 4), to_features(rotated, 4), atol=1e-3)


def test_fill_missing_interpolates_and_handles_nan():
    seq = _static_seq(n=5)
    seq[:, :, 0] += np.arange(5)[:, None] * 0.01
    gap = seq.copy()
    gap[2] = 0.0
    gap[3] = np.nan
    assert missing_mask(gap).tolist() == [False, False, True, True, False]
    filled = fill_missing(gap)
    assert np.allclose(filled, seq, atol=1e-6)


def test_fill_missing_all_lost_returns_zeros():
    assert np.all(fill_missing(np.zeros((6, 21, 3))) == 0)


def test_resample_endpoints_and_length():
    x = np.arange(10, dtype=float)[:, None]
    r = resample(x, 4)
    assert r.shape == (4, 1)
    assert r[0, 0] == 0 and r[-1, 0] == 9
    assert resample(np.ones((1, 3)), 5).shape == (5, 3)


def test_mirror_is_involution_and_keeps_missing_frames():
    seq = generate_sequence("hello", np.random.default_rng(0))
    seq[3] = 0
    m = mirror(seq)
    assert np.all(m[3] == 0)
    assert np.allclose(mirror(m)[~missing_mask(seq)], seq[~missing_mask(seq)], atol=1e-6)


def test_to_features_validates_shape():
    with pytest.raises(ValueError):
        to_features(np.zeros((10, 20, 3)))
    with pytest.raises(ValueError):
        to_features(np.zeros((0, 21, 3)))


@pytest.mark.parametrize("label", LABELS)
def test_every_gesture_produces_finite_features(label):
    seq = generate_sequence(label, np.random.default_rng(1))
    assert seq.ndim == 3 and seq.shape[1:] == (21, 3)
    assert np.isfinite(to_features(seq)).all()
