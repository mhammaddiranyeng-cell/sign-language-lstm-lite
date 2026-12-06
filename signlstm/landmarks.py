"""MediaPipe Hands landmark layout and a parametric hand-pose model.

MediaPipe Hands returns 21 landmarks per hand, each ``(x, y, z)`` where x/y are
normalised image coordinates (0..1, y grows downwards) and z is relative depth.
This module mirrors that layout so synthetic data and real captures share the
exact same tensor shape: ``(frames, 21, 3)``.
"""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
COORDS = 3

WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (THUMB, INDEX, MIDDLE, RING, PINKY)
MIDDLE_MCP = MIDDLE[0]

LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

# Hand-local geometry (unit = wrist -> middle MCP distance). y is "up" = negative
# image y, so a raised hand has fingers at negative y like in a webcam frame.
_BASE = {  # finger: (base x offset, base y offset, splay angle rad, segment lengths)
    0: (-0.35, -0.25, -0.9, (0.35, 0.33, 0.28, 0.25)),   # thumb
    1: (-0.22, -0.95, -0.12, (0.0, 0.45, 0.27, 0.22)),   # index
    2: (0.00, -1.00, 0.00, (0.0, 0.50, 0.30, 0.24)),     # middle
    3: (0.20, -0.93, 0.12, (0.0, 0.46, 0.28, 0.22)),     # ring
    4: (0.38, -0.80, 0.25, (0.0, 0.36, 0.22, 0.19)),     # pinky
}


def hand_pose(curls: "np.ndarray | list[float]") -> np.ndarray:
    """Return a canonical (21, 3) hand in hand-local units.

    ``curls`` holds 5 values in [0, 1] (thumb..pinky): 0 = straight finger,
    1 = fully curled into the palm. Curling bends each joint towards +z (into
    the palm) so the projected y extent shrinks, as it does on camera.
    """
    curls = np.clip(np.asarray(curls, dtype=np.float64), 0.0, 1.0)
    if curls.shape != (5,):
        raise ValueError("curls must contain 5 values (thumb..pinky)")
    pts = np.zeros((NUM_LANDMARKS, COORDS))
    for f, idx in enumerate(FINGERS):
        bx, by, splay, segs = _BASE[f]
        # the thumb CMC sits close to the wrist; other fingers start at the MCP row
        pos = np.array([bx * 0.55, by * 0.4, 0.0]) if f == 0 else np.array([bx, by, 0.0])
        pts[idx[0]] = pos
        joints, seg_lens = idx[1:], segs[1:]
        # direction in the x/y plane given by splay, pointing "up" (-y)
        heading = np.array([np.sin(splay), -np.cos(splay), 0.0])
        bend_per_joint = curls[f] * (np.pi / 2.4)
        pitch = 0.0
        for j, length in zip(joints, seg_lens):
            pitch += bend_per_joint
            # rotate heading towards +z by the accumulated pitch
            d = heading * np.cos(pitch) + np.array([0.0, 0.0, 1.0]) * np.sin(pitch)
            if f == 0:  # thumb folds across the palm instead of into it
                d = heading * np.cos(pitch) + np.array([0.6, 0.0, 0.8]) * np.sin(pitch)
            pos = pos + d * length
            pts[j] = pos
    return pts


def rotation_matrix(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """Rotation about z (roll, in-image), x (pitch) and y (yaw)."""
    cz, sz = np.cos(roll), np.sin(roll)
    cx, sx = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return rz @ rx @ ry


def place_in_image(local: np.ndarray, wrist_xy: tuple[float, float], scale: float,
                   rot: np.ndarray | None = None) -> np.ndarray:
    """Map hand-local points into MediaPipe-style normalised image coordinates."""
    pts = local if rot is None else local @ rot.T
    out = pts * scale
    out[:, 0] += wrist_xy[0]
    out[:, 1] += wrist_xy[1]
    return out
