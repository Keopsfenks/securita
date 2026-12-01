"""Synthetic pose builders for tests.

``make_pose`` returns a plausible standing person in image pixel coordinates
(y grows downward), centered at x=640, with every keypoint scored 0.9.

Overrides (all optional, applied in this order):
- ``keypoints``: full (17, 2) array replacing the default skeleton.
- ``scores``: full (17,) array replacing the default 0.9 scores.
- ``bbox``: (4,) xyxy array replacing the default box.
- ``kp``: ``{index: (x, y)}`` moves individual keypoints (COCO-17 indices).
- ``score``: ``{index: value}`` sets individual keypoint scores.
- ``offset``: ``(dx, dy)`` shifts every keypoint and the bbox last.

Example: ``make_pose(kp={9: (700, 300)}, score={5: 0.1}, offset=(20, 0))``.
"""

import numpy as np

from securita.types import PersonPose

_DEFAULT_KEYPOINTS = np.array(
    [
        (640, 200),  # 0 nose
        (632, 192),  # 1 l_eye
        (648, 192),  # 2 r_eye
        (624, 200),  # 3 l_ear
        (656, 200),  # 4 r_ear
        (600, 280),  # 5 l_shoulder
        (680, 280),  # 6 r_shoulder
        (585, 380),  # 7 l_elbow
        (695, 380),  # 8 r_elbow
        (580, 470),  # 9 l_wrist
        (700, 470),  # 10 r_wrist
        (615, 420),  # 11 l_hip
        (665, 420),  # 12 r_hip
        (620, 510),  # 13 l_knee
        (660, 510),  # 14 r_knee
        (622, 600),  # 15 l_ankle
        (658, 600),  # 16 r_ankle
    ],
    dtype=np.float64,
)
_DEFAULT_BBOX = (580.0, 180.0, 700.0, 610.0)


def make_pose(
    *,
    keypoints: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    bbox: np.ndarray | None = None,
    kp: dict[int, tuple[float, float]] | None = None,
    score: dict[int, float] | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
) -> PersonPose:
    """Build a synthetic standing ``PersonPose``. See module docstring for overrides."""
    kps = (_DEFAULT_KEYPOINTS if keypoints is None else np.asarray(keypoints, float)).copy()
    sc = np.full(17, 0.9) if scores is None else np.asarray(scores, float).copy()
    box = np.array(_DEFAULT_BBOX if bbox is None else bbox, dtype=np.float64)
    for idx, (x, y) in (kp or {}).items():
        kps[idx] = (x, y)
    for idx, value in (score or {}).items():
        sc[idx] = value
    dx, dy = offset
    kps += np.array([dx, dy])
    box += np.array([dx, dy, dx, dy])
    return PersonPose(bbox=box, keypoints=kps, scores=sc)
