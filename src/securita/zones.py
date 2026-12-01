"""Zone lookup and body-geometry helpers built on COCO-17 keypoints."""

from collections.abc import Sequence

import cv2
import numpy as np

from securita.config import ZoneConfig, ZoneKind
from securita.types import PersonPose

L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16
TORSO_EXPANSION = 1.15

Point = tuple[float, float]


class Zone:
    def __init__(self, config: ZoneConfig) -> None:
        self.name = config.name
        self.kind: ZoneKind = config.kind
        self.polygon = np.asarray(config.polygon, dtype=np.float32)

    def contains(self, pt: Point) -> bool:
        """True if ``pt`` lies inside or on the boundary of the polygon."""
        return cv2.pointPolygonTest(self.polygon, (float(pt[0]), float(pt[1])), False) >= 0


class ZoneMap:
    def __init__(self, zones: Sequence[ZoneConfig]) -> None:
        self._zones = [Zone(z) for z in zones]

    @property
    def zones(self) -> list[Zone]:
        """All zones in configuration order (a copy; mutating it does not affect the map)."""
        return list(self._zones)

    def zones_at(self, pt: Point) -> list[Zone]:
        return [z for z in self._zones if z.contains(pt)]

    def kinds_at(self, pt: Point) -> set[ZoneKind]:
        return {z.kind for z in self.zones_at(pt)}

    def has_kind(self, kind: ZoneKind) -> bool:
        return any(z.kind == kind for z in self._zones)


def _visible(pose: PersonPose, idx: int, min_score: float) -> Point | None:
    if pose.scores[idx] < min_score:
        return None
    x, y = pose.keypoints[idx]
    return (float(x), float(y))


def torso_region(pose: PersonPose, min_score: float) -> np.ndarray | None:
    """Torso quad (l_shoulder, r_shoulder, r_hip, l_hip) scaled 1.15x about its centroid.

    Returns None unless both shoulders and at least one hip are visible. A single
    visible hip is mirrored across the vertical line through the shoulder midpoint.
    """
    l_sh = _visible(pose, L_SHOULDER, min_score)
    r_sh = _visible(pose, R_SHOULDER, min_score)
    if l_sh is None or r_sh is None:
        return None
    l_hip = _visible(pose, L_HIP, min_score)
    r_hip = _visible(pose, R_HIP, min_score)
    if l_hip is None and r_hip is None:
        return None
    mid_x = (l_sh[0] + r_sh[0]) / 2
    if l_hip is None:
        assert r_hip is not None
        l_hip = (2 * mid_x - r_hip[0], r_hip[1])
    if r_hip is None:
        r_hip = (2 * mid_x - l_hip[0], l_hip[1])
    quad = np.array([l_sh, r_sh, r_hip, l_hip], dtype=np.float64)
    centroid = quad.mean(axis=0)
    return centroid + TORSO_EXPANSION * (quad - centroid)


def wrist_points(pose: PersonPose, min_score: float) -> list[tuple[int, Point | None]]:
    """Visible wrist positions as ``(keypoint_index, point_or_None)`` for kp 9 and 10."""
    return [(i, _visible(pose, i, min_score)) for i in (L_WRIST, R_WRIST)]


def feet_point(pose: PersonPose, min_score: float) -> Point | None:
    """Midpoint of the visible ankles, falling back to the visible hips' midpoint."""
    ankles = [
        p for p in (_visible(pose, L_ANKLE, min_score), _visible(pose, R_ANKLE, min_score)) if p
    ]
    hips = [p for p in (_visible(pose, L_HIP, min_score), _visible(pose, R_HIP, min_score)) if p]
    for pts in (ankles, hips):
        if pts:
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    return None
