"""Pose estimation behind a small interface (rtmlib RTMPose via ONNX Runtime)."""

from typing import Any, Protocol

import numpy as np

from securita.types import PersonPose

KP_MIN_SCORE = 0.3
MIN_VISIBLE = 5
BBOX_PAD = 0.10


class PoseEstimator(Protocol):
    def estimate(self, image: np.ndarray) -> list[PersonPose]: ...


class RtmlibPoseEstimator:
    """RTMPose estimator. The model is built lazily on first ``estimate`` (may download weights)."""

    def __init__(self, mode: str = "balanced", device: str = "cpu") -> None:
        self.mode = mode
        self.device = device
        self._body: Any = None

    def _load(self) -> Any:
        if self._body is None:
            from rtmlib import Body

            self._body = Body(mode=self.mode, backend="onnxruntime", device=self.device)
        return self._body

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        keypoints, scores = self._load()(image)
        return poses_from_arrays(np.asarray(keypoints), np.asarray(scores))


def poses_from_arrays(keypoints: np.ndarray, scores: np.ndarray) -> list[PersonPose]:
    """Convert (N,17,2) keypoints and (N,17) scores to poses with padded visible-keypoint bboxes."""
    poses: list[PersonPose] = []
    for kps, sc in zip(keypoints.reshape(-1, 17, 2), scores.reshape(-1, 17), strict=True):
        visible = sc >= KP_MIN_SCORE
        if int(visible.sum()) < MIN_VISIBLE:
            continue
        pts = kps[visible]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = (hi - lo) * BBOX_PAD
        bbox = np.concatenate([lo - pad, hi + pad]).astype(np.float64)
        poses.append(
            PersonPose(bbox=bbox, keypoints=kps.astype(np.float64), scores=sc.astype(np.float64))
        )
    return poses
