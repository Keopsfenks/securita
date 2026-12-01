"""Privacy helpers: blur faces located from COCO-17 facial keypoints."""

from collections.abc import Sequence

import cv2
import numpy as np

from securita.types import PersonPose

FACE_KPS = range(5)  # nose, l_eye, r_eye, l_ear, r_ear
L_SHOULDER, R_SHOULDER = 5, 6
SHOULDER_FACE_SCALE = 1.2
BBOX_FACE_FRACTION = 0.25
SPAN_FACE_SCALE = 1.5
MIN_KERNEL = 31
MIN_FACE_SIDE = 24  # px; a single facial keypoint still gets a box
FACE_MIN_SCORE = 0.1  # low on purpose: a missed face is worse than an extra blur


def _face_box(pose: PersonPose, min_score: float) -> tuple[int, int, int, int] | None:
    """Unclipped face box (x0, y0, x1, y1) from visible facial keypoints, or None."""
    visible = [i for i in FACE_KPS if pose.scores[i] >= min_score]
    if not visible:
        return None
    cx, cy = pose.keypoints[visible].mean(axis=0)
    pts = pose.keypoints[visible]
    span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    side = max(
        BBOX_FACE_FRACTION * float(pose.bbox[3] - pose.bbox[1]),
        SPAN_FACE_SCALE * span,
        MIN_FACE_SIDE,
    )
    if pose.scores[L_SHOULDER] >= min_score and pose.scores[R_SHOULDER] >= min_score:
        shoulder_width = float(
            np.linalg.norm(pose.keypoints[L_SHOULDER] - pose.keypoints[R_SHOULDER])
        )
        side = max(side, SHOULDER_FACE_SCALE * shoulder_width)
    half = side / 2
    return (
        int(round(cx - half)),
        int(round(cy - half)),
        int(round(cx + half)),
        int(round(cy + half)),
    )


def _head_box(pose: PersonPose) -> tuple[int, int, int, int]:
    """Fallback when no facial keypoint is found: the top quarter of the bbox, full width."""
    x0, y0, x1, y1 = (float(v) for v in pose.bbox)
    return (
        int(np.floor(x0)),
        int(np.floor(y0)),
        int(np.ceil(x1)),
        int(np.ceil(y0 + BBOX_FACE_FRACTION * (y1 - y0))),
    )


def blur_faces(
    image: np.ndarray, poses: Sequence[PersonPose], min_score: float = FACE_MIN_SCORE
) -> np.ndarray:
    """Return a copy of ``image`` with each person's face box Gaussian-blurred.

    The face box is centred on the mean of the facial keypoints (0-4) scored >=
    ``min_score``. Its side is the largest of 1.2x shoulder width (when visible), 0.25x
    bbox height, 1.5x the span of those face keypoints and ``MIN_FACE_SIDE``. A pose with
    no such face keypoint gets the top 25% of its bbox (full width) blurred instead.
    Pixels outside the (image-clipped) boxes are unchanged; the input is not mutated.
    """
    out = image.copy()
    h, w = image.shape[:2]
    for pose in poses:
        box = _face_box(pose, min_score)
        if box is None:
            box = _head_box(pose)
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(w, box[2]), min(h, box[3])
        if x1 <= x0 or y1 <= y0:
            continue
        side = max(box[2] - box[0], box[3] - box[1])
        kernel = max(MIN_KERNEL, side // 2 * 2 + 1)
        # Blur a padded ROI taken from the original image so the box edges blend
        # with their true surroundings, then copy back only the box itself.
        pad = kernel // 2
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
        roi = cv2.GaussianBlur(image[ry0:ry1, rx0:rx1], (kernel, kernel), 0)
        out[y0:y1, x0:x1] = roi[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
    return out
