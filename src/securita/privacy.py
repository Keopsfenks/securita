"""Privacy helpers: blur faces located from COCO-17 facial keypoints."""

from collections.abc import Sequence

import cv2
import numpy as np

from securita.types import PersonPose

FACE_KPS = range(5)  # nose, l_eye, r_eye, l_ear, r_ear
L_SHOULDER, R_SHOULDER = 5, 6
SHOULDER_FACE_SCALE = 1.2
BBOX_FACE_FRACTION = 0.25
MIN_KERNEL = 31


def _face_box(pose: PersonPose, min_score: float) -> tuple[int, int, int, int] | None:
    """Unclipped face box (x0, y0, x1, y1) from visible facial keypoints, or None."""
    visible = [i for i in FACE_KPS if pose.scores[i] >= min_score]
    if not visible:
        return None
    cx, cy = pose.keypoints[visible].mean(axis=0)
    if pose.scores[L_SHOULDER] >= min_score and pose.scores[R_SHOULDER] >= min_score:
        shoulder_width = float(
            np.linalg.norm(pose.keypoints[L_SHOULDER] - pose.keypoints[R_SHOULDER])
        )
        side = SHOULDER_FACE_SCALE * shoulder_width
    else:
        side = BBOX_FACE_FRACTION * float(pose.bbox[3] - pose.bbox[1])
    half = side / 2
    return (
        int(round(cx - half)),
        int(round(cy - half)),
        int(round(cx + half)),
        int(round(cy + half)),
    )


def blur_faces(
    image: np.ndarray, poses: Sequence[PersonPose], min_score: float = 0.3
) -> np.ndarray:
    """Return a copy of ``image`` with each detected face box Gaussian-blurred.

    The face box is centred on the mean of visible facial keypoints (0-4). Its side is
    1.2x the shoulder width when both shoulders are visible, else 0.25x the bbox height.
    Pixels outside the (image-clipped) boxes are unchanged; the input is not mutated.
    """
    out = image.copy()
    h, w = image.shape[:2]
    for pose in poses:
        box = _face_box(pose, min_score)
        if box is None:
            continue
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(w, box[2]), min(h, box[3])
        if x1 <= x0 or y1 <= y0:
            continue
        side = box[2] - box[0]
        kernel = max(MIN_KERNEL, side // 2 * 2 + 1)
        # Blur a padded ROI taken from the original image so the box edges blend
        # with their true surroundings, then copy back only the box itself.
        pad = kernel // 2
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
        roi = cv2.GaussianBlur(image[ry0:ry1, rx0:rx1], (kernel, kernel), 0)
        out[y0:y1, x0:x1] = roi[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
    return out
