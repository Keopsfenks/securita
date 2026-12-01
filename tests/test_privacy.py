import numpy as np

from securita.privacy import blur_faces
from tests.synthetic import make_pose

MIN_SCORE = 0.3


def _noise(h: int = 720, w: int = 1280, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_blur_changes_pixels_inside_face_box_only() -> None:
    # Default pose: shoulders (600,280)-(680,280) -> width 80 -> side 96.
    # Mean of kp 0-4 = (640, 196.8) -> box x [592,688], y [148.8,244.8] -> int bounds.
    pose = make_pose()
    image = _noise()
    out = blur_faces(image, [pose])

    assert out.shape == image.shape
    diff = np.any(out != image, axis=2)
    ys, xs = np.nonzero(diff)
    assert len(xs) > 0
    # Everything that changed lies inside the expected face box.
    assert xs.min() >= 590 and xs.max() <= 690
    assert ys.min() >= 146 and ys.max() <= 247
    # Pixels well outside the box are untouched.
    assert np.array_equal(out[:100, :], image[:100, :])
    assert np.array_equal(out[400:, :], image[400:, :])
    assert np.array_equal(out[:, :500], image[:, :500])


def test_no_visible_face_keypoints_leaves_image_unchanged() -> None:
    pose = make_pose(score={0: 0.0, 1: 0.1, 2: 0.0, 3: 0.2, 4: 0.1})
    image = _noise()
    out = blur_faces(image, [pose])
    assert np.array_equal(out, image)


def test_fallback_side_uses_bbox_height_when_shoulders_hidden() -> None:
    # Shoulders hidden -> side = 0.25 * bbox height (430) = 107.5.
    pose = make_pose(score={5: 0.0, 6: 0.0})
    image = _noise()
    out = blur_faces(image, [pose])
    diff = np.any(out != image, axis=2)
    ys, xs = np.nonzero(diff)
    assert len(xs) > 0
    # Half side ~54 around center x=640: box roughly x in [586, 694].
    assert xs.min() >= 584 and xs.max() <= 696


def test_face_box_is_clipped_to_image() -> None:
    pose = make_pose(offset=(-600, -180))  # face near top-left corner, partly off-image
    image = _noise()
    out = blur_faces(image, [pose])
    assert out.shape == image.shape
    assert np.any(out != image)


def test_input_is_not_mutated() -> None:
    image = _noise()
    original = image.copy()
    blur_faces(image, [make_pose()])
    assert np.array_equal(image, original)


def test_low_score_pose_is_ignored_with_min_score() -> None:
    pose = make_pose()
    image = _noise()
    out = blur_faces(image, [pose], min_score=1.0)
    assert np.array_equal(out, image)
