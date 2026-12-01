import numpy as np

from securita.privacy import blur_faces
from tests.synthetic import make_pose

MIN_SCORE = 0.3


def _noise(h: int = 720, w: int = 1280, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_blur_changes_pixels_inside_face_box_only() -> None:
    # Default pose: side = max(1.2*80=96, 0.25*430=107.5, 1.5*32=48) = 107.5.
    # Mean of kp 0-4 = (640, 196.8) -> box x [586,694], y [143,251].
    pose = make_pose()
    image = _noise()
    out = blur_faces(image, [pose])

    assert out.shape == image.shape
    diff = np.any(out != image, axis=2)
    ys, xs = np.nonzero(diff)
    assert len(xs) > 0
    # Everything that changed lies inside the expected face box.
    assert xs.min() >= 584 and xs.max() <= 696
    assert ys.min() >= 141 and ys.max() <= 253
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


def _changed(out: np.ndarray, image: np.ndarray) -> np.ndarray:
    return np.any(out != image, axis=2)


def test_side_on_pose_blur_covers_both_ears() -> None:
    # Shoulders only 10 px apart and a tiny bbox: the keypoint span must set the box size.
    pose = make_pose(
        kp={3: (600, 200), 4: (680, 200), 5: (635, 280), 6: (645, 280)},
        bbox=np.array([580.0, 180.0, 700.0, 300.0]),
    )
    image = _noise()
    out = blur_faces(image, [pose])
    diff = _changed(out, image)
    # Both ears (x=600 and x=680, y=200) lie in the blurred region.
    assert diff[190:210, 596:604].any()
    assert diff[190:210, 676:684].any()


def test_ears_only_and_eyes_only_still_blurred() -> None:
    image = _noise()
    ears = make_pose(score={0: 0.0, 1: 0.0, 2: 0.0})
    eyes = make_pose(score={0: 0.0, 3: 0.0, 4: 0.0})
    assert _changed(blur_faces(image, [ears]), image).any()
    assert _changed(blur_faces(image, [eyes]), image).any()
