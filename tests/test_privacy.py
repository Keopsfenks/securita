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


def test_no_face_keypoints_blurs_top_quarter_of_bbox() -> None:
    # bbox (580,180)-(700,610): top 25% is y in [180, 288), full width x in [580, 700).
    pose = make_pose(score={0: 0.0, 1: 0.05, 2: 0.0, 3: 0.09, 4: 0.0})
    image = _noise()
    out = blur_faces(image, [pose])
    diff = np.any(out != image, axis=2)
    ys, xs = np.nonzero(diff)
    assert len(xs) > 0
    assert xs.min() >= 580 and xs.max() < 700
    assert ys.min() >= 180 and ys.max() < 288
    assert diff[185:280, 590:690].mean() > 0.9  # the region is really blurred


def test_face_keypoints_just_under_point_three_still_used() -> None:
    pose = make_pose(score={0: 0.15, 1: 0.2, 2: 0.25, 3: 0.12, 4: 0.29})
    image = _noise()
    diff = np.any(blur_faces(image, [pose]) != image, axis=2)
    ys, xs = np.nonzero(diff)
    assert xs.min() >= 584 and xs.max() <= 696  # the face box, not the bbox fallback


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


def test_min_score_above_all_face_keypoints_uses_bbox_fallback() -> None:
    pose = make_pose()
    image = _noise()
    out = blur_faces(image, [pose], min_score=1.0)
    diff = np.any(out != image, axis=2)
    ys, _ = np.nonzero(diff)
    assert len(ys) > 0 and ys.max() < 288


def test_empty_pose_list_leaves_image_unchanged() -> None:
    image = _noise()
    assert np.array_equal(blur_faces(image, []), image)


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


def test_partial_face_ears_only_or_eyes_only_blurs_face_region() -> None:
    image = _noise()
    for pose in (
        make_pose(score={0: 0.0, 1: 0.0, 2: 0.0}),  # ears only
        make_pose(score={0: 0.0, 3: 0.0, 4: 0.0}),  # eyes only
    ):
        diff = _changed(blur_faces(image, [pose]), image)
        assert diff[185:205, 625:655].all()  # around the eyes/nose


def test_head_only_pose_is_blurred() -> None:
    # Only nose and eyes visible (3 face keypoints); bbox from those points.
    scores = np.zeros(17)
    scores[:3] = 0.8
    pose = make_pose(scores=scores, bbox=np.array([630.0, 190.0, 650.0, 202.0]))
    image = _noise()
    diff = _changed(blur_faces(image, [pose]), image)
    assert diff[192:200, 632:648].all()


def test_face_box_partly_off_image_blurs_visible_part() -> None:
    # Face centred near the left edge at x ~0.
    pose = make_pose(offset=(-640, 0))
    image = _noise()
    diff = _changed(blur_faces(image, [pose]), image)
    assert diff[185:210, 0:30].all()
    assert not diff[:, 200:].any()


def test_face_fully_off_image_leaves_image_unchanged() -> None:
    image = _noise()
    pose = make_pose(offset=(-2000, -2000))
    assert np.array_equal(blur_faces(image, [pose]), image)
