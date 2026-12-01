import cv2
import numpy as np

from securita.config import ZoneConfig
from securita.zones import ZoneMap, feet_point, torso_region, wrist_points
from tests.synthetic import make_pose

MIN_SCORE = 0.3


def _square(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _inside(poly: np.ndarray, pt: tuple[float, float]) -> bool:
    return cv2.pointPolygonTest(poly.astype(np.float32), pt, False) >= 0


def test_point_inside_shelf() -> None:
    zmap = ZoneMap([ZoneConfig(name="s1", kind="shelf", polygon=_square(0, 0, 100, 100))])
    assert zmap.kinds_at((50, 50)) == {"shelf"}
    assert zmap.has_kind("shelf")
    assert not zmap.has_kind("exit")


def test_point_outside_all_zones_returns_empty() -> None:
    zmap = ZoneMap([ZoneConfig(name="s1", kind="shelf", polygon=_square(0, 0, 100, 100))])
    assert zmap.zones_at((500, 500)) == []
    assert zmap.kinds_at((500, 500)) == set()


def test_point_in_overlapping_zones_returns_both() -> None:
    zmap = ZoneMap(
        [
            ZoneConfig(name="s1", kind="shelf", polygon=_square(0, 0, 100, 100)),
            ZoneConfig(name="c1", kind="checkout", polygon=_square(50, 50, 150, 150)),
        ]
    )
    assert zmap.kinds_at((75, 75)) == {"shelf", "checkout"}
    assert {z.name for z in zmap.zones_at((75, 75))} == {"s1", "c1"}
    assert zmap.kinds_at((25, 25)) == {"shelf"}


def test_zone_boundary_counts_as_inside() -> None:
    zmap = ZoneMap([ZoneConfig(name="e1", kind="exit", polygon=_square(0, 0, 100, 100))])
    assert zmap.kinds_at((100, 50)) == {"exit"}


def test_torso_region_contains_hip_midpoint() -> None:
    pose = make_pose()
    region = torso_region(pose, MIN_SCORE)
    assert region is not None
    assert region.shape == (4, 2)
    hip_mid = (pose.keypoints[11] + pose.keypoints[12]) / 2
    assert _inside(region, (float(hip_mid[0]), float(hip_mid[1])))


def test_torso_region_is_expanded_15_percent() -> None:
    pose = make_pose()
    region = torso_region(pose, MIN_SCORE)
    assert region is not None
    corners = np.stack(
        [pose.keypoints[5], pose.keypoints[6], pose.keypoints[12], pose.keypoints[11]]
    )
    centroid = corners.mean(axis=0)
    expected = centroid + 1.15 * (corners - centroid)
    assert np.allclose(region, expected)


def test_torso_region_none_when_shoulder_missing() -> None:
    pose = make_pose(score={5: 0.1})
    assert torso_region(pose, MIN_SCORE) is None


def test_torso_region_none_when_both_hips_missing() -> None:
    pose = make_pose(score={11: 0.1, 12: 0.1})
    assert torso_region(pose, MIN_SCORE) is None


def test_torso_region_mirrors_single_visible_hip() -> None:
    pose = make_pose(score={11: 0.1})
    region = torso_region(pose, MIN_SCORE)
    assert region is not None
    mx = (pose.keypoints[5][0] + pose.keypoints[6][0]) / 2
    mirrored = np.array([2 * mx - pose.keypoints[12][0], pose.keypoints[12][1]])
    # The mirrored hip is the quad's fourth corner before the 1.15x scale.
    corners = np.stack([pose.keypoints[5], pose.keypoints[6], pose.keypoints[12], mirrored])
    centroid = corners.mean(axis=0)
    expected = centroid + 1.15 * (corners - centroid)
    assert np.allclose(region[0], expected[0])
    assert np.allclose(region[1], expected[1])
    assert np.allclose(region[2], expected[2])
    assert np.allclose(region[3], expected[3])


def test_wrist_points_none_when_not_visible() -> None:
    pose = make_pose(score={10: 0.1})
    points = wrist_points(pose, MIN_SCORE)
    assert [idx for idx, _ in points] == [9, 10]
    assert points[0][1] == (float(pose.keypoints[9][0]), float(pose.keypoints[9][1]))
    assert points[1][1] is None


def test_feet_point_is_ankle_midpoint() -> None:
    pose = make_pose()
    point = feet_point(pose, MIN_SCORE)
    expected = (pose.keypoints[15] + pose.keypoints[16]) / 2
    assert point is not None
    assert np.allclose(point, expected)


def test_feet_point_falls_back_to_hip_midpoint() -> None:
    pose = make_pose(score={15: 0.1, 16: 0.1})
    point = feet_point(pose, MIN_SCORE)
    expected = (pose.keypoints[11] + pose.keypoints[12]) / 2
    assert point is not None
    assert np.allclose(point, expected)


def test_make_pose_defaults_and_overrides() -> None:
    pose = make_pose(kp={9: (1.0, 2.0)}, score={5: 0.1}, offset=(10.0, 0.0))
    assert pose.scores.shape == (17,)
    assert pose.scores[5] == 0.1
    assert np.all(np.delete(pose.scores, 5) == 0.9)
    assert np.allclose(pose.keypoints[9], (11.0, 2.0))
    assert np.allclose(pose.keypoints[0], (650.0, 200.0))
