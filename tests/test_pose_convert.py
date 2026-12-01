import numpy as np

from securita.pose import poses_from_arrays, trackable


def test_bbox_padded_and_partial_people_kept_for_blur():
    kps = np.zeros((3, 17, 2))
    sc = np.zeros((3, 17))
    kps[0, :, 0] = np.linspace(100, 200, 17)
    kps[0, :, 1] = np.linspace(50, 250, 17)
    sc[0] = 0.9
    kps[1, :3] = [[300, 100], [310, 90], [320, 100]]
    sc[1, :3] = 0.9  # head only: 3 visible keypoints -> kept, not trackable
    sc[2, :] = 0.05  # nothing >= 0.1 -> dropped
    poses = poses_from_arrays(kps, sc)
    assert len(poses) == 2
    np.testing.assert_allclose(poses[0].bbox, [90, 30, 210, 270])
    assert poses[0].keypoints.shape == (17, 2) and poses[0].scores.shape == (17,)
    np.testing.assert_allclose(poses[1].bbox, [298, 89, 322, 101])
    assert trackable(poses[0]) and not trackable(poses[1])


def test_low_score_only_person_bbox_uses_detect_threshold():
    kps = np.zeros((1, 17, 2))
    sc = np.zeros((1, 17))
    kps[0, 0] = [50, 60]
    kps[0, 5] = [40, 100]
    sc[0, [0, 5]] = 0.2  # below 0.3 but >= 0.1
    (pose,) = poses_from_arrays(kps, sc)
    np.testing.assert_allclose(pose.bbox, [39, 56, 51, 104])
    assert not trackable(pose)


def test_trackable_threshold_is_configurable():
    kps = np.zeros((1, 17, 2))
    kps[0, :, 0] = np.arange(17)
    sc = np.full((1, 17), 0.4)
    (pose,) = poses_from_arrays(kps, sc)
    assert trackable(pose, 0.3) and not trackable(pose, 0.5)
