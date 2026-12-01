import numpy as np

from securita.pose import poses_from_arrays


def test_bbox_padded_and_sparse_person_dropped():
    kps = np.zeros((2, 17, 2))
    sc = np.zeros((2, 17))
    kps[0, :, 0] = np.linspace(100, 200, 17)
    kps[0, :, 1] = np.linspace(50, 250, 17)
    sc[0] = 0.9
    sc[1, :4] = 0.9  # only 4 visible -> dropped
    poses = poses_from_arrays(kps, sc)
    assert len(poses) == 1
    np.testing.assert_allclose(poses[0].bbox, [90, 30, 210, 270])
    assert poses[0].keypoints.shape == (17, 2) and poses[0].scores.shape == (17,)
