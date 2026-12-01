import os
from pathlib import Path

import cv2
import pytest

from securita.pose import RtmlibPoseEstimator
from securita.types import PersonPose

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        os.environ.get("SECURITA_RUN_MODEL_TESTS") != "1",
        reason="model tests need SECURITA_RUN_MODEL_TESTS=1 (downloads ONNX weights)",
    ),
]


def test_pose_on_sample_image():
    path = os.environ.get("SECURITA_TEST_IMAGE")
    if not path or not Path(path).is_file():
        pytest.skip("set SECURITA_TEST_IMAGE to a photo containing a person")
    image = cv2.imread(path)
    assert image is not None
    poses = RtmlibPoseEstimator("lightweight", "cpu").estimate(image)
    assert len(poses) >= 1
    for p in poses:
        assert isinstance(p, PersonPose)
        assert p.keypoints.shape == (17, 2)
        assert p.scores.shape == (17,)
        assert p.bbox.shape == (4,)
