import numpy as np

from securita.tracking import PersonTracker, _iou_matrix
from tests.synthetic import make_pose


def test_iou_matrix_hand_computed():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 10, 10]], dtype=float)
    iou = _iou_matrix(a, b)
    assert iou.shape == (1, 3)
    np.testing.assert_allclose(iou[0], [50 / 150, 0.0, 1.0])


def test_iou_matrix_empty():
    assert _iou_matrix(np.zeros((0, 4)), np.zeros((2, 4))).shape == (0, 2)


def test_track_id_stable_for_moving_person():
    tracker = PersonTracker()
    ids = []
    for i in range(20):
        out = tracker.update([make_pose(offset=(5.0 * i, 0.0))], t=i / 15)
        if out:
            ids.append(out[0].track_id)
    assert len(ids) == 19  # confirmed from the second frame
    assert len(set(ids)) == 1


def test_two_people_get_distinct_ids_and_keep_them_when_order_swaps():
    tracker = PersonTracker()
    left = lambda i: make_pose(offset=(-300.0 + 3 * i, 0.0))  # noqa: E731
    right = lambda i: make_pose(offset=(300.0 + 3 * i, 0.0))  # noqa: E731
    tracker.update([left(0), right(0)], t=0.0)
    first = tracker.update([left(1), right(1)], t=0.1)
    ids = {id(p.pose): p.track_id for p in first}
    assert len(set(ids.values())) == 2
    lp, rp = left(2), right(2)
    out = tracker.update([rp, lp], t=0.2)  # swapped input order
    by_pose = {id(p.pose): p.track_id for p in out}
    left_id = next(p.track_id for p in first if p.pose.bbox[0] < 640)
    assert by_pose[id(lp)] == left_id
    assert by_pose[id(rp)] != left_id


def test_new_person_not_returned_on_first_frame():
    tracker = PersonTracker()
    assert tracker.update([make_pose()], t=0.0) == []
    assert len(tracker.update([make_pose()], t=0.1)) == 1


def test_track_survives_short_gap():
    tracker = PersonTracker(max_gap_s=1.5)
    tracker.update([make_pose()], t=0.0)
    tid = tracker.update([make_pose()], t=0.1)[0].track_id
    for k in range(5):
        assert tracker.update([], t=0.2 + k * 0.3) == []
    assert tracker.update([make_pose()], t=1.6)[0].track_id == tid  # gap 1.5 s


def test_track_lost_after_long_gap_gets_new_id():
    tracker = PersonTracker(max_gap_s=1.5)
    tracker.update([make_pose()], t=0.0)
    tid = tracker.update([make_pose()], t=0.1)[0].track_id
    tracker.update([], t=1.7)  # 1.6 s without a match -> dropped
    tracker.update([make_pose()], t=1.8)
    out = tracker.update([make_pose()], t=1.9)
    assert out[0].track_id != tid


def test_gap_is_measured_in_seconds_not_frames():
    # Many missed frames within the gap keep the track (a high-FPS source).
    tracker = PersonTracker(max_gap_s=1.5)
    tracker.update([make_pose()], t=0.0)
    tid = tracker.update([make_pose()], t=0.01)[0].track_id
    for k in range(100):
        tracker.update([], t=0.02 + k * 0.01)
    assert tracker.update([make_pose()], t=1.2)[0].track_id == tid


def test_tentative_track_deleted_on_first_miss():
    tracker = PersonTracker()
    tracker.update([make_pose()], t=0.0)  # tentative id 1
    tracker.update([], t=0.1)  # first miss -> deleted
    tracker.update([make_pose()], t=0.2)  # new tentative id 2
    out = tracker.update([make_pose()], t=0.3)
    assert out[0].track_id == 2
