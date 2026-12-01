"""Tests for the event extractor, using 10 FPS synthetic pose sequences."""

from collections.abc import Callable

from securita.config import RuleConfig, ZoneConfig
from securita.events import EventExtractor
from securita.types import Event, EventType, PersonPose, TrackedPerson
from securita.zones import ZoneMap
from tests.synthetic import make_pose

FPS = 10
L_WRIST = 9
SHELF_WRIST = (500.0, 400.0)  # inside "aisle" shelf
TORSO_WRIST = (640.0, 350.0)  # inside the default torso region


def rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def zone_map() -> ZoneMap:
    return ZoneMap(
        [
            ZoneConfig(name="aisle", kind="shelf", polygon=rect(400, 300, 560, 500)),
            ZoneConfig(name="floor", kind="shelf", polygon=rect(500, 560, 780, 700)),
        ]
    )


def make_extractor(zones: ZoneMap | None = None) -> EventExtractor:
    return EventExtractor(zones or zone_map(), RuleConfig())


def run(
    extractor: EventExtractor,
    pose_at: Callable[[float], PersonPose | None],
    t_end: float,
    track_id: int = 1,
) -> list[Event]:
    events: list[Event] = []
    for i in range(int(round(t_end * FPS)) + 1):
        t = i / FPS
        pose = pose_at(t)
        people = [] if pose is None else [TrackedPerson(track_id, pose)]
        events.extend(extractor.update(people, t))
    return events


def of_type(events: list[Event], etype: EventType) -> list[Event]:
    return [e for e in events if e.type == etype]


def wrist_path(torso_from: float, torso_to: float) -> Callable[[float], PersonPose | None]:
    """Reach into the shelf at t=0..0.1, then touch the torso in [torso_from, torso_to]."""

    def pose_at(t: float) -> PersonPose | None:
        if t <= 0.1 + 1e-9:
            return make_pose(kp={L_WRIST: SHELF_WRIST})
        if torso_from - 1e-9 <= t <= torso_to + 1e-9:
            return make_pose(kp={L_WRIST: TORSO_WRIST})
        return make_pose()

    return pose_at


def test_reach_then_torso_emits_concealment() -> None:
    events = run(make_extractor(), wrist_path(2.0, 3.0), 5.0)
    conc = of_type(events, EventType.CONCEALMENT)
    assert len(conc) == 1
    assert conc[0].detail == "l_wrist"
    assert conc[0].track_id == 1
    reaches = of_type(events, EventType.SHELF_REACH)
    assert len(reaches) == 1
    assert reaches[0].detail == "aisle"


def test_torso_too_late_no_concealment() -> None:
    events = run(make_extractor(), wrist_path(3.5, 4.5), 6.0)
    assert of_type(events, EventType.CONCEALMENT) == []


def test_short_torso_touch_no_concealment() -> None:
    events = run(make_extractor(), wrist_path(2.0, 2.3), 5.0)
    assert of_type(events, EventType.CONCEALMENT) == []


def test_dwell_may_finish_after_window() -> None:
    events = run(make_extractor(), wrist_path(2.9, 3.6), 5.0)
    assert len(of_type(events, EventType.CONCEALMENT)) == 1


def test_wrist_disappears_near_torso_counts() -> None:
    def pose_at(t: float) -> PersonPose | None:
        if t < 0.05:
            return make_pose(kp={L_WRIST: SHELF_WRIST})
        if t < 0.35:
            return make_pose(kp={L_WRIST: TORSO_WRIST})
        return make_pose(kp={L_WRIST: TORSO_WRIST}, score={L_WRIST: 0.1})

    events = run(make_extractor(), pose_at, 3.0)
    conc = of_type(events, EventType.CONCEALMENT)
    assert len(conc) == 1
    assert conc[0].detail == "l_wrist,disappeared"


def test_person_leaving_frame_no_concealment() -> None:
    low = {i: 0.05 for i in range(17)}

    def pose_at(t: float) -> PersonPose | None:
        if t < 0.05:
            return make_pose(kp={L_WRIST: SHELF_WRIST})
        if t < 0.35:
            return make_pose(kp={L_WRIST: TORSO_WRIST})
        return make_pose(score=low)

    events = run(make_extractor(), pose_at, 3.0)
    assert of_type(events, EventType.CONCEALMENT) == []


def test_concealment_fires_once_per_episode_and_new_reach_restarts() -> None:
    def pose_at(t: float) -> PersonPose | None:
        if t < 0.05 or 5.0 <= t < 5.05:
            return make_pose(kp={L_WRIST: SHELF_WRIST})
        if 1.0 <= t < 2.0 or 6.0 <= t < 7.0:
            return make_pose(kp={L_WRIST: TORSO_WRIST})
        return make_pose()

    events = run(make_extractor(), pose_at, 8.0)
    assert len(of_type(events, EventType.CONCEALMENT)) == 2


def test_checkout_dwell_emits_once() -> None:
    zm = ZoneMap([ZoneConfig(name="till", kind="checkout", polygon=rect(500, 500, 800, 700))])
    events = run(make_extractor(zm), lambda t: make_pose(), 6.0)
    visits = of_type(events, EventType.CHECKOUT_VISIT)
    assert len(visits) == 1
    assert 3.0 - 1e-6 <= visits[0].t <= 3.2


def test_short_checkout_no_visit() -> None:
    zm = ZoneMap([ZoneConfig(name="till", kind="checkout", polygon=rect(500, 500, 800, 700))])
    events = run(make_extractor(zm), lambda t: make_pose() if t < 2.0 else None, 2.0)
    assert of_type(events, EventType.CHECKOUT_VISIT) == []


def test_exit_emits_once() -> None:
    zm = ZoneMap([ZoneConfig(name="door", kind="exit", polygon=rect(500, 500, 800, 700))])
    events = run(make_extractor(zm), lambda t: make_pose(), 3.0)
    assert len(of_type(events, EventType.EXIT)) == 1


def test_loitering_after_60s() -> None:
    events = run(make_extractor(), lambda t: make_pose(), 70.0)
    loiter = of_type(events, EventType.LOITERING)
    assert len(loiter) == 1
    assert loiter[0].detail == "floor"
    assert 60.0 - 1e-6 <= loiter[0].t <= 60.2


def test_no_loitering_before_60s() -> None:
    events = run(make_extractor(), lambda t: make_pose(), 50.0)
    assert of_type(events, EventType.LOITERING) == []


def test_stale_track_state_dropped() -> None:
    extractor = make_extractor()
    extractor.update([TrackedPerson(1, make_pose())], 0.0)
    assert extractor.active_track_count() == 1
    extractor.update([], 3.0)
    assert extractor.active_track_count() == 1
    extractor.update([], 6.0)
    assert extractor.active_track_count() == 0
