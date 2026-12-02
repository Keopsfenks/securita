"""ItemTracker: shelf-change TAKE / PUT_BACK detection on synthetic frames.

Fixture: a 640x480 BGR "shelf" image of seeded blocky noise (8 px blocks, values
30..199 so a +40 brightness shift never clips) with one shelf zone. Poses come
from ``tests.synthetic.make_pose`` with the default skeleton (torso height 140 px
-> spot side round(0.35 * 140) = 49 px) and an explicit bbox per frame; only the
right wrist (kp 10) and the bbox matter for the tracker.
"""

import logging
import re

import cv2
import numpy as np
import pytest

from securita.config import RuleConfig, ZoneConfig
from securita.items import ItemTracker, Spot
from securita.types import Event, EventType, TrackedPerson
from securita.zones import ZoneMap
from tests.synthetic import make_pose

W, H = 640, 480
SHELF = [(200.0, 100.0), (600.0, 100.0), (600.0, 400.0), (200.0, 400.0)]
SPOT = (400.0, 250.0)
OUT = (620.0, 450.0)  # right wrist outside every shelf zone
AWAY_BOX = (480.0, 280.0, 640.0, 480.0)  # does not overlap the spot box
REACH_BOX = (360.0, 200.0, 640.0, 480.0)  # overlaps the spot box
DT = 0.1
SETTLE = RuleConfig().item_settle_s


def make_shelf() -> np.ndarray:
    rng = np.random.default_rng(7)
    small = rng.integers(30, 200, size=(H // 8, W // 8), dtype=np.uint8)
    gray = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def take_at(image: np.ndarray, cx: int, cy: int) -> np.ndarray:
    """Paint a 40x40 black rectangle centered at (cx, cy) (clipped to the image)."""
    out = image.copy()
    out[max(0, cy - 20) : cy + 20, max(0, cx - 20) : cx + 20] = 0
    return out


SHELF_IMG = make_shelf()
TAKEN_IMG = take_at(SHELF_IMG, 400, 250)


def person(
    tid: int = 1,
    wrist: tuple[float, float] | None = None,
    box: tuple[float, float, float, float] = AWAY_BOX,
    kp: dict[int, tuple[float, float]] | None = None,
    score: dict[int, float] | None = None,
) -> TrackedPerson:
    kps = {10: wrist or OUT, **(kp or {})}
    pose = make_pose(kp=kps, score=score, bbox=np.array(box, dtype=np.float64))
    return TrackedPerson(track_id=tid, pose=pose)


class Scene:
    def __init__(self, zones: list[ZoneConfig] | None = None) -> None:
        zone_map = ZoneMap(zones or [ZoneConfig(name="shelf", kind="shelf", polygon=SHELF)])
        self.tracker = ItemTracker(zone_map, RuleConfig())
        self.i = 0
        self.events: list[Event] = []

    @property
    def t(self) -> float:
        return self.i * DT

    def step(
        self,
        image: np.ndarray,
        people: list[TrackedPerson],
        occluders: list[np.ndarray] | None = None,
    ) -> list[Event]:
        evs = self.tracker.update(image, people, self.i * DT, occluders)
        self.i += 1
        self.events += evs
        return evs

    def steps(self, n: int, image: np.ndarray, people: list[TrackedPerson]) -> list[Event]:
        out: list[Event] = []
        for _ in range(n):
            out += self.step(image, people)
        return out


def reach(
    sc: Scene,
    at: tuple[float, float] = SPOT,
    before: np.ndarray = SHELF_IMG,
    after: np.ndarray = SHELF_IMG,
    tid: int = 1,
    reach_box: tuple[float, float, float, float] = REACH_BOX,
    kp: dict[int, tuple[float, float]] | None = None,
) -> list[Event]:
    """Idle away from the spot, reach in at ``at``, leave, then a few clear frames."""
    evs = sc.steps(3, before, [person(tid, kp=kp)])
    evs += sc.steps(3, before, [person(tid, wrist=at, box=reach_box, kp=kp)])
    evs += sc.steps(3, after, [person(tid, kp=kp)])
    return evs


def kinds(events: list[Event]) -> list[tuple[EventType, str]]:
    """Event types and details with the measured ``diff=`` value stripped."""
    return [(e.type, re.sub(r"\s*diff=\S+", "", e.detail)) for e in events]


def test_take_then_put_back() -> None:
    sc = Scene()
    evs = reach(sc, after=TAKEN_IMG)
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]
    assert evs[0].track_id == 1
    assert sc.tracker.holding(1)
    assert sc.tracker.holders() == frozenset({1})
    assert [s.missing for s in sc.tracker.spots(1)] == [True]

    evs = reach(sc, before=TAKEN_IMG, after=SHELF_IMG)
    assert kinds(evs) == [(EventType.PUT_BACK, "")]
    assert not sc.tracker.holding(1)
    assert sc.tracker.holders() == frozenset()
    assert [s.missing for s in sc.tracker.spots(1)] == [False]


def test_take_resolves_on_exit_frame() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    evs = sc.step(TAKEN_IMG, [person()])
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_empty_reach_no_event() -> None:
    sc = Scene()
    assert reach(sc) == []
    assert not sc.tracker.holding(1)
    assert sc.tracker.holders() == frozenset()
    assert sc.tracker.spots(1) == [Spot(box=(376, 226, 425, 275), missing=False)]


def test_spot_box_is_plain_ints() -> None:
    sc = Scene()
    reach(sc)
    (spot,) = sc.tracker.spots(1)
    assert all(type(v) is int for v in spot.box)


def test_occluded_spot_falls_back_once() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    exit_t = sc.t
    # Wrist out, but the body box stays over the spot for > item_settle_s.
    sc.steps(25, TAKEN_IMG, [person(box=REACH_BOX)])
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]
    assert sc.events[0].t >= exit_t + SETTLE - 1e-6
    assert sc.tracker.holding(1)

    # Second reach to the same spot, still occluded: no further event.
    sc.steps(3, TAKEN_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(25, TAKEN_IMG, [person(box=REACH_BOX)])
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]
    assert sc.tracker.holding(1)
    assert len(sc.tracker.spots(1)) == 1


def test_no_event_before_settle_deadline() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    exit_t = sc.t
    while sc.t < exit_t + SETTLE - 0.15:
        assert sc.step(TAKEN_IMG, [person(box=REACH_BOX)]) == []
    assert not sc.tracker.holding(1)


def test_other_person_occluding_delays_then_falls_back() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person(1), person(2, box=AWAY_BOX)])
    sc.steps(3, SHELF_IMG, [person(1, wrist=SPOT, box=REACH_BOX), person(2)])
    # Track 1 is away; track 2's box now covers the spot.
    sc.steps(25, SHELF_IMG, [person(1), person(2, box=REACH_BOX)])
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]
    assert sc.events[0].track_id == 1
    assert sc.tracker.holders() == frozenset({1})


def test_occlusion_clears_before_deadline_reads_patch() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    assert sc.steps(10, TAKEN_IMG, [person(box=REACH_BOX)]) == []
    evs = sc.step(TAKEN_IMG, [person()])
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_no_reach_only_when_already_holding() -> None:
    sc = Scene()
    reach(sc, after=TAKEN_IMG)
    other = (300.0, 150.0)
    cover = (250.0, 100.0, 640.0, 480.0)  # overlaps the spot around ``other``
    sc.steps(3, TAKEN_IMG, [person(wrist=other, box=cover)])
    sc.steps(25, TAKEN_IMG, [person(box=cover)])
    assert kinds(sc.events) == [(EventType.TAKE, "shelf_change")]
    assert sc.tracker.holding(1)


def test_no_baseline_is_ambiguous() -> None:
    sc = Scene()
    # The body box covers the spot in every frame before the entry: no baseline.
    sc.steps(3, SHELF_IMG, [person(box=REACH_BOX)])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    evs = sc.steps(3, SHELF_IMG, [person()])
    assert kinds(evs) == [(EventType.TAKE, "reach_only")]
    assert sc.tracker.holding(1)


def test_clean_read_on_fallback_spot_clears_it() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(25, SHELF_IMG, [person(box=REACH_BOX)])
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]

    evs = reach(sc)  # same spot, clean, unchanged
    assert kinds(evs) == [(EventType.PUT_BACK, "")]
    assert not sc.tracker.holding(1)


def test_clean_read_elsewhere_keeps_fallback() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(25, SHELF_IMG, [person(box=REACH_BOX)])
    assert sc.tracker.holding(1)

    assert reach(sc, at=(250.0, 350.0), reach_box=(220.0, 320.0, 640.0, 480.0)) == []
    assert sc.tracker.holding(1)


def test_global_brightness_change_is_not_a_take() -> None:
    sc = Scene()
    brighter = cv2.add(SHELF_IMG, np.full_like(SHELF_IMG, 40))
    assert int(SHELF_IMG.max()) + 40 <= 255  # no clipping in the fixture
    assert reach(sc, after=brighter) == []
    assert not sc.tracker.holding(1)


def test_drop_clears_pending_and_state() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(2, TAKEN_IMG, [person(box=REACH_BOX)])  # check pending, occluded
    sc.tracker.drop([1])
    assert sc.tracker.spots(1) == []
    assert not sc.tracker.holding(1)
    # The occluder leaves and the deadline passes: nothing resolves.
    assert sc.steps(30, TAKEN_IMG, [person(2)]) == []
    assert sc.tracker.holders() == frozenset()
    assert sc.tracker.spots(1) == []


def test_drop_then_same_tid_starts_fresh() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])  # wrist inside
    sc.tracker.drop([1])
    # Same id reappears with the wrist still inside: that is a fresh entry, and the
    # stale "inside" state must not schedule a check for the dropped spot.
    assert sc.steps(3, SHELF_IMG, [person()]) == []
    assert sc.tracker.spots(1) == []
    assert reach(sc, after=TAKEN_IMG) != []
    assert sc.tracker.holding(1)


def test_drop_unknown_ids_is_noop() -> None:
    sc = Scene()
    sc.tracker.drop([42, 43])
    assert sc.tracker.holders() == frozenset()


def test_spot_clipped_at_image_edge() -> None:
    edge = [(0.0, 100.0), (300.0, 100.0), (300.0, 400.0), (0.0, 400.0)]
    sc = Scene([ZoneConfig(name="edge", kind="shelf", polygon=edge)])
    evs = reach(
        sc,
        at=(2.0, 250.0),
        after=take_at(SHELF_IMG, 2, 250),
        reach_box=(0.0, 200.0, 640.0, 480.0),
    )
    (spot,) = sc.tracker.spots(1)
    assert spot.box[0] == 0
    assert spot.box[2] > spot.box[0] and spot.box[3] > spot.box[1]
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_tiny_torso_uses_min_side() -> None:
    sc = Scene()
    tiny = {5: (600.0, 300.0), 6: (610.0, 300.0), 11: (600.0, 305.0), 12: (610.0, 305.0)}
    evs = reach(sc, after=TAKEN_IMG, kp=tiny)
    (spot,) = sc.tracker.spots(1)
    assert spot.box == (392, 242, 408, 258)
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_torso_falls_back_to_bbox_height() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person(score={5: 0.0, 6: 0.0})])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX, score={5: 0.0, 6: 0.0})])
    # REACH_BOX height 280 -> torso 84 -> side round(0.35 * 84) = 29.
    (spot,) = sc.tracker.spots(1)
    assert spot.box[2] - spot.box[0] == 29
    assert spot.box[3] - spot.box[1] == 29


def test_wrist_lost_counts_as_exit() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    evs = sc.steps(2, TAKEN_IMG, [person(wrist=SPOT, score={10: 0.0})])
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_clear_on_checkout() -> None:
    sc = Scene()
    reach(sc, after=TAKEN_IMG)
    assert sc.tracker.holding(1)
    sc.tracker.clear(1)
    assert not sc.tracker.holding(1)
    assert sc.tracker.holders() == frozenset()
    assert not any(s.missing for s in sc.tracker.spots(1))
    # Reaching the same (still empty) spot after paying is not a new take.
    assert reach(sc, before=TAKEN_IMG, after=TAKEN_IMG) == []
    assert not sc.tracker.holding(1)


def test_clear_resets_fallback() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(25, SHELF_IMG, [person(box=REACH_BOX)])
    assert sc.tracker.holding(1)
    sc.tracker.clear(1)
    assert not sc.tracker.holding(1)


def test_second_reach_same_spot_reuses_baseline() -> None:
    sc = Scene()
    assert kinds(reach(sc, after=TAKEN_IMG)) == [(EventType.TAKE, "shelf_change")]
    # Nearby reach (distance < side / 2), shelf still empty: same spot, no event.
    assert reach(sc, at=(410.0, 255.0), before=TAKEN_IMG, after=TAKEN_IMG) == []
    assert len(sc.tracker.spots(1)) == 1
    # Put back from a third nearby reach: compared to the original baseline.
    evs = reach(sc, at=(405.0, 245.0), before=TAKEN_IMG, after=SHELF_IMG)
    assert kinds(evs) == [(EventType.PUT_BACK, "")]
    assert len(sc.tracker.spots(1)) == 1


def test_far_reach_opens_new_spot() -> None:
    sc = Scene()
    reach(sc)
    reach(sc, at=(250.0, 350.0), reach_box=(220.0, 320.0, 640.0, 480.0))
    assert len(sc.tracker.spots(1)) == 2


def test_reentry_cancels_pending_check() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(5, SHELF_IMG, [person(box=REACH_BOX)])  # exit, check pending
    # Hand goes back in and stays past the first check's deadline.
    assert sc.steps(25, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)]) == []
    assert sc.steps(3, SHELF_IMG, [person()]) == []
    assert not sc.tracker.holding(1)


def test_two_wrists_same_spot_wait_for_both() -> None:
    sc = Scene()
    both = {9: SPOT}
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX, kp=both)])
    # Left wrist leaves; right wrist lingers in the spot for 3 s (> item_settle_s).
    assert sc.steps(30, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)]) == []
    assert not sc.tracker.holding(1)
    assert len(sc.tracker.spots(1)) == 1
    # The real outcome is decided once the second wrist leaves.
    evs = sc.steps(3, TAKEN_IMG, [person()])
    assert kinds(sc.events) == [(EventType.TAKE, "shelf_change")]
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_clear_drops_fallback_spot_baseline() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(25, TAKEN_IMG, [person(box=REACH_BOX)])  # item taken, read ambiguous
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]
    sc.tracker.clear(1)
    # After paying, a reach to the same (still empty) spot is not a take.
    assert reach(sc, before=TAKEN_IMG, after=TAKEN_IMG) == []
    assert not sc.tracker.holding(1)


def test_reused_spot_without_baseline_gets_one() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person(box=REACH_BOX)])  # occluded before entry
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    sc.steps(3, SHELF_IMG, [person()])
    assert kinds(sc.events) == [(EventType.TAKE, "reach_only")]
    # Later reach with a clear view before entry and no change: clean read.
    evs = reach(sc)
    assert kinds(evs) == [(EventType.PUT_BACK, "")]
    assert not sc.tracker.holding(1)
    assert len(sc.tracker.spots(1)) == 1


def test_box_within_pad_counts_as_occluding() -> None:
    sc = Scene()
    near = (430.0, 280.0, 640.0, 480.0)  # 5 px right of the spot box (x1 = 425)
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    assert sc.steps(10, TAKEN_IMG, [person(box=near)]) == []
    evs = sc.step(TAKEN_IMG, [person()])
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]


def test_unseen_track_expires_after_ttl() -> None:
    sc = Scene()
    ttl = RuleConfig().track_ttl_s
    reach(sc)  # unchanged shelf: no event, but a track + spot exist
    assert len(sc.tracker.spots(1)) == 1
    sc.steps(int(ttl / DT) + 5, SHELF_IMG, [])  # person gone for longer than the ttl
    assert sc.tracker.holders() == frozenset()
    assert sc.tracker.spots(1) == []


def test_holder_absent_less_than_ttl_keeps_holding() -> None:
    sc = Scene()
    reach(sc, after=TAKEN_IMG)
    assert sc.tracker.holding(1)
    sc.steps(int(RuleConfig().track_ttl_s / DT) - 10, TAKEN_IMG, [])
    assert sc.tracker.holding(1)
    sc.step(TAKEN_IMG, [person()])  # reappears
    assert sc.tracker.holding(1)


def test_details_carry_measured_diff_and_reads_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="securita.items")
    sc = Scene()
    (take,) = reach(sc, after=TAKEN_IMG)
    assert re.fullmatch(r"shelf_change diff=\d+\.\d", take.detail)
    assert float(take.detail.split("=")[1]) >= RuleConfig().item_change_threshold
    (put_back,) = reach(sc, before=TAKEN_IMG, after=SHELF_IMG)
    assert re.fullmatch(r"diff=\d+\.\d", put_back.detail)
    assert float(put_back.detail.split("=")[1]) < RuleConfig().item_change_threshold
    reads = [r.getMessage() for r in caplog.records if r.getMessage().startswith("item read")]
    assert len(reads) == 2
    assert "track=1" in reads[0] and "changed=True" in reads[0] and "diff=" in reads[0]
    assert "changed=False" in reads[1]


TINY = {5: (600.0, 300.0), 6: (610.0, 300.0), 11: (600.0, 305.0), 12: (610.0, 305.0)}


def test_spot_clipped_to_shelf_zone() -> None:
    sc = Scene()
    reach(sc, at=(200.0, 250.0))  # on the zone's left edge (x = 200)
    (spot,) = sc.tracker.spots(1)
    x0, y0, x1, y1 = spot.box
    assert x0 >= 200 and y0 >= 100 and x1 <= 600 and y1 <= 400
    assert (x0, x1) == (200, 225)  # the outside half is cut, the inside half kept
    assert y1 - y0 == 49


def test_spot_on_zone_edge_keeps_min_side_inside_zone() -> None:
    sc = Scene()
    reach(sc, at=(200.0, 250.0), kp=TINY)  # side 16: only 8 px would overlap the zone
    (spot,) = sc.tracker.spots(1)
    assert spot.box == (200, 242, 216, 258)


def test_spot_in_zone_narrower_than_min_side_is_not_empty() -> None:
    strip = [(300.0, 100.0), (310.0, 100.0), (310.0, 400.0), (300.0, 400.0)]
    sc = Scene([ZoneConfig(name="strip", kind="shelf", polygon=strip)])
    reach(sc, at=(305.0, 250.0), kp=TINY, reach_box=(290.0, 200.0, 640.0, 480.0))
    (spot,) = sc.tracker.spots(1)
    assert spot.box == (300, 242, 310, 258)


def test_untracked_occluder_defers_read() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    cover = [np.array(REACH_BOX, dtype=np.float64)]  # a pose the tracker did not confirm
    for _ in range(10):
        assert sc.step(TAKEN_IMG, [person()], occluders=cover) == []
    assert sc.tracker.pending(1)
    evs = sc.step(TAKEN_IMG, [person()], occluders=[])
    assert kinds(evs) == [(EventType.TAKE, "shelf_change")]
    assert not sc.tracker.pending(1)


def test_untracked_occluder_blocks_baseline() -> None:
    sc = Scene()
    cover = [np.array(REACH_BOX, dtype=np.float64)]
    for _ in range(3):
        sc.step(SHELF_IMG, [person()], occluders=cover)
    sc.steps(3, SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    evs = sc.steps(3, SHELF_IMG, [person()])
    assert kinds(evs) == [(EventType.TAKE, "reach_only")]  # no clear baseline


def test_pending_while_wrist_inside_or_check_open() -> None:
    sc = Scene()
    sc.steps(3, SHELF_IMG, [person()])
    assert not sc.tracker.pending(1)
    sc.step(SHELF_IMG, [person(wrist=SPOT, box=REACH_BOX)])
    assert sc.tracker.pending(1)  # wrist inside the spot
    sc.step(SHELF_IMG, [person(box=REACH_BOX)])
    assert sc.tracker.pending(1)  # check scheduled, spot covered
    sc.step(SHELF_IMG, [person()])
    assert not sc.tracker.pending(1)  # read resolved (no change)


def test_no_shelf_zones_does_nothing() -> None:
    exit_zone = ZoneConfig(name="door", kind="exit", polygon=SHELF)
    sc = Scene([exit_zone])
    assert reach(sc, after=TAKEN_IMG) == []
    assert sc.tracker.holders() == frozenset()
    assert sc.tracker.spots(1) == []
    assert not sc.tracker.pending(1)
