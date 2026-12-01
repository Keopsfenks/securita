"""Turn per-track pose sequences into behavior events.

The extractor is pure: it performs no I/O and never reads the clock; the caller
passes the source timestamp ``t`` (seconds) into :meth:`EventExtractor.update`.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from securita.config import RuleConfig
from securita.types import Event, EventType, PersonPose, TrackedPerson
from securita.zones import ZoneMap, feet_point, torso_region, wrist_points

_EPS = 1e-6
_DISAPPEAR_TOLERANCE = 0.2  # fraction of torso size
_WRIST_NAMES = {9: "l_wrist", 10: "r_wrist"}

Point = tuple[float, float]


@dataclass
class _WristState:
    shelf_zone: str | None = None  # shelf zone the wrist is currently in
    last_reach_t: float | None = None  # most recent time the wrist was in a shelf zone
    torso_entry_t: float | None = None  # start of the current continuous torso stay
    last_pos: Point | None = None  # last visible position (None if not visible last frame)


@dataclass
class _TrackState:
    last_seen: float
    wrists: dict[int, _WristState] = field(default_factory=dict)
    checkout_entry_t: float | None = None
    checkout_emitted: bool = False
    exit_emitted: bool = False
    loiter_zone: str | None = None
    loiter_entry_t: float | None = None
    loiter_emitted: bool = False


def _in_polygon(poly: np.ndarray, pt: Point) -> bool:
    return cv2.pointPolygonTest(poly.astype(np.float32), pt, False) >= 0


def _near_polygon(poly: np.ndarray, pt: Point, tolerance_frac: float) -> bool:
    """True if ``pt`` is inside ``poly`` or within ``tolerance_frac`` of its size outside.

    Size is the diagonal of the polygon's bounding box.
    """
    poly32 = poly.astype(np.float32)
    size = float(np.hypot(*(poly.max(axis=0) - poly.min(axis=0))))
    dist = cv2.pointPolygonTest(poly32, pt, True)  # >= 0 inside, negative outside
    return dist >= -tolerance_frac * size


class EventExtractor:
    def __init__(self, zone_map: ZoneMap, rules: RuleConfig) -> None:
        self._zones = zone_map
        self._rules = rules
        self._tracks: dict[int, _TrackState] = {}

    def active_track_count(self) -> int:
        return len(self._tracks)

    def update(self, people: list[TrackedPerson], t: float) -> list[Event]:
        events: list[Event] = []
        # Sweep first so a track returning after > ttl starts from fresh state.
        ttl = self._rules.track_ttl_s
        for tid in [k for k, s in self._tracks.items() if t - s.last_seen > ttl]:
            del self._tracks[tid]
        for person in people:
            state = self._tracks.get(person.track_id)
            if state is None:
                state = _TrackState(last_seen=t)
                self._tracks[person.track_id] = state
            state.last_seen = t
            self._update_wrists(person, state, t, events)
            self._update_feet(person, state, t, events)
        return events

    def _shelf_zone_at(self, pt: Point) -> str | None:
        for zone in self._zones.zones_at(pt):
            if zone.kind == "shelf":
                return zone.name
        return None

    def _update_wrists(
        self, person: TrackedPerson, state: _TrackState, t: float, events: list[Event]
    ) -> None:
        rules = self._rules
        pose: PersonPose = person.pose
        torso = torso_region(pose, rules.kp_min_score)
        for idx, pos in wrist_points(pose, rules.kp_min_score):
            w = state.wrists.setdefault(idx, _WristState())
            name = _WRIST_NAMES.get(idx, f"kp{idx}")
            if pos is None:
                self._wrist_not_visible(person.track_id, name, w, torso, t, events)
                w.shelf_zone = None
                w.last_pos = None
                w.torso_entry_t = None  # never measure a dwell across a gap
                continue

            shelf = self._shelf_zone_at(pos)
            if shelf is not None:
                if shelf != w.shelf_zone:
                    events.append(Event(person.track_id, EventType.SHELF_REACH, t, shelf))
                    w.torso_entry_t = None  # a new reach starts a new episode
                w.last_reach_t = t
            w.shelf_zone = shelf
            w.last_pos = pos

            if w.last_reach_t is None:
                continue
            in_torso = torso is not None and _in_polygon(torso, pos)
            if not in_torso:
                w.torso_entry_t = None
                if t - w.last_reach_t > rules.reach_to_torso_window_s + _EPS:
                    w.last_reach_t = None  # episode expired
                continue
            if w.torso_entry_t is None:
                if t - w.last_reach_t > rules.reach_to_torso_window_s + _EPS:
                    w.last_reach_t = None
                    continue
                w.torso_entry_t = t
            if t - w.torso_entry_t >= rules.torso_dwell_s - _EPS:
                events.append(Event(person.track_id, EventType.CONCEALMENT, t, name))
                w.last_reach_t = None
                w.torso_entry_t = None

    def _wrist_not_visible(
        self,
        track_id: int,
        name: str,
        w: _WristState,
        torso: np.ndarray | None,
        t: float,
        events: list[Event],
    ) -> None:
        if w.last_pos is None or w.last_reach_t is None or torso is None:
            return
        if t - w.last_reach_t > self._rules.reach_to_torso_window_s + _EPS:
            w.last_reach_t = None
            return
        if _near_polygon(torso, w.last_pos, _DISAPPEAR_TOLERANCE):
            events.append(Event(track_id, EventType.CONCEALMENT, t, f"{name},disappeared"))
            w.last_reach_t = None
            w.torso_entry_t = None

    def _update_feet(
        self, person: TrackedPerson, state: _TrackState, t: float, events: list[Event]
    ) -> None:
        feet = feet_point(person.pose, self._rules.kp_min_score)
        if feet is None:
            return
        zones = self._zones.zones_at(feet)
        kinds = {z.kind for z in zones}

        # Checkout: dwell, once per continuous stay.
        if "checkout" in kinds:
            if state.checkout_entry_t is None:
                state.checkout_entry_t = t
            if (
                not state.checkout_emitted
                and t - state.checkout_entry_t >= self._rules.checkout_dwell_s - _EPS
            ):
                state.checkout_emitted = True
                events.append(Event(person.track_id, EventType.CHECKOUT_VISIT, t))
        else:
            state.checkout_entry_t = None
            state.checkout_emitted = False

        # Exit: once per entry into the exit zone; re-armed on leaving it.
        if "exit" in kinds:
            if not state.exit_emitted:
                state.exit_emitted = True
                events.append(Event(person.track_id, EventType.EXIT, t))
        else:
            state.exit_emitted = False

        # Loitering: dwell in the same shelf zone (by feet), once per stay.
        shelf_names = [z.name for z in zones if z.kind == "shelf"]
        if not shelf_names:
            state.loiter_zone = None
            state.loiter_entry_t = None
            state.loiter_emitted = False
            return
        if state.loiter_zone not in shelf_names:
            state.loiter_zone = shelf_names[0]
            state.loiter_entry_t = t
            state.loiter_emitted = False
        if (
            not state.loiter_emitted
            and state.loiter_entry_t is not None
            and t - state.loiter_entry_t >= self._rules.loitering_s - _EPS
        ):
            state.loiter_emitted = True
            events.append(Event(person.track_id, EventType.LOITERING, t, state.loiter_zone))
