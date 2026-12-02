"""Decide per tracked person whether they hold an item taken from a shelf.

When a wrist enters a shelf zone, a square "spot" is placed around the entry
point and a baseline patch is taken from the newest recent frame in which no
person's box covered it. After the wrist leaves, the spot is re-read as soon as
nobody covers it (at most ``item_settle_s`` later) and compared to the baseline:
a changed shelf means an item was taken, a restored shelf means it was put back.
When the spot cannot be read cleanly, the person falls back to "holding".

Every resolved read is logged at DEBUG (track, spot, diff, changed) for calibrating
``item_change_threshold``; the measured diff is also in the TAKE / PUT_BACK detail.
Otherwise the tracker has no side effects and never reads the clock; the caller passes
the source timestamp ``t`` (seconds) into :meth:`ItemTracker.update`.
"""

import logging
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import count

import cv2
import numpy as np

from securita.config import RuleConfig
from securita.types import Event, EventType, PersonPose, TrackedPerson
from securita.zones import (
    L_HIP,
    L_SHOULDER,
    R_HIP,
    R_SHOULDER,
    ZoneMap,
    wrist_points,
)

log = logging.getLogger(__name__)

_MIN_SIDE = 16
_BUFFER_MIN_S = 2.0
_BBOX_TORSO_FRAC = 0.3
_BOX_PAD = 8  # px added around person boxes for overlap tests (arm / box lag)

Box = tuple[int, int, int, int]
FBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Spot:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels
    missing: bool


@dataclass
class _Spot:
    id: int
    center: tuple[float, float]
    side: int
    box: Box
    baseline: np.ndarray | None  # gray uint8 patch, or None when no clear frame existed
    missing: bool = False


@dataclass
class _Check:
    track_id: int
    spot_id: int
    deadline: float


@dataclass
class _Track:
    spots: dict[int, _Spot] = field(default_factory=dict)
    wrist_spot: dict[int, int] = field(default_factory=dict)  # wrist kp -> spot it is in
    fallback: set[int] = field(default_factory=set)  # spot ids read as ambiguous

    def holding(self) -> bool:
        return bool(self.fallback) or any(s.missing for s in self.spots.values())


@dataclass(frozen=True, eq=False)
class _Buffered:
    t: float
    gray: np.ndarray
    boxes: list[FBox]


def _overlaps(a: Box, b: FBox) -> bool:
    """Overlap with positive area between spot ``a`` and person box ``b`` padded by 8 px."""
    bx0, by0 = b[0] - _BOX_PAD, b[1] - _BOX_PAD
    bx1, by1 = b[2] + _BOX_PAD, b[3] + _BOX_PAD
    return min(a[2], bx1) > max(a[0], bx0) and min(a[3], by1) > max(a[1], by0)


def _midpoint(pose: PersonPose, idxs: tuple[int, int], min_score: float) -> np.ndarray | None:
    pts = [pose.keypoints[i] for i in idxs if pose.scores[i] >= min_score]
    if not pts:
        return None
    return np.mean(np.asarray(pts, dtype=np.float64), axis=0)


def _torso_height(pose: PersonPose, min_score: float) -> float:
    sh = _midpoint(pose, (L_SHOULDER, R_SHOULDER), min_score)
    hip = _midpoint(pose, (L_HIP, R_HIP), min_score)
    if sh is not None and hip is not None:
        return float(np.hypot(*(hip - sh)))
    return _BBOX_TORSO_FRAC * float(pose.bbox[3] - pose.bbox[1])


def _patch_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference after blur and per-patch mean removal (0..255)."""
    fa = cv2.GaussianBlur(a.astype(np.float32), (5, 5), 0)
    fb = cv2.GaussianBlur(b.astype(np.float32), (5, 5), 0)
    fa = fa - float(fa.mean())
    fb = fb - float(fb.mean())
    return float(np.mean(np.abs(fa - fb)))


class ItemTracker:
    def __init__(self, zone_map: ZoneMap, rules: RuleConfig) -> None:
        self._shelves = [z for z in zone_map.zones if z.kind == "shelf"]
        self._rules = rules
        self._window = max(_BUFFER_MIN_S, rules.item_settle_s)
        self._buffer: deque[_Buffered] = deque()
        self._tracks: dict[int, _Track] = {}
        self._checks: dict[int, _Check] = {}  # spot id -> pending check
        self._ids = count(1)
        self._last_seen: dict[int, float] = {}

    # ----------------------------------------------------------------- queries
    def holding(self, track_id: int) -> bool:
        track = self._tracks.get(track_id)
        return track is not None and track.holding()

    def pending(self, track_id: int) -> bool:
        """True while a shelf read for this track is unresolved.

        That is: a check is scheduled for one of its spots, or one of its wrists is
        still inside a spot (the read will be scheduled when it leaves).
        """
        track = self._tracks.get(track_id)
        if track is not None and track.wrist_spot:
            return True
        return any(c.track_id == track_id for c in self._checks.values())

    def holders(self) -> frozenset[int]:
        return frozenset(tid for tid, tr in self._tracks.items() if tr.holding())

    def spots(self, track_id: int) -> list[Spot]:
        track = self._tracks.get(track_id)
        if track is None:
            return []
        return [Spot(box=s.box, missing=s.missing) for s in track.spots.values()]

    # ---------------------------------------------------------------- commands
    def clear(self, track_id: int) -> None:
        """Checkout: items are considered paid.

        Missing, fallback and baseline-less spots are removed (with any pending
        check), so a later reach to the same, still-empty place gets a fresh baseline
        instead of reading as a take against a stale full-shelf baseline.
        """
        track = self._tracks.get(track_id)
        if track is None:
            return
        stale = [
            sid
            for sid, s in track.spots.items()
            if s.missing or sid in track.fallback or s.baseline is None
        ]
        for sid in stale:
            del track.spots[sid]
            self._checks.pop(sid, None)
        track.wrist_spot = {k: v for k, v in track.wrist_spot.items() if v in track.spots}
        track.fallback.clear()

    def _expire(self, t: float) -> None:
        """Forget tracks not seen for ``track_ttl_s``: the tracker owns its own lifetime."""
        ttl = self._rules.track_ttl_s
        self.drop([tid for tid, seen in self._last_seen.items() if t - seen > ttl])

    def drop(self, track_ids: Iterable[int]) -> None:
        for tid in track_ids:
            self._last_seen.pop(tid, None)
            track = self._tracks.pop(tid, None)
            if track is None:
                continue
            for sid in track.spots:
                self._checks.pop(sid, None)

    def update(self, image: np.ndarray, people: list[TrackedPerson], t: float) -> list[Event]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes: list[FBox] = [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            for b in (p.pose.bbox for p in people)
        ]
        events: list[Event] = []
        for person in people:
            self._last_seen[person.track_id] = t
            self._update_wrists(person, gray, t)
        self._run_checks(gray, boxes, t, events)
        self._expire(t)
        self._buffer.append(_Buffered(t=t, gray=gray, boxes=boxes))
        while self._buffer and t - self._buffer[0].t > self._window:
            self._buffer.popleft()
        return events

    # --------------------------------------------------------------- internals
    def _in_shelf(self, pt: tuple[float, float] | None) -> bool:
        return pt is not None and any(z.contains(pt) for z in self._shelves)

    def _update_wrists(self, person: TrackedPerson, gray: np.ndarray, t: float) -> None:
        tid = person.track_id
        track = self._tracks.get(tid)
        for kp, pt in wrist_points(person.pose, self._rules.kp_min_score):
            inside = self._in_shelf(pt)
            was_in = track is not None and kp in track.wrist_spot
            if inside and not was_in:
                assert pt is not None
                if track is None:
                    track = self._tracks[tid] = _Track()
                spot = self._spot_for(track, person.pose, pt, gray, t)
                track.wrist_spot[kp] = spot.id
                self._checks.pop(spot.id, None)  # a new reach supersedes a pending read
            elif was_in and not inside:
                assert track is not None
                sid = track.wrist_spot.pop(kp)
                # Read the spot only once no wrist of this person is still in it.
                if sid in track.spots and sid not in track.wrist_spot.values():
                    self._checks[sid] = _Check(tid, sid, t + self._rules.item_settle_s)

    def _spot_for(
        self,
        track: _Track,
        pose: PersonPose,
        pt: tuple[float, float],
        gray: np.ndarray,
        t: float,
    ) -> _Spot:
        h, w = gray.shape[:2]
        cx = min(max(pt[0], 0.0), w - 1.0)
        cy = min(max(pt[1], 0.0), h - 1.0)
        for spot in track.spots.values():
            if np.hypot(cx - spot.center[0], cy - spot.center[1]) < spot.side / 2:
                if spot.baseline is None:
                    spot.baseline = self._baseline(spot.box, t)
                return spot
        torso = _torso_height(pose, self._rules.kp_min_score)
        side = max(_MIN_SIDE, round(self._rules.item_patch_scale * torso))
        x0 = round(cx) - side // 2
        y0 = round(cy) - side // 2
        box: Box = (max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side))
        spot = _Spot(
            id=next(self._ids),
            center=(cx, cy),
            side=side,
            box=box,
            baseline=self._baseline(box, t),
        )
        track.spots[spot.id] = spot
        return spot

    def _baseline(self, box: Box, t: float) -> np.ndarray | None:
        x0, y0, x1, y1 = box
        for frame in reversed(self._buffer):
            if frame.t < t and not any(_overlaps(box, b) for b in frame.boxes):
                return frame.gray[y0:y1, x0:x1].copy()
        return None

    def _run_checks(
        self, gray: np.ndarray, boxes: list[FBox], t: float, events: list[Event]
    ) -> None:
        for sid, check in list(self._checks.items()):
            track = self._tracks.get(check.track_id)
            spot = track.spots.get(sid) if track is not None else None
            if track is None or spot is None or sid in track.wrist_spot.values():
                del self._checks[sid]
                continue
            if spot.baseline is None:
                self._resolve(check.track_id, track, spot, None, t, events)
            elif not any(_overlaps(spot.box, b) for b in boxes):
                x0, y0, x1, y1 = spot.box
                diff = _patch_diff(spot.baseline, gray[y0:y1, x0:x1])
                self._resolve(check.track_id, track, spot, diff, t, events)
            elif t >= check.deadline:
                self._resolve(check.track_id, track, spot, None, t, events)
            else:
                continue
            del self._checks[sid]

    def _resolve(
        self,
        tid: int,
        track: _Track,
        spot: _Spot,
        diff: float | None,
        t: float,
        events: list[Event],
    ) -> None:
        """Apply one read; ``diff is None`` means ambiguous (occluded / no baseline)."""
        was_holding = track.holding()
        if diff is None:
            log.debug("item read track=%d spot=%d ambiguous", tid, spot.id)
            track.fallback.add(spot.id)
            if not was_holding:
                events.append(Event(tid, EventType.TAKE, t, "reach_only"))
            return
        changed = diff >= self._rules.item_change_threshold
        log.debug("item read track=%d spot=%d diff=%.1f changed=%s", tid, spot.id, diff, changed)
        track.fallback.discard(spot.id)
        if changed:
            spot.missing = True
            if not was_holding:
                events.append(Event(tid, EventType.TAKE, t, f"shelf_change diff={diff:.1f}"))
        else:
            spot.missing = False
            if was_holding and not track.holding():
                events.append(Event(tid, EventType.PUT_BACK, t, f"diff={diff:.1f}"))
