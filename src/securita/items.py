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
from collections.abc import Iterable, Sequence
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
    Zone,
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
    gray: np.ndarray  # gray crop of the shelf area; its top-left pixel is ``origin``
    origin: tuple[int, int]
    boxes: list[FBox]

    def patch(self, box: Box) -> np.ndarray | None:
        """The ``box`` (frame pixels) region of this crop, or None if not fully inside."""
        ox, oy = self.origin
        x0, y0, x1, y1 = box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy
        h, w = self.gray.shape[:2]
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        return self.gray[y0:y1, x0:x1]


def _rect(polygon: np.ndarray, w: int, h: int) -> Box:
    """Integer bounding rectangle of ``polygon`` clipped to a ``w`` x ``h`` frame."""
    x0 = int(np.floor(polygon[:, 0].min()))
    y0 = int(np.floor(polygon[:, 1].min()))
    x1 = int(np.ceil(polygon[:, 0].max()))
    y1 = int(np.ceil(polygon[:, 1].max()))
    return (max(0, x0), max(0, y0), min(w, x1), min(h, y1))


def _clip_axis(lo: int, hi: int, zlo: int, zhi: int) -> tuple[int, int]:
    """Clip ``[lo, hi)`` to ``[zlo, zhi)``, growing it back to 16 px inside the zone.

    When the zone is narrower than 16 px the result is what the zone allows; it is
    never empty (at least 1 px).
    """
    a, b = max(lo, zlo), min(hi, zhi)
    need = max(1, min(_MIN_SIDE, zhi - zlo))
    if b - a < need:
        a = max(zlo, min(a, zhi - need))
        b = a + need
    return a, b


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
        self._shelf_pts = (
            np.concatenate([z.polygon for z in self._shelves]) if self._shelves else None
        )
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

    def update(
        self,
        image: np.ndarray,
        people: list[TrackedPerson],
        t: float,
        occluders: Sequence[np.ndarray] | None = None,
    ) -> list[Event]:
        """Process one raw frame; return TAKE / PUT_BACK events.

        ``occluders`` are the boxes (xyxy) that can hide a spot, e.g. every detected
        pose, tracked or not; by default the boxes of ``people``.
        """
        if self._shelf_pts is None:
            return []  # no shelf zones: nothing to read
        h, w = image.shape[:2]
        ox0, oy0, ox1, oy1 = _rect(self._shelf_pts, w, h)
        if ox1 <= ox0 or oy1 <= oy0:
            return []  # the shelf zones lie outside the frame
        if occluders is None:
            occluders = [p.pose.bbox for p in people]
        # Only the shelf area is converted and buffered (per-frame cost and memory).
        frame = _Buffered(
            t=t,
            gray=cv2.cvtColor(image[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2GRAY),
            origin=(ox0, oy0),
            boxes=[(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in occluders],
        )
        events: list[Event] = []
        for person in people:
            self._last_seen[person.track_id] = t
            self._update_wrists(person, w, h, t)
        self._run_checks(frame, t, events)
        self._expire(t)
        self._buffer.append(frame)
        while self._buffer and t - self._buffer[0].t > self._window:
            self._buffer.popleft()
        return events

    # --------------------------------------------------------------- internals
    def _shelf_at(self, pt: tuple[float, float] | None) -> Zone | None:
        """The first shelf zone containing ``pt``."""
        if pt is None:
            return None
        return next((z for z in self._shelves if z.contains(pt)), None)

    def _update_wrists(self, person: TrackedPerson, w: int, h: int, t: float) -> None:
        tid = person.track_id
        track = self._tracks.get(tid)
        for kp, pt in wrist_points(person.pose, self._rules.kp_min_score):
            zone = self._shelf_at(pt)
            inside = zone is not None
            was_in = track is not None and kp in track.wrist_spot
            if zone is not None and not was_in:
                assert pt is not None
                if track is None:
                    track = self._tracks[tid] = _Track()
                spot = self._spot_for(track, person.pose, pt, zone, w, h, t)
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
        zone: Zone,
        w: int,
        h: int,
        t: float,
    ) -> _Spot:
        """The spot around ``pt``: an existing one nearby, or a new one clipped to ``zone``."""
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
        zx0, zy0, zx1, zy1 = _rect(zone.polygon, w, h)
        bx0, bx1 = _clip_axis(max(0, x0), min(w, x0 + side), zx0, zx1)
        by0, by1 = _clip_axis(max(0, y0), min(h, y0 + side), zy0, zy1)
        box: Box = (bx0, by0, bx1, by1)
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
        for frame in reversed(self._buffer):
            if frame.t < t and not any(_overlaps(box, b) for b in frame.boxes):
                patch = frame.patch(box)
                return patch.copy() if patch is not None else None
        return None

    def _run_checks(self, frame: _Buffered, t: float, events: list[Event]) -> None:
        for sid, check in list(self._checks.items()):
            track = self._tracks.get(check.track_id)
            spot = track.spots.get(sid) if track is not None else None
            if track is None or spot is None or sid in track.wrist_spot.values():
                del self._checks[sid]
                continue
            patch = frame.patch(spot.box)
            if spot.baseline is None or patch is None or patch.shape != spot.baseline.shape:
                self._resolve(check.track_id, track, spot, None, t, events)
            elif not any(_overlaps(spot.box, b) for b in frame.boxes):
                diff = _patch_diff(spot.baseline, patch)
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
