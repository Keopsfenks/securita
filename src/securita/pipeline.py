"""Per-camera pipeline: source -> pose -> tracking -> events -> rules -> clips/store.

Incidents are linked by rule-engine episode, not by time: a HIGH alert flagged
``is_upgrade`` whose ``(track_id, episode)`` already produced an incident updates that
incident (same DB row, extended or second clip); every other alert is a new incident.

With item detection, a CONCEALMENT that arrives while the person's shelf read is still
pending is parked and replayed (with its original time) once the read resolves, at most
``item_settle_s + 1`` s later; events of that track queue behind it to keep their order.
"""

import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

from securita.clips import ClipRecorder
from securita.config import AppConfig
from securita.events import EventExtractor
from securita.items import ItemTracker
from securita.notify import Notifier
from securita.overlay import draw_item_spots, draw_skeleton, draw_zones
from securita.pose import PoseEstimator, RtmlibPoseEstimator, trackable
from securita.privacy import blur_faces
from securita.rules import RuleEngine
from securita.sources import FrameSource, open_source
from securita.store import AlertStore
from securita.tracking import PersonTracker
from securita.types import Alert, Event, EventType
from securita.zones import ZoneMap

log = logging.getLogger(__name__)

# (alert, clip path or None, is_upgrade of an earlier incident)
AlertCallback = Callable[[Alert, Path | None, bool], None]

# (track_id, episode) -> alert row id (live) or True (dry run)
IncidentKey = tuple[int, int]


def incident_key(alert: Alert) -> IncidentKey:
    return (alert.track_id, alert.episode)


def is_incident_upgrade(alert: Alert, incidents: dict[IncidentKey, int | bool]) -> bool:
    """True if ``alert`` upgrades an incident already recorded in ``incidents``."""
    return alert.is_upgrade and incident_key(alert) in incidents


class _ParkedEvents:
    """Per-track queues of events waiting for a pending shelf read (park and replay)."""

    def __init__(self, items: ItemTracker, max_wait_s: float) -> None:
        self._items = items
        self._max_wait_s = max_wait_s
        self._queues: dict[int, list[tuple[Event, float]]] = {}  # tid -> [(event, parked t)]

    def should_park(self, event: Event, require_item: bool) -> bool:
        tid = event.track_id
        if tid in self._queues:
            return True  # keep this track's events in order behind the parked one
        return (
            require_item
            and event.type == EventType.CONCEALMENT
            and not self._items.holding(tid)
            and self._items.pending(tid)
        )

    def park(self, event: Event, t: float) -> None:
        self._queues.setdefault(event.track_id, []).append((event, t))

    def release(self, t: float) -> list[tuple[Event, bool | None]]:
        """Events ready to process, each with a holding override (None: ask the tracker).

        A track's queue is released once its read resolved, or when its oldest event
        has waited ``max_wait_s``; then a concealment counts as holding (uncertainty).
        """
        out: list[tuple[Event, bool | None]] = []
        for tid, queue in list(self._queues.items()):
            timed_out = t - queue[0][1] >= self._max_wait_s - 1e-9
            if not timed_out and self._items.pending(tid):
                continue
            del self._queues[tid]
            for event, _ in queue:
                forced = timed_out and event.type == EventType.CONCEALMENT
                out.append((event, True if forced else None))
        return out

    def drop(self, track_ids: Iterable[int]) -> None:
        for tid in track_ids:
            self._queues.pop(tid, None)


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        camera_id: str,
        *,
        estimator: PoseEstimator | None = None,
        notifier: Notifier | None = None,
        dry_run: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        camera = next((c for c in config.cameras if c.id == camera_id), None)
        if camera is None:
            raise ValueError(f"unknown camera id: {camera_id!r}")
        self.config = config
        self.camera = camera
        self.notifier = notifier
        self._estimator = estimator
        self.dry_run = dry_run
        self._clock = clock  # wall clock for periodic retention, injectable for tests
        self.last_t = 0.0  # source time of the last processed frame (the video's duration)

    def run(
        self,
        show: bool = False,
        on_alert: AlertCallback | None = None,
    ) -> None:
        config, camera = self.config, self.camera
        storage = config.storage
        estimator = self._estimator or RtmlibPoseEstimator(config.pose.mode, config.pose.device)
        zone_map = ZoneMap(camera.zones)
        extractor = EventExtractor(zone_map, config.rules)
        rules = RuleEngine(
            camera.id,
            config.rules,
            zone_map.has_kind("checkout") and zone_map.has_kind("exit"),
        )
        tracker = PersonTracker(max_gap_s=config.rules.tracker_max_gap_s)
        items = ItemTracker(zone_map, config.rules) if config.rules.item_detection else None
        parked = (
            _ParkedEvents(items, config.rules.item_settle_s + 1.0) if items is not None else None
        )
        require_item = config.rules.require_item_for_concealment

        def apply(event: Event, holding: bool | None = None) -> Alert | None:
            """Run one event through the rules (``holding`` None: ask the item tracker)."""
            if items is not None:
                if event.type == EventType.CHECKOUT_VISIT:
                    items.clear(event.track_id)
                if holding is None:
                    holding = items.holding(event.track_id)
            else:
                holding = True
            if event.type == EventType.CONCEALMENT and require_item and not holding:
                log.info(
                    "concealment suppressed (no held item) track=%d t=%.1f",
                    event.track_id,
                    event.t,
                )
            return rules.process(event, holding=holding)

        pre_s, post_s = storage.clip_pre_s, storage.clip_post_s

        source: FrameSource | None = None
        store: AlertStore | None = None
        recorder: ClipRecorder | None = None
        last_alert_t: dict[int, float] = {}  # for the skeleton highlight
        incidents: dict[IncidentKey, int | bool] = {}
        last_purge = self._clock()
        self.last_t = 0.0
        try:
            if not self.dry_run:
                store = AlertStore(Path(storage.db_path))
            source = open_source(camera.source)
            if not self.dry_run:
                recorder = ClipRecorder(
                    Path(storage.clips_dir), pre_s, post_s, lambda: self._fps(source)
                )
            for frame in source:
                self.last_t = frame.t
                poses = estimator.estimate(frame.image)
                tracked = [p for p in poses if trackable(p, config.rules.kp_min_score)]
                people = tracker.update(tracked, frame.t)
                alerts: list[Alert] = []
                ready: list[tuple[Event, bool | None]] = []
                if items is not None and parked is not None:
                    # Raw frame: the item check must not see blur or overlays. Every
                    # detected pose (tracked or not) can hide a shelf spot.
                    boxes = [p.bbox for p in poses]
                    ready += [(e, None) for e in items.update(frame.image, people, frame.t, boxes)]
                    ready += parked.release(frame.t)  # replays before this frame's events
                for event in extractor.update(people, frame.t):
                    if parked is not None and parked.should_park(event, require_item):
                        parked.park(event, frame.t)
                    else:
                        ready.append((event, None))
                for event, holding in ready:
                    alert = apply(event, holding)
                    if alert is not None:
                        alerts.append(alert)
                dropped = rules.expire(frame.t, {p.track_id for p in people})
                if items is not None and parked is not None:
                    items.drop(dropped)
                    parked.drop(dropped)
                for tid in dropped:
                    last_alert_t.pop(tid, None)
                    for key in [k for k in incidents if k[0] == tid]:
                        del incidents[key]

                annotated = frame.image
                if storage.blur_faces:
                    # Blur every detected person, even partial or unconfirmed ones and the
                    # pre-roll, so no face leaks into clips or snapshots.
                    annotated = blur_faces(annotated, poses)
                annotated = draw_zones(annotated, zone_map)
                highlight = {t for t, at in last_alert_t.items() if frame.t - at <= post_s}
                highlight |= {a.track_id for a in alerts}
                holders = items.holders() if items is not None else frozenset()
                annotated = draw_skeleton(annotated, people, frozenset(highlight), holders)
                if items is not None and config.rules.item_debug_overlay:
                    annotated = draw_item_spots(
                        annotated, [sp for p in people for sp in items.spots(p.track_id)]
                    )

                if recorder is not None:
                    try:
                        recorder.on_frame(frame, annotated)
                    except (RuntimeError, OSError):
                        log.exception("clip write failed")

                for alert in alerts:
                    last_alert_t[alert.track_id] = alert.t
                    if store is not None and recorder is not None:
                        self._handle_alert(alert, store, recorder, incidents, on_alert, annotated)
                    else:
                        self._handle_alert_dry(alert, incidents, on_alert)

                if store is not None:
                    now = self._clock()
                    if now - last_purge >= storage.purge_interval_s:
                        last_purge = now
                        self._purge(store)

                if show:
                    cv2.imshow(f"securita - {camera.id}", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            try:
                if recorder is not None:
                    recorder.flush()
            finally:
                try:
                    if store is not None:
                        store.close()
                finally:
                    if source is not None:
                        source.close()
                    if show:
                        cv2.destroyAllWindows()
                    self._close_notifier()

    def _purge(self, store: AlertStore) -> None:
        storage = self.config.storage
        try:
            n = store.purge_older_than(storage.retention_days, clips_dir=Path(storage.clips_dir))
            if n:
                log.info("retention: purged %d alert(s)", n)
        except Exception:
            log.exception("periodic purge failed")

    def _close_notifier(self) -> None:
        close = getattr(self.notifier, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                log.exception("notifier close failed")

    @staticmethod
    def _fps(source: FrameSource | None) -> float:
        return source.measured_fps if source is not None else 0.0

    def _upgrade_clip(
        self, alert: Alert, alert_id: int, store: AlertStore, recorder: ClipRecorder
    ) -> Path | None:
        """Extend the incident's clip if still open, else record a second clip."""
        record = store.get(alert_id)
        if record is not None and record.clip_path:
            main = Path(record.clip_path)
            if recorder.extend(main, alert.t + self.config.storage.clip_post_s):
                return main
        try:
            clip_path = recorder.start(alert)
        except (RuntimeError, OSError):
            log.exception("could not start upgrade clip")
            return None
        try:
            store.set_upgrade_clip(alert_id, str(clip_path))
        except Exception:
            log.exception("could not store upgrade clip")
        return clip_path

    def _handle_alert(
        self,
        alert: Alert,
        store: AlertStore,
        recorder: ClipRecorder,
        incidents: dict[IncidentKey, int | bool],
        on_alert: AlertCallback | None,
        snapshot: np.ndarray | None = None,
    ) -> None:
        """Store/clip the alert, then notify. ``snapshot`` must be the face-blurred frame."""
        is_upgrade = is_incident_upgrade(alert, incidents)
        clip_path: Path | None
        if is_upgrade:
            alert_id = int(incidents[incident_key(alert)])
            try:
                store.upgrade(alert_id, alert)
            except Exception:
                log.exception("could not upgrade alert")
            clip_path = self._upgrade_clip(alert, alert_id, store, recorder)
        else:
            try:
                clip_path = recorder.start(alert)
            except (RuntimeError, OSError):
                log.exception("could not start alert clip")
                clip_path = None
            try:
                incidents[incident_key(alert)] = store.add(
                    alert, str(clip_path) if clip_path is not None else ""
                )
            except Exception:
                log.exception("could not store alert")
        if on_alert is not None:
            try:
                on_alert(alert, clip_path, is_upgrade)
            except Exception:
                log.exception("on_alert callback failed")
        if self.notifier is not None:
            try:
                self.notifier.send(alert, clip_path, snapshot)
            except Exception:
                log.exception("notifier failed")

    def _handle_alert_dry(
        self,
        alert: Alert,
        incidents: dict[IncidentKey, int | bool],
        on_alert: AlertCallback | None,
    ) -> None:
        """Dry run: no store or clips; the same episode-based incident decision."""
        is_upgrade = is_incident_upgrade(alert, incidents)
        if not is_upgrade:
            incidents[incident_key(alert)] = True
        if on_alert is not None:
            try:
                on_alert(alert, None, is_upgrade)
            except Exception:
                log.exception("on_alert callback failed")
