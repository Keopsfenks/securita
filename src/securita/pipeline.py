"""Per-camera pipeline: source -> pose -> tracking -> events -> rules -> clips/store."""

import logging
from collections.abc import Callable
from pathlib import Path

import cv2

from securita.clips import ClipRecorder
from securita.config import AppConfig
from securita.events import EventExtractor
from securita.notify import Notifier
from securita.overlay import draw_skeleton, draw_zones
from securita.pose import PoseEstimator, RtmlibPoseEstimator
from securita.privacy import blur_faces
from securita.rules import RuleEngine
from securita.sources import FrameSource, open_source
from securita.store import AlertStore
from securita.tracking import PersonTracker
from securita.types import Alert
from securita.zones import ZoneMap

log = logging.getLogger(__name__)

TRACKER_FRAME_RATE = 15


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        camera_id: str,
        *,
        estimator: PoseEstimator | None = None,
        notifier: Notifier | None = None,
    ) -> None:
        camera = next((c for c in config.cameras if c.id == camera_id), None)
        if camera is None:
            raise ValueError(f"unknown camera id: {camera_id!r}")
        self.config = config
        self.camera = camera
        self.notifier = notifier
        self._estimator = estimator

    def run(
        self,
        show: bool = False,
        on_alert: Callable[[Alert, Path | None], None] | None = None,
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
        tracker = PersonTracker(frame_rate=TRACKER_FRAME_RATE)
        pre_s, post_s = storage.clip_pre_s, storage.clip_post_s

        source: FrameSource | None = None
        store: AlertStore | None = None
        recorder: ClipRecorder | None = None
        last_alert_t: dict[int, float] = {}
        try:
            store = AlertStore(Path(storage.db_path))
            source = open_source(camera.source)
            recorder = ClipRecorder(
                Path(storage.clips_dir), pre_s, post_s, lambda: self._fps(source)
            )
            for frame in source:
                poses = estimator.estimate(frame.image)
                people = tracker.update(poses, frame.t)
                alerts: list[Alert] = []
                for event in extractor.update(people, frame.t):
                    alert = rules.process(event)
                    if alert is not None:
                        alerts.append(alert)
                rules.expire(frame.t, {p.track_id for p in people})

                annotated = frame.image
                if storage.blur_faces:
                    # Blur every raw pose: unconfirmed tracks and pre-roll must not leak faces.
                    annotated = blur_faces(annotated, poses)
                annotated = draw_zones(annotated, zone_map)
                highlight = {t for t, at in last_alert_t.items() if frame.t - at <= post_s}
                highlight |= {a.track_id for a in alerts}
                annotated = draw_skeleton(annotated, people, frozenset(highlight))

                try:
                    recorder.on_frame(frame, annotated)
                except (RuntimeError, OSError):
                    log.exception("clip write failed")

                for alert in alerts:
                    last_alert_t[alert.track_id] = alert.t
                    self._handle_alert(alert, store, recorder, pre_s + post_s, on_alert)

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

    @staticmethod
    def _fps(source: FrameSource | None) -> float:
        return source.measured_fps if source is not None else 0.0

    def _handle_alert(
        self,
        alert: Alert,
        store: AlertStore,
        recorder: ClipRecorder,
        window_s: float,
        on_alert: Callable[[Alert, Path | None], None] | None,
    ) -> None:
        existing_id = store.upgrade_recent(alert, window_s)
        clip_path: Path | None
        if existing_id is not None:
            record = store.get(existing_id)
            clip_path = Path(record.clip_path) if record and record.clip_path else None
        else:
            try:
                clip_path = recorder.start(alert)
            except (RuntimeError, OSError):
                log.exception("could not start alert clip")
                clip_path = None
            try:
                store.add(alert, str(clip_path) if clip_path is not None else "")
            except Exception:
                log.exception("could not store alert")
        if on_alert is not None:
            try:
                on_alert(alert, clip_path)
            except Exception:
                log.exception("on_alert callback failed")
        if self.notifier is not None:
            try:
                self.notifier.send(alert, clip_path)
            except Exception:
                log.exception("notifier failed")
