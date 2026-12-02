"""Rule engine: scores per-track event sequences and emits alerts.

The score is a sum of component flags (each counts at most once per track), not a
running accumulator. Pure logic, no I/O.

An episode runs from a CONCEALMENT until a counted EXIT or a CHECKOUT_VISIT; a
CONCEALMENT after that starts a fresh episode (``Alert.episode`` counts them per track),
but never within ``cooldown_s`` of the track's last alert. Any emitted alert, including
a HIGH upgrade, restarts the per-track cooldown. The cooldown is exclusive: an alert is
allowed at exactly ``cooldown_s`` after the previous one. The HIGH emitted on EXIT for an
episode that already alerted has ``is_upgrade=True``: it belongs to the same incident.

Track state lives while the track is live: the pipeline calls ``expire(t, live_ids)``
every frame, which refreshes live tracks and drops (and returns) those unseen for
``track_ttl_s``.
"""

from collections.abc import Collection
from dataclasses import dataclass, field

from securita.config import RuleConfig
from securita.types import Alert, AlertLevel, Event, EventType


@dataclass
class _TrackState:
    last_seen: float
    concealed: bool = False
    checkout_since_concealment: bool = False
    exit_flag: bool = False
    loitering: bool = False
    last_alert_t: float | None = None
    episode: int = 0  # 0 until the first CONCEALMENT
    episode_alerted: bool = False
    took_item: bool = False
    reasons: list[EventType] = field(default_factory=list)

    def add_reason(self, reason: EventType) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)


class RuleEngine:
    def __init__(self, camera_id: str, rules: RuleConfig, has_checkout_and_exit: bool) -> None:
        self.camera_id = camera_id
        self.rules = rules
        self.has_checkout_and_exit = has_checkout_and_exit
        self._tracks: dict[int, _TrackState] = {}

    def _score(self, s: _TrackState) -> float:
        r = self.rules
        total = (
            (r.score_concealment if s.concealed else 0.0)
            + (r.score_exit_without_checkout if s.exit_flag else 0.0)
            + (r.score_loitering if s.loitering else 0.0)
        )
        return round(total, 2)

    def _in_cooldown(self, s: _TrackState, t: float) -> bool:
        return s.last_alert_t is not None and t - s.last_alert_t < self.rules.cooldown_s

    def _alert(
        self,
        s: _TrackState,
        event: Event,
        score: float,
        level: AlertLevel,
        is_upgrade: bool = False,
    ) -> Alert:
        s.last_alert_t = event.t
        s.episode_alerted = True
        return Alert(
            camera_id=self.camera_id,
            track_id=event.track_id,
            t=event.t,
            level=level,
            score=score,
            reasons=tuple(s.reasons),
            episode=s.episode,
            is_upgrade=is_upgrade,
        )

    def process(self, event: Event, holding: bool = True) -> Alert | None:
        if event.type == EventType.SHELF_REACH:
            return None
        if (
            event.type == EventType.CONCEALMENT
            and self.rules.require_item_for_concealment
            and not holding
        ):
            return None  # nothing held: no state change at all
        state = self._tracks.get(event.track_id)
        if state is None:
            state = _TrackState(last_seen=event.t)
        self._tracks[event.track_id] = state
        state.last_seen = event.t

        if event.type == EventType.LOITERING:
            state.loitering = True
            state.add_reason(EventType.LOITERING)
            return None

        if event.type == EventType.TAKE:
            state.took_item = True
            state.add_reason(EventType.TAKE)
            return None

        if event.type == EventType.PUT_BACK:
            if state.concealed and not state.exit_flag:
                state.checkout_since_concealment = True
            if not holding:
                state.took_item = False
            return None

        if event.type == EventType.CHECKOUT_VISIT:
            if state.concealed:
                state.checkout_since_concealment = True
            return None

        if event.type == EventType.CONCEALMENT:
            if state.concealed and (state.exit_flag or state.checkout_since_concealment):
                if self._in_cooldown(state, event.t):
                    return None  # too soon after the last alert to open a new episode
                state.exit_flag = False
                state.reasons = [EventType.LOITERING] if state.loitering else []
                if state.took_item and holding:
                    state.reasons.append(EventType.TAKE)
                state.concealed = False
            if not state.concealed:
                state.episode += 1
                state.episode_alerted = False
            state.concealed = True
            state.checkout_since_concealment = False
            state.add_reason(EventType.CONCEALMENT)
            score = self._score(state)
            if score < self.rules.alert_threshold:
                return None
            if self._in_cooldown(state, event.t):
                return None
            level = AlertLevel.HIGH if score >= self.rules.high_threshold else AlertLevel.MEDIUM
            return self._alert(state, event, score, level)

        if event.type == EventType.EXIT:
            if (
                not self.has_checkout_and_exit
                or not state.concealed
                or state.checkout_since_concealment
                or state.exit_flag
            ):
                return None
            state.exit_flag = True
            state.add_reason(EventType.EXIT)
            score = self._score(state)
            if score >= self.rules.high_threshold:
                return self._alert(
                    state, event, score, AlertLevel.HIGH, is_upgrade=state.episode_alerted
                )
        return None

    def expire(self, t: float, live_track_ids: Collection[int]) -> set[int]:
        """Refresh live tracks, drop those unseen for ``track_ttl_s``; return dropped ids."""
        ttl = self.rules.track_ttl_s
        dropped: set[int] = set()
        for tid, st in list(self._tracks.items()):
            if tid in live_track_ids:
                st.last_seen = t
            elif t - st.last_seen > ttl:
                del self._tracks[tid]
                dropped.add(tid)
        return dropped
