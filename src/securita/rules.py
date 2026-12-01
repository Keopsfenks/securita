"""Rule engine: scores per-track event sequences and emits alerts.

The score is a sum of component flags (each counts at most once per track), not a
running accumulator. Pure logic, no I/O.
"""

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

    def _alert(self, s: _TrackState, event: Event, score: float, level: AlertLevel) -> Alert:
        s.last_alert_t = event.t
        return Alert(
            camera_id=self.camera_id,
            track_id=event.track_id,
            t=event.t,
            level=level,
            score=score,
            reasons=tuple(s.reasons),
        )

    def process(self, event: Event) -> Alert | None:
        if event.type == EventType.SHELF_REACH:
            return None
        state = self._tracks.get(event.track_id)
        if state is not None and event.t - state.last_seen > self.rules.track_ttl_s:
            state = None
        if state is None:
            state = _TrackState(last_seen=event.t)
        self._tracks[event.track_id] = state
        state.last_seen = event.t

        if event.type == EventType.LOITERING:
            state.loitering = True
            state.add_reason(EventType.LOITERING)
            return None

        if event.type == EventType.CHECKOUT_VISIT:
            if state.concealed:
                state.checkout_since_concealment = True
            return None

        if event.type == EventType.CONCEALMENT:
            state.concealed = True
            state.checkout_since_concealment = False
            state.add_reason(EventType.CONCEALMENT)
            score = self._score(state)
            if score < self.rules.alert_threshold:
                return None
            if (
                state.last_alert_t is not None
                and event.t - state.last_alert_t < self.rules.cooldown_s
            ):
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
                return self._alert(state, event, score, AlertLevel.HIGH)
        return None

    def expire(self, t: float) -> None:
        ttl = self.rules.track_ttl_s
        for tid in [k for k, s in self._tracks.items() if t - s.last_seen > ttl]:
            del self._tracks[tid]
