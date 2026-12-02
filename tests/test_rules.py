from securita.config import RuleConfig
from securita.rules import RuleEngine
from securita.types import Alert, AlertLevel, Event, EventType

C = EventType.CONCEALMENT
X = EventType.EXIT
K = EventType.CHECKOUT_VISIT
L = EventType.LOITERING


def ev(t: float, type_: EventType, track: int = 1) -> Event:
    return Event(track_id=track, type=type_, t=t)


def run(engine: RuleEngine, events: list[Event]) -> list[Alert]:
    out = []
    for e in events:
        a = engine.process(e)
        if a is not None:
            out.append(a)
    return out


def make(has_zones: bool = True) -> RuleEngine:
    return RuleEngine("cam", RuleConfig(), has_zones)


def test_concealment_alone_medium() -> None:
    alerts = run(make(), [ev(1, C)])
    assert len(alerts) == 1
    a = alerts[0]
    assert (a.level, a.score, a.reasons) == (AlertLevel.MEDIUM, 0.5, (C,))
    assert (a.camera_id, a.track_id, a.t) == ("cam", 1, 1)


def test_exit_after_concealment_high() -> None:
    alerts = run(make(), [ev(1, C), ev(2, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.HIGH]
    assert alerts[1].score == 1.0
    assert alerts[1].reasons == (C, X)
    assert alerts[1].track_id == 1


def test_checkout_prevents_high() -> None:
    alerts = run(make(), [ev(1, C), ev(2, K), ev(3, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM]


def test_loitering_alone_no_alert_and_with_concealment() -> None:
    e = make()
    assert run(e, [ev(1, L)]) == []
    alerts = run(e, [ev(2, C)])
    assert len(alerts) == 1
    assert alerts[0].level == AlertLevel.MEDIUM
    assert alerts[0].score == 0.7
    assert alerts[0].reasons == (L, C)


def test_no_zones_exit_never_fires() -> None:
    alerts = run(make(has_zones=False), [ev(1, C), ev(2, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM]


def test_cooldown_blocks_second_concealment() -> None:
    e = make()
    assert len(run(e, [ev(0, C), ev(5, C)])) == 1
    assert len(run(e, [ev(10.5, C)])) == 1


def test_concealment_after_cooldown_new_alert() -> None:
    alerts = run(make(), [ev(0, C), ev(11, C)])
    assert len(alerts) == 2
    assert alerts[1].score == 0.5


def test_duplicate_wrist_concealment_one_alert() -> None:
    assert len(run(make(), [ev(1.0, C), ev(1.1, C)])) == 1


def test_exit_before_concealment_ignored_then_high() -> None:
    alerts = run(make(), [ev(0, X), ev(1, C), ev(2, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.HIGH]


def test_checkout_then_new_concealment_then_exit_high() -> None:
    alerts = run(make(), [ev(0, C), ev(1, K), ev(2, X), ev(20, C), ev(21, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.MEDIUM, AlertLevel.HIGH]


def test_exit_high_emits_during_cooldown_once() -> None:
    alerts = run(make(), [ev(0, C), ev(1, X), ev(2, X), ev(3, C)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.HIGH]


def test_loitering_after_alert_does_not_emit() -> None:
    e = make()
    assert len(run(e, [ev(0, C)])) == 1
    assert run(e, [ev(1, L)]) == []


def test_shelf_reach_ignored() -> None:
    assert run(make(), [ev(1, EventType.SHELF_REACH)]) == []


def test_tracks_independent() -> None:
    alerts = run(make(), [ev(0, C, 1), ev(1, C, 2)])
    assert [a.track_id for a in alerts] == [1, 2]


def test_track_state_expires() -> None:
    e = make()
    run(e, [ev(0, L)])
    e.expire(100.0, [])
    alerts = run(e, [ev(100.0, C)])
    assert alerts[0].score == 0.5
    assert alerts[0].reasons == (C,)


def test_live_track_state_survives_long_browsing() -> None:
    e = make()
    run(e, [ev(0, C)])
    for t in range(1, 20):
        e.expire(float(t), [1])
    alerts = run(e, [ev(20, X)])
    assert [a.level for a in alerts] == [AlertLevel.HIGH]


def test_absent_track_dropped() -> None:
    e = make()
    run(e, [ev(0, C)])
    e.expire(6.0, [])
    assert run(e, [ev(7, X)]) == []


def test_brief_absence_keeps_state() -> None:
    e = make()
    run(e, [ev(0, L)])
    e.expire(2.0, [])
    e.expire(3.0, [1])
    e.expire(7.0, [1])
    assert run(e, [ev(8, C)])[0].score == 0.7


def test_second_episode_after_exit() -> None:
    alerts = run(make(), [ev(0, C), ev(1, X), ev(11, C), ev(12, X)])
    assert [(a.level, a.score, a.reasons) for a in alerts] == [
        (AlertLevel.MEDIUM, 0.5, (C,)),
        (AlertLevel.HIGH, 1.0, (C, X)),
        (AlertLevel.MEDIUM, 0.5, (C,)),
        (AlertLevel.HIGH, 1.0, (C, X)),
    ]


def test_second_episode_after_checkout() -> None:
    alerts = run(make(), [ev(0, C), ev(1, K), ev(11, C), ev(12, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.MEDIUM, AlertLevel.HIGH]
    assert alerts[1].score == 0.5
    assert alerts[1].reasons == (C,)


def test_cooldown_boundary_inclusive_at_exact_cooldown() -> None:
    assert len(run(make(), [ev(0, C), ev(10.0, C)])) == 2
    assert len(run(make(), [ev(0, C), ev(9.99, C)])) == 1


def test_episode_and_is_upgrade_flags() -> None:
    alerts = run(make(), [ev(0, C), ev(1, X), ev(11, C), ev(12, X)])
    assert [(a.episode, a.is_upgrade) for a in alerts] == [
        (1, False),
        (1, True),
        (2, False),
        (2, True),
    ]


def test_exit_high_without_prior_alert_is_not_upgrade() -> None:
    rules = RuleConfig(alert_threshold=0.6)  # concealment alone stays silent
    alerts = run(RuleEngine("cam", rules, True), [ev(0, C), ev(1, X)])
    assert [(a.level, a.episode, a.is_upgrade) for a in alerts] == [(AlertLevel.HIGH, 1, False)]


def test_repeat_concealment_same_episode_is_new_alert_not_upgrade() -> None:
    alerts = run(make(), [ev(0, C), ev(11, C), ev(12, X)])
    assert [(a.level, a.episode, a.is_upgrade) for a in alerts] == [
        (AlertLevel.MEDIUM, 1, False),
        (AlertLevel.MEDIUM, 1, False),
        (AlertLevel.HIGH, 1, True),
    ]


def test_no_new_episode_within_cooldown_of_last_alert() -> None:
    # C0 -> MEDIUM, X1 -> HIGH; a concealment at 3 s must not re-arm EXIT for a second HIGH.
    alerts = run(make(), [ev(0, C), ev(1, X), ev(3, C), ev(4, X)])
    assert [a.level for a in alerts] == [AlertLevel.MEDIUM, AlertLevel.HIGH]
    # After the cooldown a new episode may start again.
    e = make()
    later = run(e, [ev(0, C), ev(1, X), ev(11, C), ev(12, X)])
    assert [a.episode for a in later] == [1, 1, 2, 2]


def test_expire_returns_dropped_ids() -> None:
    e = make()
    run(e, [ev(0, C, 1), ev(0, C, 2)])
    assert e.expire(3.0, [1]) == set()
    assert e.expire(6.0, [1]) == {2}
    assert e.expire(7.0, [1]) == set()


def test_concealment_without_item_no_alert() -> None:
    engine = make()
    assert engine.process(ev(1, C), holding=False) is None
    # no state changed: a later held concealment is episode 1, no cooldown
    a = engine.process(ev(2, C), holding=True)
    assert a is not None and a.episode == 1 and a.reasons == (C,)


def test_take_then_concealment_reasons() -> None:
    engine = make()
    assert engine.process(ev(1, EventType.TAKE), holding=True) is None
    a = engine.process(ev(2, C), holding=True)
    assert a is not None
    assert (a.reasons, a.level, a.score) == ((EventType.TAKE, C), AlertLevel.MEDIUM, 0.5)


def test_take_kept_across_episode_reset_while_holding() -> None:
    engine = make()
    engine.process(ev(1, EventType.TAKE), holding=True)
    engine.process(ev(2, C))
    engine.process(ev(3, X))
    a = engine.process(ev(100, C), holding=True)
    assert a is not None and a.reasons == (EventType.TAKE, C)
    engine.process(ev(101, X))
    b = engine.process(ev(300, C), holding=False)
    assert b is None


def test_put_back_cancels_exit_high() -> None:
    engine = make()
    assert engine.process(ev(1, EventType.TAKE)) is None
    assert engine.process(ev(2, C)) is not None
    assert engine.process(ev(3, EventType.PUT_BACK), holding=False) is None
    assert engine.process(ev(4, X)) is None


def test_require_item_off_ignores_holding() -> None:
    rules = RuleConfig(require_item_for_concealment=False)
    engine = RuleEngine("cam", rules, True)
    a = engine.process(ev(1, C), holding=False)
    assert a is not None and a.level == AlertLevel.MEDIUM
