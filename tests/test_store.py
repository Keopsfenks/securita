from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from securita.store import AlertStore
from securita.types import Alert, AlertLevel, EventType

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _alert(
    t: float = 10.0,
    track_id: int = 1,
    level: AlertLevel = AlertLevel.MEDIUM,
    score: float = 0.5,
    reasons: tuple[EventType, ...] = (EventType.CONCEALMENT,),
) -> Alert:
    return Alert("cam", track_id, t, level, score, reasons)


@pytest.fixture
def store(tmp_path: Path):
    with AlertStore(tmp_path / "sub" / "alerts.db") as s:
        yield s


def test_store_roundtrip(store: AlertStore) -> None:
    a = _alert(reasons=(EventType.CONCEALMENT, EventType.LOITERING))
    aid = store.add(a, "clips/x.mp4", now=NOW)
    rec = store.get(aid)
    assert rec is not None
    assert (rec.id, rec.camera_id, rec.track_id, rec.t) == (aid, "cam", 1, 10.0)
    assert rec.t_wall == NOW and rec.t_wall.tzinfo is not None
    assert rec.level == AlertLevel.MEDIUM and rec.score == 0.5
    assert rec.reasons == ["concealment", "loitering"]
    assert rec.clip_path == "clips/x.mp4" and rec.feedback is None
    assert store.get(9999) is None


def test_list_newest_first_with_paging(store: AlertStore) -> None:
    ids = [
        store.add(_alert(t=float(i)), f"c{i}.mp4", now=NOW + timedelta(minutes=i)) for i in range(5)
    ]
    assert [r.id for r in store.list()] == ids[::-1]
    assert [r.id for r in store.list(limit=2, offset=1)] == [ids[3], ids[2]]


def test_feedback_persists(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    with AlertStore(db) as s:
        aid = s.add(_alert(), "c.mp4", now=NOW)
        s.set_feedback(aid, "false_positive")
        with pytest.raises(ValueError):
            s.set_feedback(aid, "nope")  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            s.set_feedback(999, "true_positive")
    with AlertStore(db) as s:
        rec = s.get(aid)
        assert rec is not None and rec.feedback == "false_positive"


def test_purge_removes_rows_and_files(store: AlertStore, tmp_path: Path) -> None:
    old_clip = tmp_path / "old.mp4"
    new_clip = tmp_path / "new.mp4"
    old_clip.write_bytes(b"x")
    new_clip.write_bytes(b"x")
    old = store.add(_alert(), str(old_clip), now=NOW - timedelta(days=8))
    gone = store.add(_alert(t=20.0), str(tmp_path / "missing.mp4"), now=NOW - timedelta(days=9))
    new = store.add(_alert(t=30.0), str(new_clip), now=NOW - timedelta(days=1))
    assert store.purge_older_than(7, now=NOW) == 2
    assert store.get(old) is None and store.get(gone) is None
    assert store.get(new) is not None
    assert not old_clip.exists() and new_clip.exists()


def test_upgrade_updates_existing_row(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0), "c.mp4", now=NOW)
    up = _alert(
        t=14.0, level=AlertLevel.HIGH, score=1.0, reasons=(EventType.CONCEALMENT, EventType.EXIT)
    )
    assert store.upgrade_recent(up, window_s=10.0, now=NOW) == aid
    rec = store.get(aid)
    assert rec is not None
    assert rec.level == AlertLevel.HIGH and rec.score == 1.0
    assert rec.reasons == ["concealment", "exit"]
    assert len(store.list()) == 1


def test_upgrade_no_match(store: AlertStore) -> None:
    store.add(_alert(t=10.0), "c.mp4", now=NOW)
    high = _alert(t=14.0, level=AlertLevel.HIGH, score=1.0)
    assert (
        store.upgrade_recent(_alert(t=25.0, level=AlertLevel.HIGH), 10.0, now=NOW) is None
    )  # too late
    assert store.upgrade_recent(_alert(t=14.0, track_id=2), 10.0, now=NOW) is None  # other track
    other_cam = Alert("cam2", 1, 14.0, AlertLevel.HIGH, 1.0, ())
    assert store.upgrade_recent(other_cam, 10.0, now=NOW) is None
    assert store.upgrade_recent(_alert(t=5.0), 10.0, now=NOW) is None  # alert before source row
    assert store.upgrade_recent(high, 10.0, now=NOW) is not None


def test_upgrade_ignores_old_wall_time_row(store: AlertStore) -> None:
    store.add(_alert(t=100.0), "old.mp4", now=NOW - timedelta(days=1))
    new = _alert(t=105.0, level=AlertLevel.HIGH, score=1.0)
    assert store.upgrade_recent(new, 10.0, now=NOW) is None
    assert store.list()[0].level == AlertLevel.MEDIUM


def test_upgrade_never_downgrades(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0, level=AlertLevel.HIGH, score=1.0), "c.mp4", now=NOW)
    low = _alert(t=12.0, level=AlertLevel.MEDIUM, score=0.5, reasons=(EventType.LOITERING,))
    assert store.upgrade_recent(low, 10.0, now=NOW) == aid
    rec = store.get(aid)
    assert rec is not None
    assert rec.level == AlertLevel.HIGH and rec.score == 1.0 and rec.reasons == ["concealment"]


def test_upgrade_equal_level_needs_higher_score(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0, score=0.7), "c.mp4", now=NOW)
    assert store.upgrade_recent(_alert(t=11.0, score=0.5), 10.0, now=NOW) == aid
    rec = store.get(aid)
    assert rec is not None and rec.score == 0.7
    assert store.upgrade_recent(_alert(t=12.0, score=0.8), 10.0, now=NOW) == aid
    rec = store.get(aid)
    assert rec is not None and rec.score == 0.8


def test_purge_skips_empty_clip_path(store: AlertStore) -> None:
    aid = store.add(_alert(), "", now=NOW - timedelta(days=8))
    assert store.purge_older_than(7, now=NOW) == 1
    assert store.get(aid) is None


def test_purge_undeletable_clip_still_deletes_row(
    store: AlertStore, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker.mp4"
    blocker.mkdir()  # a directory at the clip path: unlink raises on every OS
    aid = store.add(_alert(), str(blocker), now=NOW - timedelta(days=8))
    with caplog.at_level("WARNING"):
        assert store.purge_older_than(7, now=NOW) == 1
    assert store.get(aid) is None
    assert any("could not delete clip" in r.message for r in caplog.records)
