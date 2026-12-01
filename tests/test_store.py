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
    assert rec.clip_path == str(Path("clips/x.mp4").resolve()) and rec.feedback is None
    assert rec.upgrade_clip_path is None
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


def test_upgrade_updates_row_by_id(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0), "c.mp4", now=NOW)
    other = store.add(_alert(t=10.0, track_id=2), "d.mp4", now=NOW)
    up = _alert(
        t=14.0, level=AlertLevel.HIGH, score=1.0, reasons=(EventType.CONCEALMENT, EventType.EXIT)
    )
    store.upgrade(aid, up)
    rec = store.get(aid)
    assert rec is not None
    assert rec.level == AlertLevel.HIGH and rec.score == 1.0
    assert rec.reasons == ["concealment", "exit"]
    assert rec.t == 10.0  # the incident keeps its start time
    untouched = store.get(other)
    assert untouched is not None and untouched.level == AlertLevel.MEDIUM
    assert len(store.list()) == 2
    store.upgrade(9999, up)  # unknown id: no-op


def test_upgrade_never_downgrades(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0, level=AlertLevel.HIGH, score=1.0), "c.mp4", now=NOW)
    low = _alert(t=12.0, level=AlertLevel.MEDIUM, score=0.5, reasons=(EventType.LOITERING,))
    store.upgrade(aid, low)
    rec = store.get(aid)
    assert rec is not None
    assert rec.level == AlertLevel.HIGH and rec.score == 1.0 and rec.reasons == ["concealment"]


def test_upgrade_equal_level_needs_higher_score(store: AlertStore) -> None:
    aid = store.add(_alert(t=10.0, score=0.7), "c.mp4", now=NOW)
    store.upgrade(aid, _alert(t=11.0, score=0.5))
    rec = store.get(aid)
    assert rec is not None and rec.score == 0.7
    store.upgrade(aid, _alert(t=12.0, score=0.8))
    rec = store.get(aid)
    assert rec is not None and rec.score == 0.8


def test_upgrade_clip_path_roundtrip_and_purge(store: AlertStore, tmp_path: Path) -> None:
    main, extra = tmp_path / "m.mp4", tmp_path / "u.webm"
    main.write_bytes(b"x")
    extra.write_bytes(b"x")
    aid = store.add(_alert(), str(main), now=NOW - timedelta(days=8))
    rec = store.get(aid)
    assert rec is not None and rec.upgrade_clip_path is None
    store.set_upgrade_clip(aid, str(extra))
    rec = store.get(aid)
    assert rec is not None and rec.upgrade_clip_path == str(extra.resolve())
    assert store.purge_older_than(7, now=NOW) == 1
    assert not main.exists() and not extra.exists()


def test_existing_db_without_upgrade_column_is_migrated(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id TEXT NOT NULL,"
        " track_id INTEGER NOT NULL, t REAL NOT NULL, t_wall TEXT NOT NULL, level TEXT NOT NULL,"
        " score REAL NOT NULL, reasons TEXT NOT NULL, clip_path TEXT NOT NULL, feedback TEXT);"
        " INSERT INTO alerts (camera_id, track_id, t, t_wall, level, score, reasons, clip_path)"
        " VALUES ('cam', 1, 1.0, '2026-12-01T12:00:00+00:00', 'medium', 0.5, '[]', '');"
    )
    conn.commit()
    conn.close()
    with AlertStore(db) as s:
        (rec,) = s.list()
        assert rec.upgrade_clip_path is None
        s.set_upgrade_clip(rec.id, str(tmp_path / "u.mp4"))
    with AlertStore(db) as s:  # reopening an already-migrated DB is fine
        rec2 = s.get(rec.id)
        assert rec2 is not None and rec2.upgrade_clip_path is not None


def test_clip_paths_stored_absolute(store: AlertStore, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    aid = store.add(_alert(), "clips/x.mp4", now=NOW)
    rec = store.get(aid)
    assert rec is not None and rec.clip_path == str((tmp_path / "clips" / "x.mp4").resolve())
    empty = store.add(_alert(), "", now=NOW)
    rec = store.get(empty)
    assert rec is not None and rec.clip_path == ""


def test_purge_sweeps_old_orphan_clips(store: AlertStore, tmp_path: Path) -> None:
    import os

    clips = tmp_path / "clips"
    clips.mkdir()
    old_ts = (NOW - timedelta(days=8)).timestamp()
    orphan_old = clips / "orphan.mp4"
    orphan_new = clips / "fresh.webm"
    referenced = clips / "kept.mp4"
    other = clips / "notes.txt"
    for f in (orphan_old, orphan_new, referenced, other):
        f.write_bytes(b"x")
    for f in (orphan_old, referenced, other):
        os.utime(f, (old_ts, old_ts))
    store.add(_alert(), str(referenced), now=NOW - timedelta(days=1))
    store.purge_older_than(7, now=NOW, clips_dir=clips)
    assert not orphan_old.exists()
    assert orphan_new.exists() and referenced.exists() and other.exists()
    store.purge_older_than(7, now=NOW, clips_dir=tmp_path / "absent")  # missing dir: no error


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
