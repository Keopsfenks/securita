"""SQLite persistence for alerts, with feedback and retention.

Clip paths are stored absolute (resolved at write). An incident has its main clip and,
when its HIGH upgrade came after that clip had closed, a second ``upgrade_clip_path``.
"""

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from securita.types import Alert, AlertLevel

log = logging.getLogger(__name__)

Feedback = Literal["true_positive", "false_positive"]
_FEEDBACK_VALUES = ("true_positive", "false_positive")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    t REAL NOT NULL,
    t_wall TEXT NOT NULL,
    level TEXT NOT NULL,
    score REAL NOT NULL,
    reasons TEXT NOT NULL,
    clip_path TEXT NOT NULL,
    feedback TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_cam_track ON alerts (camera_id, track_id, t);
CREATE INDEX IF NOT EXISTS idx_alerts_wall ON alerts (t_wall, id);
"""

_LEVEL_RANK = {AlertLevel.MEDIUM: 1, AlertLevel.HIGH: 2}
_COLUMNS = (
    "id, camera_id, track_id, t, t_wall, level, score, reasons, clip_path, feedback,"
    " upgrade_clip_path"
)
CLIP_SUFFIXES = (".mp4", ".webm")


@dataclass(frozen=True)
class AlertRecord:
    id: int
    camera_id: str
    track_id: int
    t: float  # source seconds
    t_wall: datetime  # UTC-aware
    level: AlertLevel
    score: float
    reasons: list[str]
    clip_path: str
    feedback: str | None
    upgrade_clip_path: str | None = None


def _to_record(row: sqlite3.Row) -> AlertRecord:
    return AlertRecord(
        id=row["id"],
        camera_id=row["camera_id"],
        track_id=row["track_id"],
        t=row["t"],
        t_wall=datetime.fromisoformat(row["t_wall"]),
        level=AlertLevel(row["level"]),
        score=row["score"],
        reasons=json.loads(row["reasons"]),
        clip_path=row["clip_path"],
        feedback=row["feedback"],
        upgrade_clip_path=row["upgrade_clip_path"],
    )


def _abs(clip_path: str) -> str:
    """Absolute form of a clip path; the empty string means "no clip" and is kept."""
    return str(Path(clip_path).resolve()) if clip_path else ""


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    return now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)


def _delete_clip(clip_path: str | None) -> None:
    """Best-effort delete of one clip file; empty paths are skipped, errors logged."""
    if not clip_path:
        return
    try:
        Path(clip_path).unlink(missing_ok=True)
    except OSError as exc:
        log.warning("could not delete clip %s: %s", clip_path, exc)


class AlertStore:
    def __init__(self, db_path: Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(alerts)")}
        if "upgrade_clip_path" not in columns:  # databases created before this column
            self._conn.execute("ALTER TABLE alerts ADD COLUMN upgrade_clip_path TEXT")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def add(self, alert: Alert, clip_path: str, now: datetime | None = None) -> int:
        cur = self._conn.execute(
            "INSERT INTO alerts (camera_id, track_id, t, t_wall, level, score, reasons, clip_path)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                alert.camera_id,
                alert.track_id,
                alert.t,
                _utc(now).isoformat(),
                alert.level.value,
                alert.score,
                json.dumps([str(r) for r in alert.reasons]),
                _abs(str(clip_path)),
            ),
        )
        self._conn.commit()
        assert cur.lastrowid is not None
        return cur.lastrowid

    def get(self, alert_id: int) -> AlertRecord | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM alerts WHERE id = ?", (alert_id,)
        ).fetchone()
        return _to_record(row) if row is not None else None

    def list(self, limit: int = 50, offset: int = 0) -> list[AlertRecord]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM alerts ORDER BY t_wall DESC, id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_to_record(r) for r in rows]

    def set_feedback(self, alert_id: int, feedback: Feedback) -> None:
        if feedback not in _FEEDBACK_VALUES:
            raise ValueError(f"invalid feedback: {feedback!r}")
        cur = self._conn.execute(
            "UPDATE alerts SET feedback = ? WHERE id = ?", (feedback, alert_id)
        )
        self._conn.commit()
        if cur.rowcount == 0:
            raise KeyError(alert_id)

    def upgrade(self, alert_id: int, alert: Alert) -> None:
        """Raise row ``alert_id`` to ``alert``'s level/score/reasons; never downgrades.

        The row is updated only for a higher level, or the same level with a higher score.
        Its time and clip stay those of the incident's first alert. Unknown ids are ignored.
        """
        row = self._conn.execute(
            "SELECT level, score FROM alerts WHERE id = ?", (alert_id,)
        ).fetchone()
        if row is None:
            return
        old_rank = _LEVEL_RANK[AlertLevel(row["level"])]
        new_rank = _LEVEL_RANK[alert.level]
        if new_rank > old_rank or (new_rank == old_rank and alert.score > row["score"]):
            self._conn.execute(
                "UPDATE alerts SET level = ?, score = ?, reasons = ? WHERE id = ?",
                (
                    alert.level.value,
                    alert.score,
                    json.dumps([str(r) for r in alert.reasons]),
                    alert_id,
                ),
            )
            self._conn.commit()

    def set_upgrade_clip(self, alert_id: int, clip_path: str) -> None:
        """Attach the second clip recorded for an incident's late upgrade."""
        self._conn.execute(
            "UPDATE alerts SET upgrade_clip_path = ? WHERE id = ?", (_abs(clip_path), alert_id)
        )
        self._conn.commit()

    def purge_older_than(
        self, days: float, now: datetime | None = None, clips_dir: Path | None = None
    ) -> int:
        """Delete rows (and their clip files) with t_wall older than ``days``.

        Rows are always deleted; a clip that cannot be removed is logged and skipped.
        With ``clips_dir``, clip files (.mp4/.webm) there older than the cutoff that no row
        references are removed too (orphans of a failed insert). Returns the rows deleted.
        """
        cutoff_dt = _utc(now) - timedelta(days=days)
        cutoff = cutoff_dt.isoformat()
        rows = self._conn.execute(
            "SELECT id, clip_path, upgrade_clip_path FROM alerts WHERE t_wall < ?", (cutoff,)
        ).fetchall()
        for row in rows:
            _delete_clip(row["clip_path"])
            _delete_clip(row["upgrade_clip_path"])
        self._conn.executemany("DELETE FROM alerts WHERE id = ?", [(r["id"],) for r in rows])
        self._conn.commit()
        if clips_dir is not None:
            self._sweep_orphans(Path(clips_dir), cutoff_dt.timestamp())
        return len(rows)

    def _sweep_orphans(self, clips_dir: Path, cutoff_ts: float) -> None:
        if not clips_dir.is_dir():
            return
        referenced: set[str] = set()
        for row in self._conn.execute("SELECT clip_path, upgrade_clip_path FROM alerts"):
            referenced.update(_abs(p) for p in (row[0], row[1]) if p)
        for path in clips_dir.iterdir():
            if path.suffix.lower() not in CLIP_SUFFIXES or not path.is_file():
                continue
            try:
                if path.stat().st_mtime >= cutoff_ts or str(path.resolve()) in referenced:
                    continue
            except OSError:
                continue
            _delete_clip(str(path))
