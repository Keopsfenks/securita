"""SQLite persistence for alerts, with feedback and retention."""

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
_COLUMNS = "id, camera_id, track_id, t, t_wall, level, score, reasons, clip_path, feedback"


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
    )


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
                str(clip_path),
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

    def upgrade_recent(
        self, alert: Alert, window_s: float, now: datetime | None = None
    ) -> int | None:
        """Find the row for the same camera+track within ``window_s`` before ``alert.t``
        (source time) that was also added within ``window_s`` of wall-clock ``now``.

        Returns its id (the same incident, so no new clip is needed) or None. The row is
        updated only if the alert is an upgrade: higher level, or equal level and higher score.
        """
        wall_cutoff = (_utc(now) - timedelta(seconds=window_s)).isoformat()
        row = self._conn.execute(
            "SELECT id, level, score FROM alerts WHERE camera_id = ? AND track_id = ?"
            " AND t <= ? AND t >= ? AND t_wall >= ? ORDER BY t DESC, id DESC LIMIT 1",
            (alert.camera_id, alert.track_id, alert.t, alert.t - window_s, wall_cutoff),
        ).fetchone()
        if row is None:
            return None
        old_rank = _LEVEL_RANK[AlertLevel(row["level"])]
        new_rank = _LEVEL_RANK[alert.level]
        if new_rank > old_rank or (new_rank == old_rank and alert.score > row["score"]):
            self._conn.execute(
                "UPDATE alerts SET level = ?, score = ?, reasons = ? WHERE id = ?",
                (
                    alert.level.value,
                    alert.score,
                    json.dumps([str(r) for r in alert.reasons]),
                    row["id"],
                ),
            )
            self._conn.commit()
        return int(row["id"])

    def purge_older_than(self, days: float, now: datetime | None = None) -> int:
        """Delete rows (and their clip files) with t_wall older than ``days``."""
        cutoff = (_utc(now) - timedelta(days=days)).isoformat()
        rows = self._conn.execute(
            "SELECT id, clip_path FROM alerts WHERE t_wall < ?", (cutoff,)
        ).fetchall()
        for row in rows:
            _delete_clip(row["clip_path"])
        self._conn.executemany("DELETE FROM alerts WHERE id = ?", [(r["id"],) for r in rows])
        self._conn.commit()
        return len(rows)
