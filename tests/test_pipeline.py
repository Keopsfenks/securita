"""End-to-end pipeline and CLI tests with a scripted fake pose estimator.

Videos are tiny (320x180) unless a test inspects face blurring: the scripted poses only
use keypoint coordinates, so the frame size does not matter to the rules.
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from securita import cli
from securita.cli import app
from securita.config import AppConfig, load_config
from securita.notify import TelegramNotifier
from securita.pipeline import Pipeline
from securita.store import AlertStore
from securita.types import Alert, AlertLevel, EventType, PersonPose
from tests.synthetic import make_pose

FPS = 10
L_WRIST = 9
SHELF_WRIST = (250.0, 400.0)
TORSO_WRIST = (640.0, 350.0)
W, H = 320, 180  # small synthetic frames: fast to write, decode and encode
BIG_W, BIG_H = 1280, 720  # face-blur tests need the face box inside the frame

def _zone(name: str, kind: str, x0: int, y0: int, x1: int, y1: int) -> dict:
    return {"name": name, "kind": kind, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


SHELF = _zone("shelf-a", "shelf", 100, 300, 400, 500)
CHECKOUT = _zone("till", "checkout", 0, 650, 100, 720)
EXIT = _zone("door", "exit", 1050, 0, 1280, 720)


class ScriptedEstimator:
    """Reaches into the shelf at ``reach_t`` then touches the torso for 1 s."""

    def __init__(self, reach_t: float) -> None:
        self.reach_t = reach_t
        self.n = 0

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        t = self.n / FPS
        self.n += 1
        r = self.reach_t
        if r - 1e-9 <= t <= r + 0.2 + 1e-9:
            return [make_pose(kp={L_WRIST: SHELF_WRIST})]
        if r + 0.3 - 1e-9 <= t <= r + 1.3 + 1e-9:
            return [make_pose(kp={L_WRIST: TORSO_WRIST})]
        return [make_pose()]


class TheftEstimator:
    """Conceal (alert ~1.3 s), browse ``browse_s`` seconds, then walk right into the exit.

    Walking starts at ``2 + browse_s`` at 250 px/s; the feet enter the exit zone
    (x >= 1050) about 1.7 s later and stay there.
    """

    def __init__(self, browse_s: float) -> None:
        self.walk_start = 2.0 + browse_s
        self.n = 0

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        t = self.n / FPS
        self.n += 1
        if 0.5 - 1e-9 <= t <= 0.7 + 1e-9:
            return [make_pose(kp={L_WRIST: SHELF_WRIST})]
        if 0.8 - 1e-9 <= t <= 1.8 + 1e-9:
            return [make_pose(kp={L_WRIST: TORSO_WRIST})]
        if t < self.walk_start:
            return [make_pose()]
        return [make_pose(offset=(min(500.0, (t - self.walk_start) * 250.0), 0.0))]


def write_video(
    path: Path, seconds: float = 6, size: tuple[int, int] = (W, H), image: np.ndarray | None = None
) -> None:
    w, h = size
    frame = np.zeros((h, w, 3), dtype=np.uint8) if image is None else image
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), float(FPS), (w, h))
    assert writer.isOpened()
    for _ in range(int(round(seconds * FPS))):
        writer.write(frame)
    writer.release()


# Legacy scripted scenes conceal empty-handed on a blank video: they run with item
# detection off so they keep asserting the pre-item-holder behaviour.
NO_ITEMS: dict = {"item_detection": False}


def make_config_dict(
    tmp_path: Path,
    video: Path,
    zones: list[dict] | None = None,
    blur: bool | None = None,
    rules: dict | None = NO_ITEMS,
) -> dict:
    storage: dict = {
        "db_path": str(tmp_path / "db" / "s.db"),
        "clips_dir": str(tmp_path / "clips"),
        "retention_days": 7,
    }
    if blur is not None:  # omitted -> the config default applies
        storage["blur_faces"] = blur
    return {
        "cameras": [
            {"id": "demo", "source": str(video), "zones": zones if zones is not None else [SHELF]}
        ],
        "storage": storage,
        "rules": dict(rules or {}),
    }


def write_config(
    tmp_path: Path,
    video: Path,
    zones: list[dict] | None = None,
    blur: bool | None = None,
    rules: dict | None = NO_ITEMS,
) -> Path:
    path = tmp_path / "config.yaml"
    data = make_config_dict(tmp_path, video, zones, blur, rules)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    video = tmp_path / "in.mp4"
    write_video(video)
    return write_config(tmp_path, video)


def clip_files(config: AppConfig) -> list[Path]:
    d = Path(config.storage.clips_dir)
    return sorted([*d.glob("*.mp4"), *d.glob("*.webm")])


def clip_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_pipeline_end_to_end_with_fake_pose(config_path: Path) -> None:
    config = load_config(config_path)
    seen: list[tuple[Alert, Path | None]] = []
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0)).run(
        on_alert=lambda a, p, up: seen.append((a, p))
    )
    with AlertStore(Path(config.storage.db_path)) as store:
        rows = store.list()
    assert len(rows) == 1
    assert rows[0].camera_id == "demo"
    assert rows[0].reasons == ["concealment"]
    assert rows[0].upgrade_clip_path is None
    files = clip_files(config)
    assert len(files) == 1
    assert Path(rows[0].clip_path) == files[0].resolve()
    assert Path(rows[0].clip_path).is_absolute()
    assert len(seen) == 1 and seen[0][1] == files[0].resolve()
    assert clip_frame_count(files[0]) > 20


def test_pipeline_flushes_on_eof(config_path: Path) -> None:
    config = load_config(config_path)
    Pipeline(config, "demo", estimator=ScriptedEstimator(4.0)).run()
    files = clip_files(config)
    assert len(files) == 1
    # alert ~t=4.8, post window would end at 9.8 but the source ends at 5.9
    assert clip_frame_count(files[0]) > 10


def test_notifier_error_does_not_stop_pipeline(config_path: Path) -> None:
    config = load_config(config_path)

    class Boom:
        def send(self, alert: Alert, clip_path: Path | None, snapshot: np.ndarray | None) -> None:
            raise RuntimeError("telegram down")

    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), notifier=Boom()).run()
    with AlertStore(Path(config.storage.db_path)) as store:
        assert len(store.list()) == 1


class CaptureNotifier:
    def __init__(self) -> None:
        self.snapshots: list[np.ndarray] = []
        self.closed = False

    def send(self, alert: Alert, clip_path: Path | None, snapshot: np.ndarray | None) -> None:
        assert snapshot is not None
        self.snapshots.append(snapshot.copy())

    def close(self) -> None:
        self.closed = True


def _noise() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 256, size=(BIG_H, BIG_W, 3), dtype=np.uint8)


def test_snapshot_is_blurred_annotated_frame_and_notifier_closed(tmp_path: Path) -> None:
    noise = _noise()
    video = tmp_path / "noisy.mp4"
    write_video(video, seconds=2.5, size=(BIG_W, BIG_H), image=noise)
    config = load_config(write_config(tmp_path, video, blur=True))

    notifier = CaptureNotifier()
    Pipeline(config, "demo", estimator=ScriptedEstimator(0.5), notifier=notifier).run()

    assert len(notifier.snapshots) == 1
    snap = notifier.snapshots[0]
    assert snap.shape == (BIG_H, BIG_W, 3)
    # Same face box as test_clip_faces_blurred_from_first_frame; raw noise has std ~74.
    # The snapshot is the annotated frame, so the skeleton overlay keeps some contrast
    # (measured ~25 after blur), hence a looser bound than the pre-roll test's /4.
    face_raw = noise[160:235, 600:680].astype(float)
    face_snap = snap[160:235, 600:680].astype(float)
    assert face_raw.std() > 50
    assert face_snap.std() < face_raw.std() / 2
    assert notifier.closed


def test_clip_faces_blurred_from_first_frame(tmp_path: Path) -> None:
    video = tmp_path / "noisy.mp4"
    write_video(video, seconds=2.5, size=(BIG_W, BIG_H), image=_noise())
    cap = cv2.VideoCapture(str(video))
    ok, ref = cap.read()
    cap.release()
    assert ok
    config = load_config(write_config(tmp_path, video, blur=True))
    Pipeline(config, "demo", estimator=ScriptedEstimator(0.5)).run()
    clip = clip_files(config)[0]
    cap = cv2.VideoCapture(str(clip))
    ok, first = cap.read()
    cap.release()
    assert ok
    # Face box around (640, 197), side ~107; first clip frame is pre-roll from frame 0.
    face_ref = ref[160:235, 600:680].astype(float)
    face_clip = first[160:235, 600:680].astype(float)
    assert face_ref.std() > 50
    assert face_clip.std() < face_ref.std() / 4


def test_partial_pose_is_blurred_but_not_tracked(tmp_path: Path) -> None:
    """A head-only person (3 face keypoints) is blurred in clips yet never tracked."""
    noise = _noise()
    video = tmp_path / "noisy.mp4"
    write_video(video, seconds=2.5, size=(BIG_W, BIG_H), image=noise)
    config = load_config(write_config(tmp_path, video, blur=True))
    head_scores = np.zeros(17)
    head_scores[:3] = 0.9
    head = make_pose(scores=head_scores, offset=(-400, 0), bbox=np.array([628, 180, 652, 210]))

    class WithHead(ScriptedEstimator):
        def estimate(self, image: np.ndarray) -> list[PersonPose]:
            return [*super().estimate(image), head]

    seen: list[Alert] = []
    Pipeline(config, "demo", estimator=WithHead(0.5)).run(on_alert=lambda a, p, up: seen.append(a))
    assert [a.track_id for a in seen] == [1]  # only the full-body person got a track
    cap = cv2.VideoCapture(str(clip_files(config)[0]))
    ok, first = cap.read()
    cap.release()
    assert ok
    # head pose keypoints around (240, 196); raw noise std ~74.
    assert first[185:205, 228:252].astype(float).std() < noise[185:205, 228:252].std() / 4


def test_unknown_camera_raises(config_path: Path) -> None:
    with pytest.raises(ValueError, match="nope"):
        Pipeline(load_config(config_path), "nope", estimator=ScriptedEstimator(2.0))


def test_cli_run_prints_alert_line(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_make_estimator", lambda config: ScriptedEstimator(2.0))
    result = CliRunner().invoke(app, ["run", "--config", str(config_path), "--camera", "demo"])
    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.output.splitlines() if ln.startswith("[demo]")]
    assert len(lines) == 1
    assert "track #1 MEDIUM 0.50 suspicious behavior — review (CONCEALMENT) -> " in lines[0]
    assert lines[0].endswith((".mp4", ".webm"))


def test_cli_unknown_camera_exits_2(config_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", "--config", str(config_path), "--camera", "zzz"])
    assert result.exit_code == 2
    assert "zzz" in result.output


def test_cli_run_debug_enables_securita_debug_logs(config_path: Path) -> None:
    logger = logging.getLogger("securita")
    before = logger.level
    try:
        args = ["run", "--config", str(config_path), "--camera", "zzz", "--debug"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2
        assert logger.getEffectiveLevel() == logging.DEBUG
    finally:
        logger.setLevel(before)


def _old_alert(track_id: int) -> Alert:
    return Alert("demo", track_id, 1.0, AlertLevel.MEDIUM, 0.5, (EventType.CONCEALMENT,))


def add_old_row(config: AppConfig, track_id: int = 99) -> None:
    with AlertStore(Path(config.storage.db_path)) as store:
        store.add(_old_alert(track_id), "x.mp4", now=datetime.now(UTC) - timedelta(days=30))


def test_cli_purge_prints_count(config_path: Path) -> None:
    config = load_config(config_path)
    add_old_row(config, track_id=1)
    result = CliRunner().invoke(app, ["purge", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "1"


def test_cli_run_purges_at_start(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(config_path)
    add_old_row(config)
    monkeypatch.setattr(cli, "_make_estimator", lambda config: ScriptedEstimator(2.0))
    result = CliRunner().invoke(app, ["run", "--config", str(config_path), "--camera", "demo"])
    assert result.exit_code == 0, result.output
    with AlertStore(Path(config.storage.db_path)) as store:
        assert [r.track_id for r in store.list()] == [1]


class FakeClock:
    """Wall clock that advances ``step`` seconds per call."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_run_purges_periodically(config_path: Path) -> None:
    config = load_config(config_path)
    config.storage.purge_interval_s = 3600.0
    add_old_row(config)
    # The clock never reaches the interval: the old row survives the whole run.
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), clock=FakeClock(0.0)).run()
    with AlertStore(Path(config.storage.db_path)) as store:
        assert 99 in [r.track_id for r in store.list()]
    # 1000 s per frame: purges run every ~4 frames during the run.
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), clock=FakeClock(1000.0)).run()
    with AlertStore(Path(config.storage.db_path)) as store:
        tracks = [r.track_id for r in store.list()]
    assert 99 not in tracks and tracks == [1, 1]


def test_periodic_purge_failure_is_logged_not_raised(
    config_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = load_config(config_path)
    calls: list[float] = []

    def boom(self: AlertStore, days: float, now=None, clips_dir=None) -> int:
        calls.append(days)
        raise RuntimeError("disk")

    monkeypatch.setattr(AlertStore, "purge_older_than", boom)
    with caplog.at_level("ERROR"):
        Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), clock=FakeClock(4000.0)).run()
    assert len(calls) > 10  # every frame, and the run went on
    assert any("periodic purge failed" in r.message for r in caplog.records)
    with AlertStore(Path(config.storage.db_path)) as store:
        assert len(store.list()) == 1


def test_dry_run_never_purges(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(config_path)
    calls: list[float] = []
    monkeypatch.setattr(
        AlertStore, "purge_older_than", lambda self, *a, **k: calls.append(1) or 0
    )
    Pipeline(
        config, "demo", estimator=ScriptedEstimator(2.0), dry_run=True, clock=FakeClock(4000.0)
    ).run()
    assert calls == []


def test_cli_missing_config_exits_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["run", "--config", str(tmp_path / "none.yaml"), "--camera", "demo"]
    )
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "error" in result.output


def test_cli_invalid_yaml_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("cameras: [unclosed", encoding="utf-8")
    result = CliRunner().invoke(app, ["purge", "--config", str(bad)])
    assert result.exit_code == 2
    assert "invalid YAML" in result.output


def test_cli_invalid_config_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("storage: {retention_days: soon}", encoding="utf-8")
    result = CliRunner().invoke(app, ["purge", "--config", str(bad)])
    assert result.exit_code == 2
    assert "invalid config" in result.output


def test_cli_missing_source_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_config(tmp_path, tmp_path / "missing.mp4")
    monkeypatch.setattr(cli, "_make_estimator", lambda config: ScriptedEstimator(2.0))
    result = CliRunner().invoke(app, ["run", "--config", str(path), "--camera", "demo"])
    assert result.exit_code == 2
    assert "missing.mp4" in result.output
    assert "Traceback" not in result.output


def test_on_alert_exception_does_not_stop_pipeline(config_path: Path) -> None:
    config = load_config(config_path)

    def boom(alert: Alert, path: Path | None, is_upgrade: bool) -> None:
        raise RuntimeError("callback")

    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0)).run(on_alert=boom)
    assert len(clip_files(config)) == 1


def test_dry_run_writes_nothing_and_reports_alerts(config_path: Path, tmp_path: Path) -> None:
    config = load_config(config_path)
    seen: list[tuple[Alert, Path | None, bool]] = []
    pipeline = Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), dry_run=True)
    before = set(tmp_path.rglob("*"))
    pipeline.run(on_alert=lambda a, p, up: seen.append((a, p, up)))
    assert set(tmp_path.rglob("*")) == before
    assert not Path(config.storage.db_path).parent.exists()
    assert not Path(config.storage.clips_dir).exists()
    assert len(seen) == 1 and seen[0][1] is None and seen[0][2] is False
    assert pipeline.last_t == pytest.approx(5.9, abs=0.05)


# -- exit path: one incident per rule-engine episode ---------------------------


def _theft_run(
    tmp_path: Path, browse_s: float, dry_run: bool = False
) -> tuple[AppConfig, list[tuple[Alert, Path | None, bool]], list[httpx.Request]]:
    video = tmp_path / "theft.mp4"
    write_video(video, seconds=2 + browse_s + 6)
    config = load_config(write_config(tmp_path, video, [SHELF, CHECKOUT, EXIT]))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    notifier = TelegramNotifier(
        "1:TOKEN", "42", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    seen: list[tuple[Alert, Path | None, bool]] = []
    Pipeline(
        config, "demo", estimator=TheftEstimator(browse_s), notifier=notifier, dry_run=dry_run
    ).run(on_alert=lambda a, p, up: seen.append((a, p, up)))
    return config, seen, requests


def _assert_one_upgraded_incident(
    seen: list[tuple[Alert, Path | None, bool]], requests: list[httpx.Request]
) -> None:
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    assert seen[0][0].episode == seen[1][0].episode
    assert len(requests) == 2  # Telegram: the MEDIUM, then the HIGH upgrade
    assert b"MEDIUM" in requests[0].content and b"HIGH" in requests[1].content


@pytest.mark.parametrize("browse_s", [2.0, 20.0])
def test_conceal_browse_exit_is_one_high_incident(tmp_path: Path, browse_s: float) -> None:
    config, seen, requests = _theft_run(tmp_path, browse_s)
    _assert_one_upgraded_incident(seen, requests)
    with AlertStore(Path(config.storage.db_path)) as store:
        rows = store.list()
    assert len(rows) == 1
    row = rows[0]
    assert row.level == AlertLevel.HIGH and row.score == 1.0
    assert row.reasons == ["concealment", "exit"]
    assert row.t == pytest.approx(seen[0][0].t)
    files = clip_files(config)
    main = Path(row.clip_path)
    if browse_s == 2.0:
        # Exit ~5.7 s while the first clip (until ~6.3 s) is open: it is extended.
        assert row.upgrade_clip_path is None
        assert files == [main]
        assert seen[1][1] == main
        # Unextended it would stop at ~6.3 s (63 frames); extended it runs to the end (10 s).
        assert clip_frame_count(main) > 90
    else:
        # Exit ~23.7 s, long after the first clip closed: a second clip is recorded.
        assert row.upgrade_clip_path is not None
        extra = Path(row.upgrade_clip_path)
        assert sorted(files) == sorted([main, extra])
        assert seen[1][1] == extra
        assert clip_frame_count(extra) > 20


def test_conceal_browse_exit_dry_run_same_decision(tmp_path: Path) -> None:
    _, seen, requests = _theft_run(tmp_path, 20.0, dry_run=True)
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    assert all(p is None for _, p, _ in seen)


def test_eval_theft_video_counts_one_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    write_video(labels / "theft.mp4", seconds=2 + 20 + 6)
    (labels / "theft.json").write_text(
        json.dumps(
            {"video": "theft.mp4", "events": [{"start": 0.5, "end": 1.8, "type": "CONCEALMENT"}]}
        ),
        encoding="utf-8",
    )
    cfg = write_config(tmp_path, tmp_path / "unused.mp4", [SHELF, CHECKOUT, EXIT])
    monkeypatch.setattr(cli, "_make_estimator", lambda config: TheftEstimator(20.0))
    result = CliRunner().invoke(app, ["eval", "--labels", str(labels), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    rows = [
        [c.strip() for c in ln.strip("|").split("|")]
        for ln in result.output.splitlines()
        if ln.startswith("|")
    ]
    theft = dict(zip(rows[0], rows[2], strict=True))
    assert (theft["preds"], theft["TP"], theft["FP"], theft["FN"]) == ("1", "1", "0", "0")


def test_faces_not_blurred_by_default(tmp_path: Path) -> None:
    video = tmp_path / "noisy.mp4"
    write_video(video, seconds=2.5, size=(BIG_W, BIG_H), image=_noise())
    cap = cv2.VideoCapture(str(video))
    ok, ref = cap.read()
    cap.release()
    assert ok
    config = load_config(write_config(tmp_path, video))
    assert config.storage.blur_faces is False
    Pipeline(config, "demo", estimator=ScriptedEstimator(0.5)).run()
    cap = cv2.VideoCapture(str(clip_files(config)[0]))
    ok, first = cap.read()
    cap.release()
    assert ok
    face_ref = ref[160:235, 600:680].astype(float)
    face_clip = first[160:235, 600:680].astype(float)
    assert face_clip.std() > face_ref.std() / 2


# -- item holder: concealment only counts while an item is held ----------------

IW, IH = 640, 480
ITEM_SHELF = _zone("shelf-a", "shelf", 200, 100, 600, 400)
ITEM_ZONES = [ITEM_SHELF, CHECKOUT, EXIT]
SPOT = (400.0, 250.0)
AWAY_BOX = np.array([440.0, 180.0, 640.0, 610.0])  # clear of the spot box (376..425)
REACH_BOX = np.array([380.0, 200.0, 640.0, 610.0])  # covers it; IoU with AWAY_BOX keeps the track


def _shelf_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    small = rng.integers(30, 200, size=(IH // 8, IW // 8), dtype=np.uint8)
    gray = cv2.resize(small, (IW, IH), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _taken_image() -> np.ndarray:
    out = _shelf_image()
    out[230:270, 380:420] = 0  # the item (40x40) is gone from the shelf
    return out


def write_shelf_video(path: Path, seconds: float, taken: list[tuple[float, float]]) -> None:
    """Noisy shelf video; the spot reads 'taken' inside each ``(from, to)`` window."""
    shelf, gone = _shelf_image(), _taken_image()
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), float(FPS), (IW, IH))
    assert writer.isOpened()
    for i in range(int(round(seconds * FPS))):
        t = i / FPS
        writer.write(gone if any(a - 1e-9 <= t < b - 1e-9 for a, b in taken) else shelf)
    writer.release()


class ItemEstimator:
    """Reaches into the shelf at each time in ``reaches``, optionally conceals, then walks out.

    A reach lasts 0.3 s (hand in the shelf, body box over the spot). ``conceal_t`` is the
    start of a 1 s torso touch; ``walk_t`` the start of the walk into the exit zone.
    """

    def __init__(self, reaches: list[float], conceal_t: float | None, walk_t: float) -> None:
        self.reaches = reaches
        self.conceal_t = conceal_t
        self.walk_t = walk_t
        self.n = 0

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        t = self.n / FPS
        self.n += 1
        if any(r - 1e-9 <= t <= r + 0.2 + 1e-9 for r in self.reaches):
            return [make_pose(kp={L_WRIST: SPOT}, bbox=REACH_BOX)]
        c = self.conceal_t
        if c is not None and c - 1e-9 <= t <= c + 1.0 + 1e-9:
            return [make_pose(kp={L_WRIST: TORSO_WRIST}, bbox=AWAY_BOX)]
        if t >= self.walk_t:
            dx = min(500.0, (t - self.walk_t) * 250.0)
            return [make_pose(bbox=AWAY_BOX, offset=(dx, 0.0))]
        return [make_pose(bbox=AWAY_BOX)]


def _item_run(
    tmp_path: Path,
    *,
    reaches: list[float],
    conceal_t: float | None,
    taken: list[tuple[float, float]],
    rules: dict | None = None,
    seconds: float = 9.0,
    blur: bool | None = None,
    notifier: CaptureNotifier | None = None,
    estimator: ItemEstimator | None = None,
    zones: list[dict] | None = None,
) -> tuple[AppConfig, list[tuple[Alert, Path | None, bool]]]:
    video = tmp_path / "shelf.mp4"
    write_shelf_video(video, seconds, taken)
    zones = ITEM_ZONES if zones is None else zones
    config = load_config(write_config(tmp_path, video, zones, blur=blur, rules=rules or {}))
    seen: list[tuple[Alert, Path | None, bool]] = []
    estimator = estimator or ItemEstimator(reaches, conceal_t, 4.0)
    Pipeline(config, "demo", estimator=estimator, notifier=notifier).run(
        on_alert=lambda a, p, up: seen.append((a, p, up))
    )
    return config, seen


def test_take_conceal_exit_is_high_incident(tmp_path: Path) -> None:
    config, seen = _item_run(tmp_path, reaches=[0.5], conceal_t=0.8, taken=[(0.8, 99.0)])
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    with AlertStore(Path(config.storage.db_path)) as store:
        rows = store.list()
    assert len(rows) == 1
    assert rows[0].level == AlertLevel.HIGH
    assert "take" in rows[0].reasons and "concealment" in rows[0].reasons


def test_take_put_back_exit_no_alert(tmp_path: Path) -> None:
    # Taken at the first reach; the second reach restores the shelf, then the walk out.
    _, seen = _item_run(tmp_path, reaches=[0.5, 1.5], conceal_t=None, taken=[(0.8, 1.8)])
    assert seen == []


def test_empty_handed_conceal_no_alert(tmp_path: Path) -> None:
    config, seen = _item_run(tmp_path, reaches=[0.5], conceal_t=0.8, taken=[])
    assert seen == []
    with AlertStore(Path(config.storage.db_path)) as store:
        assert store.list() == []


def test_item_detection_off_matches_previous_behavior(tmp_path: Path) -> None:
    _, seen = _item_run(
        tmp_path, reaches=[0.5], conceal_t=0.8, taken=[], rules={"item_detection": False}
    )
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    assert seen[0][0].reasons == (EventType.CONCEALMENT,)


def test_item_debug_overlay_does_not_change_alerts(tmp_path: Path) -> None:
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[(0.8, 99.0)],
        rules={"item_debug_overlay": True},
    )
    assert [a.level for a, _, _ in seen] == [AlertLevel.MEDIUM, AlertLevel.HIGH]


class FaceAtSpotEstimator(ItemEstimator):
    """Same script, but the face keypoints sit on the shelf spot (so the blur covers it)."""

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        poses = super().estimate(image)
        face = np.array([(400, 250), (392, 242), (408, 242), (384, 250), (416, 250)], float)
        for pose in poses:
            pose.keypoints[:5] = face
        return poses


@pytest.mark.parametrize("blur", [True, False])
def test_take_detected_on_raw_frame_with_face_blur_on(tmp_path: Path, blur: bool) -> None:
    """The face blur covers the spot box; only the raw frame still shows the taken item."""
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[(0.8, 99.0)],
        blur=blur,
        estimator=FaceAtSpotEstimator([0.5], 0.8, 4.0),
    )
    assert [a.level for a, _, _ in seen] == [AlertLevel.MEDIUM, AlertLevel.HIGH]
    assert EventType.TAKE in seen[0][0].reasons


TILL = _zone("till", "checkout", 790, 500, 960, 700)


class TillEstimator:
    """Take at 0.5, walk through the till (~1.5-2.2 s), stop at dx=350, conceal, walk out."""

    def __init__(self) -> None:
        self.n = 0

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        t = self.n / FPS
        self.n += 1
        if 0.5 - 1e-9 <= t <= 0.7 + 1e-9:
            return [make_pose(kp={L_WRIST: SPOT}, bbox=REACH_BOX)]
        if t < 0.9:
            return [make_pose(bbox=AWAY_BOX)]
        dx = min(350.0, (t - 0.9) * 250.0)
        if t >= 3.4:
            dx = min(500.0, 350.0 + (t - 3.4) * 250.0)
        kp = {L_WRIST: TORSO_WRIST} if 2.3 - 1e-9 <= t <= 3.3 + 1e-9 else {}
        return [make_pose(kp=kp, bbox=AWAY_BOX, offset=(dx, 0.0))]


@pytest.mark.parametrize("till", [True, False])
def test_checkout_visit_clears_holding(tmp_path: Path, till: bool) -> None:
    zones = [ITEM_SHELF, EXIT, *([TILL] if till else [])]
    _, seen = _item_run(
        tmp_path,
        reaches=[],
        conceal_t=None,
        taken=[(0.8, 99.0)],
        rules={"checkout_dwell_s": 0.3},
        estimator=TillEstimator(),  # type: ignore[arg-type]
        zones=zones,
    )
    if till:
        assert seen == []  # paid: the later torso touch holds nothing
    else:
        assert [a.level for a, _, _ in seen][:1] == [AlertLevel.MEDIUM]  # still holding


@pytest.mark.parametrize("debug", [True, False])
def test_debug_overlay_draws_spot_boxes(tmp_path: Path, debug: bool) -> None:
    notifier = CaptureNotifier()
    _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[(0.8, 99.0)],
        rules={"item_debug_overlay": debug},
        notifier=notifier,
    )
    snap = notifier.snapshots[0]
    orange = np.all(snap[200:300, 350:450] == (0, 165, 255), axis=2)
    assert orange.any() == debug


# -- a concealment waits for the pending shelf read (park and replay) -----------


class CoveredSpotEstimator(ItemEstimator):
    """Take at 0.5, pocket 0.8-1.8 while the body box keeps covering the spot.

    The shelf is clear before the reach; from the reach on the box covers the spot until
    ``covered_until`` (then moves clear), so the shelf read
    is still pending when the concealment fires (~1.3 s).
    """

    def __init__(self, covered_until: float, walk_t: float = 4.0) -> None:
        super().__init__([0.5], 0.8, walk_t)
        self.covered_until = covered_until

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        t = self.n / FPS
        self.n += 1
        if 0.5 - 1e-9 <= t <= 0.7 + 1e-9:
            return [make_pose(kp={L_WRIST: SPOT}, bbox=REACH_BOX)]
        if t >= self.walk_t:
            dx = min(500.0, (t - self.walk_t) * 250.0)
            return [make_pose(bbox=AWAY_BOX, offset=(dx, 0.0))]
        box = REACH_BOX if 0.5 <= t < self.covered_until - 1e-9 else AWAY_BOX
        if 0.8 - 1e-9 <= t <= 1.8 + 1e-9:
            return [make_pose(kp={L_WRIST: TORSO_WRIST}, bbox=box)]
        return [make_pose(bbox=box)]


def test_conceal_while_spot_covered_until_walk_out_alerts(tmp_path: Path) -> None:
    # The read never gets a clean view before the deadline: ambiguous -> holding.
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[(0.8, 99.0)],
        estimator=CoveredSpotEstimator(covered_until=4.0),
    )
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    assert seen[0][0].t == pytest.approx(1.3, abs=0.05)  # the original concealment time
    assert EventType.TAKE in seen[0][0].reasons


def test_conceal_then_late_clean_take_read_alerts(tmp_path: Path) -> None:
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[(0.8, 99.0)],
        estimator=CoveredSpotEstimator(covered_until=2.0),
    )
    assert [(a.level, up) for a, _, up in seen] == [
        (AlertLevel.MEDIUM, False),
        (AlertLevel.HIGH, True),
    ]
    assert seen[0][0].t == pytest.approx(1.3, abs=0.05)


def test_conceal_then_late_clean_read_no_change_no_alert(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="securita.pipeline")
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[],
        estimator=CoveredSpotEstimator(covered_until=2.0),
    )
    assert seen == []
    suppressed = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("concealment suppressed")
    ]
    assert suppressed == ["concealment suppressed (no held item) track=1 t=1.3"]


class LingeringWristEstimator(ItemEstimator):
    """Empty-handed conceal while the other wrist rests in the shelf for the whole run."""

    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        poses = super().estimate(image)
        t = (self.n - 1) / FPS
        if t < self.walk_t:
            for pose in poses:
                pose.keypoints[10] = (300.0, 150.0)  # inside the shelf, clear of the boxes
        return poses


def test_parked_concealment_released_after_max_wait(tmp_path: Path) -> None:
    # The read stays pending (a wrist is still in the shelf): after item_settle_s + 1 s
    # the concealment is processed as holding (uncertainty means holding).
    _, seen = _item_run(
        tmp_path,
        reaches=[0.5],
        conceal_t=0.8,
        taken=[],
        estimator=LingeringWristEstimator([0.5], 0.8, 5.5),
        seconds=6.0,
    )
    assert [a.level for a, _, _ in seen][:1] == [AlertLevel.MEDIUM]
    assert seen[0][0].t == pytest.approx(1.3, abs=0.05)
