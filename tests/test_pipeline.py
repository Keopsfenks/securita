"""End-to-end pipeline and CLI tests with a scripted fake pose estimator."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from securita import cli
from securita.cli import app
from securita.config import AppConfig, load_config
from securita.pipeline import Pipeline
from securita.store import AlertStore
from securita.types import Alert, PersonPose
from tests.synthetic import make_pose

FPS = 10
L_WRIST = 9
SHELF_WRIST = (250.0, 400.0)
TORSO_WRIST = (640.0, 350.0)
W, H = 1280, 720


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


def write_video(path: Path, seconds: int = 10) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), float(FPS), (W, H))
    assert writer.isOpened()
    for _ in range(seconds * FPS):
        writer.write(np.zeros((H, W, 3), dtype=np.uint8))
    writer.release()


def make_config_dict(tmp_path: Path, video: Path) -> dict:
    return {
        "cameras": [
            {
                "id": "demo",
                "source": str(video),
                "zones": [
                    {
                        "name": "shelf-a",
                        "kind": "shelf",
                        "polygon": [[100, 300], [400, 300], [400, 500], [100, 500]],
                    }
                ],
            }
        ],
        "storage": {
            "db_path": str(tmp_path / "db" / "s.db"),
            "clips_dir": str(tmp_path / "clips"),
            "retention_days": 7,
        },
    }


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    video = tmp_path / "in.mp4"
    write_video(video)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(make_config_dict(tmp_path, video)), encoding="utf-8")
    return path


def clip_files(config: AppConfig) -> list[Path]:
    return sorted(Path(config.storage.clips_dir).glob("*.mp4"))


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
    files = clip_files(config)
    assert len(files) == 1
    assert Path(rows[0].clip_path) == files[0]
    assert len(seen) == 1 and seen[0][1] == files[0]
    assert clip_frame_count(files[0]) > 20


def test_pipeline_flushes_on_eof(config_path: Path) -> None:
    config = load_config(config_path)
    Pipeline(config, "demo", estimator=ScriptedEstimator(8.0)).run()
    files = clip_files(config)
    assert len(files) == 1
    # alert ~t=8.8, post window would end at 13.8 but the source ends at 9.9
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


def test_snapshot_is_blurred_annotated_frame_and_notifier_closed(tmp_path: Path) -> None:
    noise = np.random.default_rng(1).integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    video = tmp_path / "noisy.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), float(FPS), (W, H))
    for _ in range(5 * FPS):
        writer.write(noise)
    writer.release()
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(make_config_dict(tmp_path, video)), encoding="utf-8")
    config = load_config(path)

    notifier = CaptureNotifier()
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), notifier=notifier).run()

    assert len(notifier.snapshots) == 1
    snap = notifier.snapshots[0]
    assert snap.shape == (H, W, 3)
    # Same face box as test_clip_faces_blurred_from_first_frame; raw noise has std ~74.
    # The snapshot is the annotated frame, so the skeleton overlay keeps some contrast
    # (measured ~25 after blur), hence a looser bound than the pre-roll test's /4.
    face_raw = noise[160:235, 600:680].astype(float)
    face_snap = snap[160:235, 600:680].astype(float)
    assert face_raw.std() > 50
    assert face_snap.std() < face_raw.std() / 2
    assert notifier.closed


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
    assert lines[0].endswith(".mp4")


def test_cli_unknown_camera_exits_2(config_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", "--config", str(config_path), "--camera", "zzz"])
    assert result.exit_code == 2
    assert "zzz" in result.output


def test_cli_purge_prints_count(config_path: Path) -> None:
    config = load_config(config_path)
    with AlertStore(Path(config.storage.db_path)) as store:
        from datetime import UTC, datetime, timedelta

        from securita.types import AlertLevel, EventType

        alert = Alert("demo", 1, 1.0, AlertLevel.MEDIUM, 0.5, (EventType.CONCEALMENT,))
        store.add(alert, "x.mp4", now=datetime.now(UTC) - timedelta(days=30))
    result = CliRunner().invoke(app, ["purge", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "1"


def add_old_row(config: AppConfig) -> None:
    from datetime import UTC, datetime, timedelta

    from securita.types import AlertLevel, EventType

    with AlertStore(Path(config.storage.db_path)) as store:
        alert = Alert("demo", 99, 1.0, AlertLevel.MEDIUM, 0.5, (EventType.CONCEALMENT,))
        store.add(alert, "x.mp4", now=datetime.now(UTC) - timedelta(days=30))


def test_cli_run_purges_at_start(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(config_path)
    add_old_row(config)
    monkeypatch.setattr(cli, "_make_estimator", lambda config: ScriptedEstimator(2.0))
    result = CliRunner().invoke(app, ["run", "--config", str(config_path), "--camera", "demo"])
    assert result.exit_code == 0, result.output
    with AlertStore(Path(config.storage.db_path)) as store:
        assert [r.track_id for r in store.list()] == [1]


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
    raw = make_config_dict(tmp_path, tmp_path / "missing.mp4")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(cli, "_make_estimator", lambda config: ScriptedEstimator(2.0))
    result = CliRunner().invoke(app, ["run", "--config", str(path), "--camera", "demo"])
    assert result.exit_code == 2
    assert "missing.mp4" in result.output
    assert "Traceback" not in result.output


def test_upgrade_within_window_makes_no_second_clip(config_path: Path) -> None:
    config = load_config(config_path)
    pipeline = Pipeline(config, "demo", estimator=ScriptedEstimator(2.0))
    seen: list[tuple[Alert, Path | None]] = []
    pipeline.run(on_alert=lambda a, p, up: seen.append((a, p)))
    first_alert = seen[0][0]
    from dataclasses import replace

    from securita.clips import ClipRecorder
    from securita.types import AlertLevel

    upgraded = replace(first_alert, level=AlertLevel.HIGH, score=1.0, t=first_alert.t + 1)
    store = AlertStore(Path(config.storage.db_path))
    recorder = ClipRecorder(Path(config.storage.clips_dir), 5.0, 5.0, lambda: 10.0)
    got: list[Path | None] = []
    pipeline._handle_alert(upgraded, store, recorder, 10.0, lambda a, p, up: got.append(p))
    rows = store.list()
    store.close()
    assert len(rows) == 1 and rows[0].level.value == "high"
    assert got == [Path(rows[0].clip_path)]
    assert len(clip_files(config)) == 1


def test_on_alert_exception_does_not_stop_pipeline(config_path: Path) -> None:
    config = load_config(config_path)

    def boom(alert: Alert, path: Path | None, is_upgrade: bool) -> None:
        raise RuntimeError("callback")

    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0)).run(on_alert=boom)
    assert len(clip_files(config)) == 1


def test_clip_faces_blurred_from_first_frame(tmp_path: Path) -> None:
    video = tmp_path / "noisy.mp4"
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), float(FPS), (W, H))
    for _ in range(10 * FPS):
        writer.write(noise)
    writer.release()
    cap = cv2.VideoCapture(str(video))
    ok, ref = cap.read()
    cap.release()
    assert ok
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(make_config_dict(tmp_path, video)), encoding="utf-8")
    config = load_config(path)
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0)).run()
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
    assert pipeline.last_t == pytest.approx(9.9, abs=0.05)


def test_dry_run_upgrade_within_window_flagged(config_path: Path) -> None:
    from dataclasses import replace

    from securita.types import AlertLevel

    config = load_config(config_path)
    pipeline = Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), dry_run=True)
    seen: list[tuple[Alert, bool]] = []
    pipeline.run(on_alert=lambda a, p, up: seen.append((a, up)))
    first = seen[0][0]
    state: dict[int, float] = {first.track_id: first.t}
    got: list[bool] = []
    soon = replace(first, level=AlertLevel.HIGH, score=1.0, t=first.t + 1)
    later = replace(first, t=first.t + 11)
    for a in (soon, later):
        pipeline._handle_alert_dry(a, 10.0, state, lambda a, p, up: got.append(up))
    assert got == [True, False]
