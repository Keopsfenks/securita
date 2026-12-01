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
    seen: list[tuple[Alert, Path]] = []
    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0)).run(
        on_alert=lambda a, p: seen.append((a, p))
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
        def send(self, alert: Alert, clip_path: Path) -> None:
            raise RuntimeError("telegram down")

    Pipeline(config, "demo", estimator=ScriptedEstimator(2.0), notifier=Boom()).run()
    with AlertStore(Path(config.storage.db_path)) as store:
        assert len(store.list()) == 1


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
