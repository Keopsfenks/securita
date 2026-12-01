from pathlib import Path

import pytest
from pydantic import ValidationError

from securita.config import AppConfig, ZoneConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_config_loads() -> None:
    cfg = load_config(REPO_ROOT / "config" / "example.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.rules.torso_dwell_s == 0.5
    assert cfg.storage.retention_days == 7
    assert cfg.web.host == "127.0.0.1"
    assert cfg.storage.blur_faces is False


def test_polygon_needs_three_points() -> None:
    with pytest.raises(ValidationError):
        ZoneConfig(name="shelf-a", kind="shelf", polygon=[(0.0, 0.0), (10.0, 10.0)])


def test_camera_without_checkout_zone_loads(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        """
cameras:
  - id: cam1
    source: data/cam1.mp4
    zones:
      - name: shelf-a
        kind: shelf
        polygon: [[0, 0], [100, 0], [100, 100]]
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert [c.id for c in cfg.cameras] == ["cam1"]
    assert all(z.kind != "checkout" for z in cfg.cameras[0].zones)
    assert all(z.kind != "exit" for z in cfg.cameras[0].zones)
