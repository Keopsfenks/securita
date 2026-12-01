from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from securita.config import AppConfig
from securita.store import AlertStore
from securita.types import Alert, AlertLevel, EventType
from securita.web.app import create_app

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
DISCLAIMER = "Alerts mark suspicious behavior for human review. They are not accusations."


def _config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "data" / "alerts.db")
    cfg.storage.clips_dir = str(tmp_path / "clips")
    return cfg


def _add(cfg: AppConfig, n: int, clip: str = "", camera: str = "cam") -> list[int]:
    ids = []
    with AlertStore(Path(cfg.storage.db_path)) as s:
        for i in range(n):
            a = Alert(camera, i, float(i), AlertLevel.MEDIUM, 0.5, (EventType.CONCEALMENT,))
            ids.append(s.add(a, clip, now=NOW + timedelta(minutes=i)))
    return ids


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    return _config(tmp_path)


def test_missing_db_shows_empty_state(cfg: AppConfig) -> None:
    r = TestClient(create_app(cfg)).get("/")
    assert r.status_code == 200
    assert "No alerts" in r.text
    assert DISCLAIMER in r.text


def test_empty_db_shows_empty_state(cfg: AppConfig) -> None:
    AlertStore(Path(cfg.storage.db_path)).close()
    r = TestClient(create_app(cfg)).get("/")
    assert r.status_code == 200 and "No alerts" in r.text


def test_list_newest_first_and_columns(cfg: AppConfig) -> None:
    ids = _add(cfg, 3)
    r = TestClient(create_app(cfg)).get("/")
    assert r.status_code == 200
    pos = [r.text.index(f'href="/alerts/{i}"') for i in ids]
    assert pos == sorted(pos, reverse=True)
    assert "concealment" in r.text and "medium" in r.text and "0.50" in r.text
    assert "http://" not in r.text.split("<body>")[1].replace("https://unpkg", "")


def test_pagination(cfg: AppConfig) -> None:
    ids = _add(cfg, 55)
    c = TestClient(create_app(cfg))
    p1 = c.get("/").text
    assert f'href="/alerts/{ids[-1]}"' in p1 and f'href="/alerts/{ids[0]}"' not in p1
    assert "?page=2" in p1 and "?page=0" not in p1 and "prev" not in p1.lower()
    p2 = c.get("/?page=2").text
    assert f'href="/alerts/{ids[0]}"' in p2
    assert "?page=1" in p2 and "next" not in p2.lower().replace("next page", "")
    for bad in ("0", "-3", "abc", "999"):
        r = c.get(f"/?page={bad}")
        assert r.status_code == 200
    assert f'href="/alerts/{ids[-1]}"' in c.get("/?page=abc").text
    assert f'href="/alerts/{ids[-1]}"' in c.get("/?page=-3").text


def test_detail_and_404(cfg: AppConfig) -> None:
    (aid,) = _add(cfg, 1, clip="x.mp4")
    c = TestClient(create_app(cfg))
    r = c.get(f"/alerts/{aid}")
    assert r.status_code == 200
    assert "<video" in r.text and f"/clips/{aid}" in r.text and DISCLAIMER in r.text
    assert "download" in r.text.lower()
    assert "unpkg.com/htmx.org@1.9.12" in r.text
    assert c.get("/alerts/9999").status_code == 404


def test_clip_served_inside_dir(cfg: AppConfig, tmp_path: Path) -> None:
    clips = Path(cfg.storage.clips_dir)
    clips.mkdir()
    f = clips / "a.mp4"
    f.write_bytes(b"0123456789")
    (aid,) = _add(cfg, 1, clip=str(f))
    c = TestClient(create_app(cfg))
    r = c.get(f"/clips/{aid}")
    assert r.status_code == 200 and r.content == b"0123456789"
    assert r.headers["content-type"] == "video/mp4"
    part = c.get(f"/clips/{aid}", headers={"Range": "bytes=2-4"})
    assert part.status_code == 206 and part.content == b"234"


def test_clip_outside_dir_404(cfg: AppConfig, tmp_path: Path) -> None:
    Path(cfg.storage.clips_dir).mkdir()
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"x")
    sneaky = str(Path(cfg.storage.clips_dir) / ".." / "secret.mp4")
    ids = _add(cfg, 1, clip=str(outside)) + _add(cfg, 1, clip=sneaky) + _add(cfg, 1, clip="")
    ids += _add(cfg, 1, clip=str(Path(cfg.storage.clips_dir) / "missing.mp4"))
    c = TestClient(create_app(cfg))
    for i in ids:
        assert c.get(f"/clips/{i}").status_code == 404
    assert c.get("/clips/9999").status_code == 404


def test_feedback_roundtrip(cfg: AppConfig) -> None:
    (aid,) = _add(cfg, 1)
    c = TestClient(create_app(cfg))
    r = c.post(f"/alerts/{aid}/feedback", data={"value": "false_positive"})
    assert r.status_code == 200
    assert "false_positive" in r.text.replace(" ", "_").lower() or "False positive" in r.text
    assert "<html" not in r.text
    with AlertStore(Path(cfg.storage.db_path)) as s:
        rec = s.get(aid)
        assert rec is not None and rec.feedback == "false_positive"
    r = c.post(f"/alerts/{aid}/feedback", data={"value": "true_positive"})
    assert "True positive" in r.text
    assert "True positive" in c.get(f"/alerts/{aid}").text


def test_feedback_invalid_and_missing(cfg: AppConfig) -> None:
    (aid,) = _add(cfg, 1)
    c = TestClient(create_app(cfg))
    assert c.post(f"/alerts/{aid}/feedback", data={"value": "bogus"}).status_code == 422
    assert c.post(f"/alerts/{aid}/feedback", data={}).status_code == 422
    assert c.post("/alerts/9999/feedback", data={"value": "true_positive"}).status_code == 404


def test_autoescape(cfg: AppConfig) -> None:
    _add(cfg, 1, camera="<script>alert(1)</script>")
    r = TestClient(create_app(cfg)).get("/")
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;" in r.text


def test_cli_web_runs_uvicorn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    import securita.cli as cli

    calls: dict = {}
    monkeypatch.setattr(cli, "_serve", lambda app, host, port: calls.update(host=host, port=port))
    cfgfile = tmp_path / "c.yaml"
    cfgfile.write_text("web:\n  port: 8123\n", encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["web", "--config", str(cfgfile)])
    assert res.exit_code == 0, res.output
    assert calls == {"host": "127.0.0.1", "port": 8123}
    bad = CliRunner().invoke(cli.app, ["web", "--config", str(tmp_path / "nope.yaml")])
    assert bad.exit_code == 2


def test_upgrade_clip_route_and_webm_media_type(cfg: AppConfig) -> None:
    clips = Path(cfg.storage.clips_dir)
    clips.mkdir()
    main, extra = clips / "a.mp4", clips / "a_up.webm"
    main.write_bytes(b"main")
    extra.write_bytes(b"upgrade")
    (aid,) = _add(cfg, 1, clip=str(main))
    (plain,) = _add(cfg, 1, clip=str(main))
    with AlertStore(Path(cfg.storage.db_path)) as s:
        s.set_upgrade_clip(aid, str(extra))
    c = TestClient(create_app(cfg))
    r = c.get(f"/clips/{aid}?which=upgrade")
    assert r.status_code == 200 and r.content == b"upgrade"
    assert r.headers["content-type"] == "video/webm"
    assert c.get(f"/clips/{aid}").content == b"main"
    assert c.get(f"/clips/{plain}?which=upgrade").status_code == 404
    assert c.get(f"/clips/{aid}?which=bogus").status_code == 422
    assert f"/clips/{aid}?which=upgrade" in c.get(f"/alerts/{aid}").text
    assert "which=upgrade" not in c.get(f"/alerts/{plain}").text


def test_upgrade_clip_outside_dir_404(cfg: AppConfig, tmp_path: Path) -> None:
    Path(cfg.storage.clips_dir).mkdir()
    outside = tmp_path / "secret.webm"
    outside.write_bytes(b"x")
    (aid,) = _add(cfg, 1)
    with AlertStore(Path(cfg.storage.db_path)) as s:
        s.set_upgrade_clip(aid, str(outside))
    assert TestClient(create_app(cfg)).get(f"/clips/{aid}?which=upgrade").status_code == 404
