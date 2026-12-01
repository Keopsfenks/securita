"""Telegram notifier: photo/message delivery, error handling, and config wiring."""

import logging
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs

import cv2
import httpx
import numpy as np
import pytest

from securita.config import AppConfig, TelegramConfig
from securita.notify import TelegramNotifier, build_notifier
from securita.types import Alert, AlertLevel, EventType

TOKEN = "123456:SECRET-TOKEN-VALUE"
CHAT_ID = "-1001122334455"
CAPTION = "cam1: suspicious behavior — review (HIGH, 0.93)"


def _alert() -> Alert:
    return Alert(
        camera_id="cam1",
        track_id=7,
        t=12.0,
        level=AlertLevel.HIGH,
        score=0.93,
        reasons=(EventType.CONCEALMENT,),
    )


def _write_clip(path: Path, frames: int = 10) -> Path:
    """Write a short MJPG clip whose frame i is uniform gray value 10 * i."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (64, 48))
    try:
        for i in range(frames):
            writer.write(np.full((48, 64, 3), 10 * i, dtype=np.uint8))
    finally:
        writer.release()
    return path


Handler = Callable[[httpx.Request], httpx.Response]


def _notifier(handler: Handler) -> TelegramNotifier:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return TelegramNotifier(TOKEN, CHAT_ID, client=client)


def _ok_handler(requests: list[httpx.Request]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    return handler


def test_sends_photo_with_caption_and_middle_frame(tmp_path: Path) -> None:
    clip = _write_clip(tmp_path / "clip.avi")
    seen: list[httpx.Request] = []
    _notifier(_ok_handler(seen)).send(_alert(), clip)

    assert len(seen) == 1
    request = seen[0]
    assert request.url.path == f"/bot{TOKEN}/sendPhoto"
    body = request.content
    assert f'name="chat_id"\r\n\r\n{CHAT_ID}'.encode() in body
    assert f'name="caption"\r\n\r\n{CAPTION}'.encode() in body
    assert b'name="photo"' in body

    # The embedded JPEG is the middle frame (index 5 of 10, value 50), not the first.
    start = body.index(b"\xff\xd8\xff")
    end = body.index(b"\xff\xd9", start) + 2
    decoded = cv2.imdecode(np.frombuffer(body[start:end], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert abs(float(decoded.mean()) - 50.0) < 10.0


def test_falls_back_to_send_message_without_clip() -> None:
    seen: list[httpx.Request] = []
    _notifier(_ok_handler(seen)).send(_alert(), None)

    assert len(seen) == 1
    assert seen[0].url.path == f"/bot{TOKEN}/sendMessage"
    # sendMessage takes a form-encoded body, not multipart.
    form = parse_qs(seen[0].content.decode())
    assert form["text"] == [CAPTION]
    assert form["chat_id"] == [CHAT_ID]


def test_falls_back_to_send_message_when_clip_file_missing(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    _notifier(_ok_handler(seen)).send(_alert(), tmp_path / "missing.avi")

    assert len(seen) == 1
    assert seen[0].url.path == f"/bot{TOKEN}/sendMessage"


def test_network_error_is_swallowed_and_logged(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    clip = _write_clip(tmp_path / "clip.avi")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    caplog.set_level(logging.DEBUG)
    _notifier(handler).send(_alert(), clip)  # must not raise

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "network failure should be logged as a warning"
    assert TOKEN not in caplog.text
    assert "SECRET-TOKEN-VALUE" not in caplog.text


def test_non_2xx_response_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})

    caplog.set_level(logging.DEBUG)
    _notifier(handler).send(_alert(), None)  # must not raise

    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "401" in caplog.text
    assert TOKEN not in caplog.text


def test_build_notifier_none_when_disabled() -> None:
    cfg = AppConfig(telegram=TelegramConfig(enabled=False, bot_token=TOKEN, chat_id=CHAT_ID))
    assert build_notifier(cfg) is None


def test_build_notifier_none_and_warns_when_enabled_without_token(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SECURITA_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SECURITA_TELEGRAM_CHAT_ID", raising=False)
    cfg = AppConfig(telegram=TelegramConfig(enabled=True, bot_token=None, chat_id=CHAT_ID))

    with caplog.at_level(logging.WARNING):
        assert build_notifier(cfg) is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_build_notifier_uses_env_vars_when_yaml_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECURITA_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("SECURITA_TELEGRAM_CHAT_ID", CHAT_ID)
    cfg = AppConfig(telegram=TelegramConfig(enabled=True, bot_token=None, chat_id=None))

    notifier = build_notifier(cfg)
    assert isinstance(notifier, TelegramNotifier)
    assert notifier.bot_token == TOKEN
    assert notifier.chat_id == CHAT_ID


def test_build_notifier_yaml_values_take_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECURITA_TELEGRAM_BOT_TOKEN", "env-token")
    monkeypatch.setenv("SECURITA_TELEGRAM_CHAT_ID", "env-chat")
    cfg = AppConfig(telegram=TelegramConfig(enabled=True, bot_token=TOKEN, chat_id=CHAT_ID))

    notifier = build_notifier(cfg)
    assert isinstance(notifier, TelegramNotifier)
    assert notifier.bot_token == TOKEN
    assert notifier.chat_id == CHAT_ID
