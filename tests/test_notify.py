"""Telegram notifier: photo/message delivery, async queue, error handling, config wiring."""

import logging
import threading
import time
from collections.abc import Callable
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

Handler = Callable[[httpx.Request], httpx.Response]


def _alert() -> Alert:
    return Alert(
        camera_id="cam1",
        track_id=7,
        t=12.0,
        level=AlertLevel.HIGH,
        score=0.93,
        reasons=(EventType.CONCEALMENT,),
    )


def _snapshot(value: int = 90) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


def _notifier(handler: Handler) -> TelegramNotifier:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return TelegramNotifier(TOKEN, CHAT_ID, client=client)


def _recording_handler(requests: list[httpx.Request]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    return handler


def _blocking_handler(release: threading.Event) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        release.wait(5)
        return httpx.Response(200, json={"ok": True})

    return handler


def test_sends_photo_with_caption_and_snapshot() -> None:
    seen: list[httpx.Request] = []
    notifier = _notifier(_recording_handler(seen))
    notifier.send(_alert(), None, _snapshot(90))
    notifier.close()

    assert len(seen) == 1
    request = seen[0]
    assert request.url.path == f"/bot{TOKEN}/sendPhoto"
    body = request.content
    assert f'name="chat_id"\r\n\r\n{CHAT_ID}'.encode() in body
    assert f'name="caption"\r\n\r\n{CAPTION}'.encode() in body
    assert b'name="photo"' in body

    start = body.index(b"\xff\xd8\xff")
    end = body.index(b"\xff\xd9", start) + 2
    decoded = cv2.imdecode(np.frombuffer(body[start:end], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (48, 64, 3)
    assert abs(float(decoded.mean()) - 90.0) < 10.0


def test_no_snapshot_falls_back_to_send_message() -> None:
    seen: list[httpx.Request] = []
    notifier = _notifier(_recording_handler(seen))
    notifier.send(_alert(), None, None)
    notifier.close()

    assert len(seen) == 1
    assert seen[0].url.path == f"/bot{TOKEN}/sendMessage"
    # sendMessage takes a form-encoded body, not multipart.
    form = parse_qs(seen[0].content.decode())
    assert form["text"] == [CAPTION]
    assert form["chat_id"] == [CHAT_ID]


def test_unencodable_snapshot_falls_back_to_send_message() -> None:
    seen: list[httpx.Request] = []
    notifier = _notifier(_recording_handler(seen))
    notifier.send(_alert(), None, np.zeros((0, 0, 3), dtype=np.uint8))
    notifier.close()

    assert len(seen) == 1
    assert seen[0].url.path == f"/bot{TOKEN}/sendMessage"


def test_send_returns_immediately_when_transport_blocks() -> None:
    release = threading.Event()
    notifier = _notifier(_blocking_handler(release))
    start = time.monotonic()
    notifier.send(_alert(), None, _snapshot())
    elapsed = time.monotonic() - start
    release.set()
    notifier.close()
    assert elapsed < 0.5


def test_queue_full_drops_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    release = threading.Event()
    notifier = _notifier(_blocking_handler(release))
    caplog.set_level(logging.WARNING)
    # One job is held by the worker and 8 fit in the queue, so at least 3 of 12 must drop.
    for _ in range(12):
        notifier.send(_alert(), None, _snapshot())
    drops = [r for r in caplog.records if "queue full" in r.getMessage()]
    release.set()
    notifier.close()
    assert len(drops) >= 3
    assert all(r.levelno == logging.WARNING for r in drops)


def test_close_flushes_pending_jobs() -> None:
    seen: list[httpx.Request] = []
    notifier = _notifier(_recording_handler(seen))
    for _ in range(3):
        notifier.send(_alert(), None, _snapshot())
    notifier.close()
    assert len(seen) == 3
    notifier.close()  # idempotent


def test_network_error_is_swallowed_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    caplog.set_level(logging.DEBUG)
    notifier = _notifier(handler)
    notifier.send(_alert(), None, _snapshot())  # must not raise
    notifier.close()

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "network failure should be logged as a warning"
    assert TOKEN not in caplog.text
    assert "SECRET-TOKEN-VALUE" not in caplog.text


def test_token_redacted_from_httpx_logs(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[httpx.Request] = []
    caplog.set_level(logging.DEBUG)
    notifier = _notifier(_recording_handler(seen))
    notifier.send(_alert(), None, _snapshot())
    notifier.close()

    # httpx logs every request URL at INFO; the token in it must be scrubbed.
    httpx_records = [r for r in caplog.records if r.name == "httpx"]
    assert httpx_records, "expected httpx to log the request"
    assert all(TOKEN not in r.getMessage() for r in httpx_records)
    assert TOKEN not in caplog.text


def test_non_2xx_response_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})

    caplog.set_level(logging.DEBUG)
    notifier = _notifier(handler)
    notifier.send(_alert(), None, None)  # must not raise
    notifier.close()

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
    notifier.close()


def test_build_notifier_yaml_values_take_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECURITA_TELEGRAM_BOT_TOKEN", "env-token")
    monkeypatch.setenv("SECURITA_TELEGRAM_CHAT_ID", "env-chat")
    cfg = AppConfig(telegram=TelegramConfig(enabled=True, bot_token=TOKEN, chat_id=CHAT_ID))

    notifier = build_notifier(cfg)
    assert isinstance(notifier, TelegramNotifier)
    assert notifier.bot_token == TOKEN
    assert notifier.chat_id == CHAT_ID
    notifier.close()
