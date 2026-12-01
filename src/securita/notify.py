"""Alert notification interface and the Telegram notifier."""

import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Protocol

import cv2
import httpx
import numpy as np

from securita.config import AppConfig
from securita.types import Alert

log = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"
TOKEN_ENV = "SECURITA_TELEGRAM_BOT_TOKEN"
CHAT_ENV = "SECURITA_TELEGRAM_CHAT_ID"
QUEUE_SIZE = 8

# (method, form fields, multipart files or None)
_Job = tuple[str, dict[str, str], dict[str, tuple[str, bytes, str]] | None]


class Notifier(Protocol):
    def send(self, alert: Alert, clip_path: Path | None, snapshot: np.ndarray | None) -> None: ...


# Bot tokens to scrub from third-party logs (httpx logs every request URL at INFO).
_SECRETS: set[str] = set()
_THIRD_PARTY_LOGGERS = ("httpx", "httpcore")


class _SecretRedactor(logging.Filter):
    """Replace known bot tokens in records logged by httpx and httpcore."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = message
        for secret in _SECRETS:
            redacted = redacted.replace(secret, "<redacted>")
        if redacted != message:
            record.msg = redacted
            record.args = None
        return True


def _install_redactor() -> None:
    """Attach the redactor to the third-party loggers once (idempotent)."""
    for name in _THIRD_PARTY_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(f, _SecretRedactor) for f in logger.filters):
            logger.addFilter(_SecretRedactor())


def _encode_jpeg(snapshot: np.ndarray | None) -> bytes | None:
    """JPEG bytes of the snapshot, or None if there is none or it cannot be encoded."""
    if snapshot is None:
        return None
    try:
        ok, buf = cv2.imencode(".jpg", snapshot)
    except Exception:  # cv2.error on malformed input; fall back to a text message
        log.warning("could not encode telegram snapshot")
        return None
    return bytes(buf) if ok else None


class TelegramNotifier:
    """Sends alerts to a Telegram chat: a photo when a snapshot is available, otherwise text.

    ``send`` only encodes and enqueues; a daemon worker thread performs the HTTP calls, so a
    slow or unreachable Telegram never blocks the caller. Errors are logged, never raised.
    Call ``close`` to flush pending messages before exit.
    """

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        client: httpx.Client | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self._client = client if client is not None else httpx.Client(timeout=timeout)
        self._queue: queue.Queue[_Job | None] = queue.Queue(maxsize=QUEUE_SIZE)
        self._closed = False
        if bot_token:
            _SECRETS.add(bot_token)
        _install_redactor()
        self._worker = threading.Thread(target=self._run, name="telegram-notifier", daemon=True)
        self._worker.start()

    def send(self, alert: Alert, clip_path: Path | None, snapshot: np.ndarray | None) -> None:
        """Queue one alert. ``clip_path`` is unused: the snapshot is what gets sent."""
        caption = (
            f"{alert.camera_id}: suspicious behavior — review "
            f"({alert.level.value.upper()}, {alert.score:.2f})"
        )
        if self._closed:
            log.warning("telegram notifier is closed; dropped alert for %s", alert.camera_id)
            return
        # The encoded bytes are an independent copy, so the caller may reuse its array.
        jpeg = _encode_jpeg(snapshot)
        job: _Job
        if jpeg is not None:
            job = (
                "sendPhoto",
                {"chat_id": self.chat_id, "caption": caption},
                {"photo": ("snapshot.jpg", jpeg, "image/jpeg")},
            )
        else:
            job = ("sendMessage", {"chat_id": self.chat_id, "text": caption}, None)
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            log.warning("telegram queue full; dropped alert for %s", alert.camera_id)

    def close(self, timeout: float = 5.0) -> None:
        """Flush queued messages (waiting at most ``timeout`` s), then close the HTTP client."""
        if self._closed:
            return
        self._closed = True
        deadline = time.monotonic() + timeout
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            log.warning("telegram queue still full at close; abandoning pending alerts")
        self._worker.join(max(0.0, deadline - time.monotonic()))
        if self._worker.is_alive():
            log.warning("telegram worker still busy after %.1f s; closing anyway", timeout)
        self._client.close()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                method, data, files = job
                self._post(method, data, files)
            except Exception as exc:
                # Log the type only: the message may echo a URL.
                log.warning("telegram worker error: %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    def _post(
        self,
        method: str,
        data: dict[str, str],
        files: dict[str, tuple[str, bytes, str]] | None,
    ) -> None:
        url = f"{TELEGRAM_API}/bot{self.bot_token}/{method}"
        redacted = f"{TELEGRAM_API}/bot<redacted>/{method}"
        try:
            response = self._client.post(url, data=data, files=files)
        except httpx.HTTPError as exc:
            # Log the exception type only: its message may echo the request URL.
            log.warning("telegram %s failed: %s (%s)", method, type(exc).__name__, redacted)
            return
        if not response.is_success:
            log.warning("telegram %s returned HTTP %d (%s)", method, response.status_code, redacted)


def build_notifier(config: AppConfig) -> Notifier | None:
    """Return a Telegram notifier when enabled and fully configured, else None.

    Missing bot token or chat id fall back to the SECURITA_TELEGRAM_BOT_TOKEN and
    SECURITA_TELEGRAM_CHAT_ID environment variables, so secrets need not live in YAML.
    """
    tg = config.telegram
    if not tg.enabled:
        return None
    token = tg.bot_token or os.environ.get(TOKEN_ENV, "")
    chat_id = tg.chat_id or os.environ.get(CHAT_ENV, "")
    if not token or not chat_id:
        fields = (("bot_token", token), ("chat_id", chat_id))
        missing = [name for name, value in fields if not value]
        log.warning(
            "telegram notifications enabled but %s missing (set in YAML or %s / %s)",
            ", ".join(missing),
            TOKEN_ENV,
            CHAT_ENV,
        )
        return None
    return TelegramNotifier(token, chat_id)
