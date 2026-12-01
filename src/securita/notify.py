"""Alert notification interface and the Telegram notifier."""

import logging
import os
from pathlib import Path
from typing import Protocol

import cv2
import httpx

from securita.config import AppConfig
from securita.types import Alert

log = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"
TOKEN_ENV = "SECURITA_TELEGRAM_BOT_TOKEN"
CHAT_ENV = "SECURITA_TELEGRAM_CHAT_ID"


class Notifier(Protocol):
    def send(self, alert: Alert, clip_path: Path | None) -> None: ...


def _middle_frame_jpeg(clip_path: Path | None) -> bytes | None:
    """JPEG bytes of the clip's middle frame, or None if it cannot be read."""
    if clip_path is None or not clip_path.is_file():
        return None
    capture = cv2.VideoCapture(str(clip_path))
    try:
        if not capture.isOpened():
            return None
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, count // 2)
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        encoded, buf = cv2.imencode(".jpg", frame)
        return bytes(buf) if encoded else None
    finally:
        capture.release()


class TelegramNotifier:
    """Sends alerts to a Telegram chat: a photo of the clip's middle frame when available,
    otherwise a text message. Network and HTTP errors are logged, never raised."""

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
        # httpx logs every request URL at INFO, and that URL contains the bot token.
        logging.getLogger("httpx").setLevel(logging.WARNING)

    def send(self, alert: Alert, clip_path: Path | None) -> None:
        caption = (
            f"{alert.camera_id}: suspicious behavior — review "
            f"({alert.level.value.upper()}, {alert.score:.2f})"
        )
        jpeg = _middle_frame_jpeg(clip_path)
        if jpeg is not None:
            self._post(
                "sendPhoto",
                {"chat_id": self.chat_id, "caption": caption},
                files={"photo": ("snapshot.jpg", jpeg, "image/jpeg")},
            )
        else:
            self._post("sendMessage", {"chat_id": self.chat_id, "text": caption})

    def _post(
        self,
        method: str,
        data: dict[str, str],
        files: dict[str, tuple[str, bytes, str]] | None = None,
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
        missing = [
            name for name, value in (("bot_token", token), ("chat_id", chat_id)) if not value
        ]
        log.warning(
            "telegram notifications enabled but %s missing (set in YAML or %s / %s)",
            ", ".join(missing),
            TOKEN_ENV,
            CHAT_ENV,
        )
        return None
    return TelegramNotifier(token, chat_id)
