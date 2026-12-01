"""Alert notification interface. Concrete notifiers (e.g. Telegram) implement this."""

from pathlib import Path
from typing import Protocol

from securita.types import Alert


class Notifier(Protocol):
    def send(self, alert: Alert, clip_path: Path | None) -> None: ...
