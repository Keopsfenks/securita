"""Frame sources: video files, webcams and live network streams (RTSP/HTTP).

Every source yields :class:`securita.types.Frame` objects whose ``t`` is in seconds.
File sources use the container timestamp; live sources use a monotonic clock measured
from when the source was opened.
"""

import math
import os
import time
from collections import deque
from collections.abc import Callable, Iterator
from enum import StrEnum
from types import TracebackType
from typing import Protocol, Self

import cv2
import numpy as np

from securita.types import Frame

_FPS_WINDOW_S = 2.0
_DEFAULT_FPS = 30.0
_BACKOFF_CAP_S = 30.0
_NETWORK_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


class Capture(Protocol):
    """The subset of ``cv2.VideoCapture`` used here (lets tests inject fakes)."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def get(self, propId: int, /) -> float: ...  # noqa: N803
    def isOpened(self) -> bool: ...  # noqa: N802
    def release(self) -> None: ...


CaptureFactory = Callable[[str | int], Capture]


class SourceKind(StrEnum):
    FILE = "file"
    WEBCAM = "webcam"
    RTSP = "rtsp"


def parse_spec(spec: str) -> tuple[SourceKind, str | int]:
    """Classify a source spec: digits -> webcam index, network URL -> RTSP, else file."""
    if spec.isascii() and spec.isdigit():
        return SourceKind.WEBCAM, int(spec)
    if spec.lower().startswith(_NETWORK_PREFIXES):
        return SourceKind.RTSP, spec
    return SourceKind.FILE, spec


def _default_factory(target: str | int) -> Capture:
    return cv2.VideoCapture(target)  # type: ignore[return-value]


class FrameSource(Iterator[Frame]):
    def __init__(
        self,
        kind: SourceKind,
        target: str | int,
        *,
        capture_factory: CaptureFactory = _default_factory,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.kind = kind
        self._target = target
        self._factory = capture_factory
        self._sleep = sleep
        self._max_retries = max_retries
        self._clock = clock
        self._closed = False
        self._index = 0
        self._recent: deque[float] = deque()
        self._last_t = -math.inf
        self._use_fps_fallback = False
        self._retries = 0

        self._cap: Capture | None = capture_factory(target)
        if not self._cap.isOpened() and kind is not SourceKind.RTSP:
            self._cap.release()
            raise RuntimeError(f"Cannot open {kind.value} source: {target!r}")
        self._start = clock()
        self._fps = self._read_fps() if kind is SourceKind.FILE else _DEFAULT_FPS

    # -- iteration ---------------------------------------------------------
    def __next__(self) -> Frame:
        while not self._closed:
            cap = self._cap
            ok, image = cap.read() if cap is not None else (False, None)
            if ok and image is not None:
                return self._make_frame(cap, image)
            if self.kind is SourceKind.RTSP and self._reconnect():
                continue
            self.close()
        raise StopIteration

    def _make_frame(self, cap: Capture | None, image: np.ndarray) -> Frame:
        t = max(self._timestamp(cap), self._last_t + 1e-6)
        index = self._index
        self._index += 1
        self._last_t = t
        self._retries = 0
        self._recent.append(t)
        while self._recent and self._recent[0] < t - _FPS_WINDOW_S - 1e-9:
            self._recent.popleft()
        return Frame(index=index, t=t, image=image)

    def _timestamp(self, cap: Capture | None) -> float:
        if self.kind is not SourceKind.FILE:
            return self._clock() - self._start
        if cap is not None and not self._use_fps_fallback:
            t = cap.get(int(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if math.isfinite(t) and (t > self._last_t or self._index == 0):
                return t
            self._use_fps_fallback = True
        return self._last_t + 1.0 / self._fps if self._index else 0.0

    def _read_fps(self) -> float:
        assert self._cap is not None
        fps = self._cap.get(int(cv2.CAP_PROP_FPS))
        return fps if math.isfinite(fps) and fps > 0 else _DEFAULT_FPS

    # -- reconnect ---------------------------------------------------------
    def _reconnect(self) -> bool:
        """Re-open a live network stream with exponential backoff (1, 2, 4 ... 30 s)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        while not self._closed:
            if self._max_retries is not None and self._retries >= self._max_retries:
                return False
            delay = min(2.0**self._retries, _BACKOFF_CAP_S)
            self._retries += 1
            self._sleep(delay)
            if self._closed:
                return False
            try:
                cap = self._factory(self._target)
            except Exception:  # noqa: BLE001 - a failed attempt, retried with backoff
                continue
            if cap.isOpened():
                self._cap = cap
                return True
            cap.release()
        return False

    # -- public API --------------------------------------------------------
    @property
    def measured_fps(self) -> float:
        """Frames per second of source time over the last 2 s; 0.0 before 2 frames."""
        if len(self._recent) < 2:
            return 0.0
        span = self._recent[-1] - self._recent[0]
        if span <= 0:
            return 0.0
        return (len(self._recent) - 1) / span

    def close(self) -> None:
        self._closed = True
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def open_source(
    spec: str,
    *,
    capture_factory: CaptureFactory = _default_factory,
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FrameSource:
    """Open a video file path, webcam index (``"0"``) or RTSP/HTTP stream URL."""
    kind, target = parse_spec(spec)
    if kind is SourceKind.FILE and not os.path.isfile(spec):
        raise FileNotFoundError(f"Video file not found: {spec}")
    return FrameSource(
        kind,
        target,
        capture_factory=capture_factory,
        sleep=sleep,
        max_retries=max_retries,
        clock=clock,
    )
