"""Pre-alert frame buffer and MP4 alert clip writer."""

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from securita.types import Alert, Frame

FALLBACK_FPS = 15.0
# Browsers play H.264 ('avc1') but generally not MPEG-4 Part 2 ('mp4v'), so try avc1 first.
CODECS = ("avc1", "mp4v")
_log = logging.getLogger(__name__)
_warned_fallback = False


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open a VideoWriter, preferring H.264 and falling back to mp4v (warned once)."""
    global _warned_fallback
    for codec in CODECS:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
        if codec != CODECS[-1] and not _warned_fallback:
            _warned_fallback = True
            _log.warning("H.264 (avc1) video writer unavailable; falling back to mp4v clips")
    raise RuntimeError(f"could not open video writer for {path}")


class FrameRingBuffer:
    """Keeps frames whose timestamp is within ``pre_s`` seconds of the newest one."""

    def __init__(self, pre_s: float) -> None:
        self._pre_s = pre_s
        self._items: deque[tuple[Frame, np.ndarray]] = deque()

    def push(self, frame: Frame, annotated: np.ndarray) -> None:
        self._items.append((frame, annotated))
        cutoff = frame.t - self._pre_s
        while self._items and self._items[0][0].t < cutoff:
            self._items.popleft()

    def frames(self) -> list[tuple[Frame, np.ndarray]]:
        """Buffered (frame, annotated image) pairs, oldest first."""
        return list(self._items)


@dataclass
class _OpenClip:
    path: Path
    end_t: float
    fps: float
    writer: cv2.VideoWriter | None = None
    size: tuple[int, int] | None = None  # (w, h)

    def write(self, annotated: np.ndarray) -> None:
        if self.writer is None:
            h, w = annotated.shape[:2]
            self.size = (w, h)
            self.writer = _open_writer(self.path, self.fps, self.size)
        h, w = annotated.shape[:2]
        if self.size is not None and (w, h) != self.size:
            annotated = cv2.resize(annotated, self.size)
        self.writer.write(annotated)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class ClipRecorder:
    """Writes MP4 clips covering ``alert.t - pre_s`` to ``alert.t + post_s``.

    Several clips may be open at once (alerts on different tracks close together).
    """

    def __init__(
        self,
        clips_dir: Path,
        pre_s: float,
        post_s: float,
        fps_provider: Callable[[], float],
    ) -> None:
        self._dir = Path(clips_dir)
        self._pre_s = pre_s
        self._post_s = post_s
        self._fps_provider = fps_provider
        self._buffer = FrameRingBuffer(pre_s)
        self._open: list[_OpenClip] = []

    def on_frame(self, frame: Frame, annotated: np.ndarray) -> None:
        self._buffer.push(frame, annotated)
        still_open: list[_OpenClip] = []
        error: Exception | None = None
        try:
            for clip in self._open:
                if frame.t > clip.end_t:
                    clip.close()
                    continue
                try:
                    clip.write(annotated)
                except Exception as exc:  # drop the broken clip, keep the others
                    clip.close()
                    error = error or exc
                    continue
                still_open.append(clip)
        finally:
            self._open = still_open
        if error is not None:
            raise error

    def start(self, alert: Alert) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{alert.camera_id}_{stamp}_t{alert.t:.1f}_track{alert.track_id}.mp4"
        path = self._dir / name
        fps = self._fps_provider()
        if fps <= 0:
            fps = FALLBACK_FPS
        clip = _OpenClip(path=path, end_t=alert.t + self._post_s, fps=fps)
        start_t = alert.t - self._pre_s
        for frame, annotated in self._buffer.frames():
            if start_t <= frame.t <= clip.end_t:
                clip.write(annotated)
        self._open.append(clip)
        return path

    def flush(self) -> None:
        """Finalize every still-open clip (e.g. the source ended)."""
        for clip in self._open:
            clip.close()
        self._open = []

    def close(self) -> None:
        """Release all resources; equivalent to :meth:`flush`."""
        self.flush()
