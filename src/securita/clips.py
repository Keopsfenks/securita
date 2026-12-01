"""Pre-alert frame buffer and alert clip writer (H.264 MP4, else VP8 WebM, else mp4v MP4)."""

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
# (fourcc, file extension) in order of preference. Browsers play H.264 MP4 and VP8 WebM;
# mp4v (MPEG-4 Part 2) MP4 is a last resort that most browsers cannot play (download only).
CODECS: tuple[tuple[str, str], ...] = (("avc1", ".mp4"), ("VP80", ".webm"), ("mp4v", ".mp4"))
_log = logging.getLogger(__name__)
_warned: set[str] = set()


def _open_writer(stem: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    """Open a writer at ``stem`` + the extension of the first codec that opens.

    The extension follows the codec actually opened. H.264 is skipped for odd frame sizes
    (4:2:0 needs even dimensions; some Windows encoders hang on them). Falling back is
    logged once per codec.
    """
    w, h = size
    for i, (codec, ext) in enumerate(CODECS):
        if codec == "avc1" and (w % 2 or h % 2):
            continue
        path = stem.parent / (stem.name + ext)
        existed = path.exists()
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*codec), fps, size)
        if writer.isOpened():
            if i > 0 and codec not in _warned:
                _warned.add(codec)
                _log.warning("preferred clip codec unavailable; writing %s (%s) clips", codec, ext)
            return writer, path
        writer.release()
        if not existed:
            try:
                path.unlink(missing_ok=True)  # leftover of the failed attempt
            except OSError:
                pass
    raise RuntimeError(f"could not open a video writer for {stem}")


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
    writer: cv2.VideoWriter | None
    size: tuple[int, int]  # (w, h)

    def write(self, annotated: np.ndarray) -> None:
        if self.writer is None:
            raise RuntimeError(f"clip already closed: {self.path}")
        h, w = annotated.shape[:2]
        if (w, h) != self.size:
            annotated = cv2.resize(annotated, self.size)
        self.writer.write(annotated)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class ClipRecorder:
    """Writes clips covering ``alert.t - pre_s`` to ``alert.t + post_s``.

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
        """Open a clip for ``alert`` (pre-roll from the buffer) and return its path.

        The extension (.mp4 or .webm) depends on the codec that opened. Needs at least one
        buffered frame (``on_frame`` runs before alerts) to know the frame size.
        """
        frames = self._buffer.frames()
        if not frames:
            raise RuntimeError("no buffered frame to size the clip")
        self._dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = self._dir.resolve() / (
            f"{alert.camera_id}_{stamp}_t{alert.t:.1f}_track{alert.track_id}"
        )
        fps = self._fps_provider()
        if fps <= 0:
            fps = FALLBACK_FPS
        h, w = frames[-1][1].shape[:2]
        writer, path = _open_writer(stem, fps, (w, h))
        clip = _OpenClip(path=path, end_t=alert.t + self._post_s, writer=writer, size=(w, h))
        start_t = alert.t - self._pre_s
        try:
            for frame, annotated in frames:
                if start_t <= frame.t <= clip.end_t:
                    clip.write(annotated)
        except Exception:
            clip.close()  # never leak the writer
            raise
        self._open.append(clip)
        return path

    def extend(self, path: Path, new_end_t: float) -> bool:
        """Keep the open clip at ``path`` recording until at least ``new_end_t``.

        Returns False if that clip is no longer open (already finalized).
        """
        target = Path(path).resolve()
        for clip in self._open:
            if clip.path.resolve() == target:
                clip.end_t = max(clip.end_t, new_end_t)
                return True
        return False

    def flush(self) -> None:
        """Finalize every still-open clip (e.g. the source ended)."""
        for clip in self._open:
            clip.close()
        self._open = []

    def close(self) -> None:
        """Release all resources; equivalent to :meth:`flush`."""
        self.flush()
