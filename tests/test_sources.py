import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from securita.sources import SourceKind, open_source, parse_spec

_IMG = np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


def test_file_source_timestamps(video_path: Path) -> None:
    with open_source(str(video_path)) as src:
        frames = list(src)
    assert len(frames) == 20
    ts = [f.t for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert ts[-1] == pytest.approx(1.9, abs=0.15)
    assert [f.index for f in frames] == list(range(20))
    assert frames[0].image.shape == (48, 64, 3)


def test_file_source_stops_at_eof(video_path: Path) -> None:
    src = open_source(str(video_path))
    frames = list(src)
    assert frames
    with pytest.raises(StopIteration):
        next(src)
    src.close()


def test_missing_file_raises(tmp_path: Path) -> None:
    missing = str(tmp_path / "nope.mp4")
    with pytest.raises(FileNotFoundError, match="nope.mp4"):
        open_source(missing)


class FakeCapture:
    def __init__(
        self,
        reads: list[bool],
        props: dict[int, float] | None = None,
        opened: bool = True,
    ) -> None:
        self._reads = list(reads)
        self._props = props or {}
        self._opened = opened
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._reads:
            return False, None
        ok = self._reads.pop(0)
        return (True, _IMG) if ok else (False, None)

    def get(self, prop: int) -> float:
        return self._props.get(prop, 0.0)

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_spec_parsing() -> None:
    assert parse_spec("0") == (SourceKind.WEBCAM, 0)
    assert parse_spec("12") == (SourceKind.WEBCAM, 12)
    assert parse_spec("rtsp://x") == (SourceKind.RTSP, "rtsp://x")
    assert parse_spec("rtsps://x/y")[0] is SourceKind.RTSP
    assert parse_spec("http://cam/stream")[0] is SourceKind.RTSP
    assert parse_spec("https://cam/stream")[0] is SourceKind.RTSP
    assert parse_spec("video.mp4") == (SourceKind.FILE, "video.mp4")
    assert parse_spec("0.mp4")[0] is SourceKind.FILE


def test_webcam_uses_int_index_and_clock() -> None:
    targets: list[object] = []
    ticks = iter([100.0, 100.5, 101.0])

    def factory(target: str | int) -> FakeCapture:
        targets.append(target)
        return FakeCapture([True, True])

    src = open_source("0", capture_factory=factory, clock=lambda: next(ticks))
    frames = list(src)
    assert targets == [0]
    assert [f.t for f in frames] == [0.5, 1.0]  # minus start (first tick)


def test_webcam_failure_stops_without_reconnect() -> None:
    sleeps: list[float] = []
    src = open_source(
        "0",
        capture_factory=lambda _t: FakeCapture([True, False]),
        sleep=sleeps.append,
    )
    assert len(list(src)) == 1
    assert sleeps == []


def _clock_counter(step: float = 0.1) -> Callable[[], float]:
    state = {"t": 0.0}

    def clock() -> float:
        state["t"] += step
        return state["t"]

    return clock


def test_rtsp_reconnect_backoff() -> None:
    # Single read script shared across captures: fail, fail, fail, ok, ok, then EOF-ish.
    script = [False, False, False, True, True]
    created: list[FakeCapture] = []

    def factory(target: str | int) -> FakeCapture:
        cap = _ScriptCapture(script)
        created.append(cap)
        return cap

    sleeps: list[float] = []
    src = open_source(
        "rtsp://cam/1",
        capture_factory=factory,
        sleep=sleeps.append,
        max_retries=3,
        clock=_clock_counter(),
    )
    frames = []
    for f in src:
        frames.append(f)
    assert sleeps[:3] == [1, 2, 4]
    assert len(frames) == 2
    assert frames[1].t > frames[0].t > 0  # timestamps keep going after reconnect
    assert all(c.released for c in created[:-1])


def _shared_read(script: list[bool]) -> tuple[bool, np.ndarray | None]:
    if not script:
        return False, None
    ok = script.pop(0)
    return (True, _IMG) if ok else (False, None)


def test_rtsp_backoff_capped_and_gives_up() -> None:
    sleeps: list[float] = []
    src = open_source(
        "rtsp://cam/1",
        capture_factory=lambda _t: FakeCapture([]),
        sleep=sleeps.append,
        max_retries=8,
    )
    assert list(src) == []
    assert sleeps == [1, 2, 4, 8, 16, 30, 30, 30]


def test_rtsp_retry_counter_resets_after_good_frame() -> None:
    script = [False, True, False, True]
    sleeps: list[float] = []
    src = open_source(
        "rtsp://cam/1",
        capture_factory=lambda _t: _ScriptCapture(script),
        sleep=sleeps.append,
        max_retries=1,
        clock=_clock_counter(),
    )
    assert len(list(src)) == 2
    assert sleeps[:2] == [1, 1]


class _ScriptCapture(FakeCapture):
    def __init__(self, script: list[bool]) -> None:
        super().__init__([])
        self._script = script

    def read(self) -> tuple[bool, np.ndarray | None]:
        return _shared_read(self._script)


def test_rtsp_reconnect_when_open_fails() -> None:
    opens = {"n": 0}

    def factory(_t: str | int) -> FakeCapture:
        opens["n"] += 1
        if opens["n"] == 3:
            return FakeCapture([True])
        return FakeCapture([], opened=False)

    sleeps: list[float] = []
    src = open_source("rtsp://cam/1", capture_factory=factory, sleep=sleeps.append, max_retries=5)
    assert len(list(src)) == 1
    assert sleeps[:2] == [1, 2]


def test_file_timestamps_fall_back_when_pos_msec_is_zero(tmp_path: Path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    props = {int(cv2.CAP_PROP_POS_MSEC): 0.0, int(cv2.CAP_PROP_FPS): 10.0}
    src = open_source(str(p), capture_factory=lambda _t: FakeCapture([True] * 5, props))
    ts = [f.t for f in src]
    assert ts == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


def test_file_timestamps_fall_back_to_30fps_when_fps_nan(tmp_path: Path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")
    props = {int(cv2.CAP_PROP_POS_MSEC): 0.0, int(cv2.CAP_PROP_FPS): math.nan}
    src = open_source(str(p), capture_factory=lambda _t: FakeCapture([True] * 3, props))
    assert [f.t for f in src] == pytest.approx([0.0, 1 / 30, 2 / 30])


def test_measured_fps(video_path: Path) -> None:
    src = open_source(str(video_path))
    assert src.measured_fps == 0.0
    next(src)
    assert src.measured_fps == 0.0
    for _ in src:
        pass
    assert src.measured_fps == pytest.approx(10.0, rel=0.1)
    src.close()


def test_close_releases_and_stops() -> None:
    cap = FakeCapture([True, True, True])
    src = open_source("0", capture_factory=lambda _t: cap)
    next(src)
    src.close()
    assert cap.released
    with pytest.raises(StopIteration):
        next(src)
    src.close()  # idempotent


def test_file_t_never_goes_backwards_after_pos_msec_stall(tmp_path: Path) -> None:
    p = tmp_path / "x.mp4"
    p.write_bytes(b"x")

    class PosCapture(FakeCapture):
        def __init__(self) -> None:
            super().__init__([True] * 6, {int(cv2.CAP_PROP_FPS): 10.0})
            self._pos = iter([0.0, 500.0, 1000.0, 1000.0, 1000.0, 1000.0])

        def get(self, prop: int) -> float:
            if prop == int(cv2.CAP_PROP_POS_MSEC):
                return next(self._pos)
            return super().get(prop)

    ts = [f.t for f in open_source(str(p), capture_factory=lambda _t: PosCapture())]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert ts[:3] == pytest.approx([0.0, 0.5, 1.0])
    assert ts[3:] == pytest.approx([1.1, 1.2, 1.3])


def test_live_t_strictly_increasing_with_repeated_clock() -> None:
    ticks = iter([5.0, 5.0, 5.0, 5.0, 5.2])
    src = open_source(
        "0", capture_factory=lambda _t: FakeCapture([True] * 3), clock=lambda: next(ticks)
    )
    ts = [f.t for f in src]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))


def test_rtsp_factory_exception_counts_as_failed_attempt() -> None:
    calls = {"n": 0}

    def factory(_t: str | int) -> FakeCapture:
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeCapture([], opened=False)
        if calls["n"] == 2:
            raise OSError("boom")
        if calls["n"] == 3:
            return FakeCapture([True])
        return FakeCapture([], opened=False)

    sleeps: list[float] = []
    src = open_source("rtsp://cam/1", capture_factory=factory, sleep=sleeps.append, max_retries=5)
    assert len(list(src)) == 1
    assert sleeps[:2] == [1, 2]
