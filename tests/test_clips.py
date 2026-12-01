from pathlib import Path

import cv2
import numpy as np
import pytest

from securita.clips import ClipRecorder, FrameRingBuffer
from securita.types import Alert, AlertLevel, EventType, Frame

W, H = 64, 48


def _frame(i: int, t: float) -> tuple[Frame, np.ndarray]:
    img = np.full((H, W, 3), (i * 7) % 256, dtype=np.uint8)
    return Frame(index=i, t=t, image=img), img.copy()


def _alert(t: float, track_id: int = 1) -> Alert:
    return Alert("cam", track_id, t, AlertLevel.MEDIUM, 0.5, (EventType.CONCEALMENT,))


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def test_ring_buffer_time_window_at_varying_fps() -> None:
    buf = FrameRingBuffer(pre_s=5.0)
    i = 0
    t = 0.0
    for _ in range(50):  # 10 s at 5 FPS
        buf.push(*_frame(i, t))
        i += 1
        t += 0.2
    for _ in range(300):  # 10 s at 30 FPS
        buf.push(*_frame(i, t))
        i += 1
        t += 1 / 30
    latest = buf.frames()[-1][0].t
    ts = [f.t for f, _ in buf.frames()]
    assert min(ts) >= latest - 5.0
    assert ts == sorted(ts)
    # window still full: oldest kept frame is within one frame interval of the cutoff
    assert min(ts) - (latest - 5.0) < 0.05
    assert 140 <= len(ts) <= 152


def test_clip_written_with_expected_duration(tmp_path: Path) -> None:
    fps = 10.0
    rec = ClipRecorder(tmp_path / "clips", pre_s=5.0, post_s=5.0, fps_provider=lambda: fps)
    path: Path | None = None
    for i in range(200):
        t = i / fps
        f, a = _frame(i, t)
        rec.on_frame(f, a)
        if i == 100:
            path = rec.start(_alert(10.0))
    assert path is not None
    assert path.exists()
    assert path.name.startswith("cam_") and "_t10.0_track1." in path.name
    assert path.suffix in (".mp4", ".webm")
    n = _count_frames(path)
    assert abs(n - fps * 10) <= fps * 10 * 0.1


def test_flush_finalizes_open_clip(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path, pre_s=2.0, post_s=5.0, fps_provider=lambda: 10.0)
    path: Path | None = None
    for i in range(50):
        f, a = _frame(i, i / 10.0)
        rec.on_frame(f, a)
        if i == 30:
            path = rec.start(_alert(3.0))
    assert path is not None
    rec.flush()
    # frames t in [1.0, 4.9]: 40 frames
    assert abs(_count_frames(path) - 40) <= 4


def test_concurrent_clips_and_fps_fallback(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path, pre_s=1.0, post_s=1.0, fps_provider=lambda: 0.0)
    paths: list[Path] = []
    for i in range(60):
        f, a = _frame(i, i / 10.0)
        rec.on_frame(f, a)
        if i == 20:
            paths.append(rec.start(_alert(2.0, track_id=1)))
        if i == 22:
            paths.append(rec.start(_alert(2.2, track_id=2)))
    rec.flush()
    assert len(set(paths)) == 2
    assert all(p.exists() and _count_frames(p) > 0 for p in paths)


def test_mismatched_frame_size_is_resized(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path, pre_s=1.0, post_s=1.0, fps_provider=lambda: 10.0)
    path: Path | None = None
    for i in range(30):
        f, a = _frame(i, i / 10.0)
        if i >= 15:
            a = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
        rec.on_frame(f, a)
        if i == 10:
            path = rec.start(_alert(1.0))
    rec.close()
    assert path is not None
    cap = cv2.VideoCapture(str(path))
    ok, img = cap.read()
    cap.release()
    assert ok and img.shape[:2] == (H, W)
    assert _count_frames(path) > 10


def test_unopenable_writer_raises(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path / "d", pre_s=1.0, post_s=1.0, fps_provider=lambda: 10.0)
    f, a = _frame(0, 0.0)
    rec.on_frame(f, a)
    (tmp_path / "d").mkdir(exist_ok=True)
    import shutil

    shutil.rmtree(tmp_path / "d")
    (tmp_path / "d").write_bytes(b"not a dir")  # clips_dir is a file -> mkdir fails
    with pytest.raises((RuntimeError, OSError)):
        rec.start(_alert(0.0))


def _fake_writer_cls(failing: set[str], opened: list[str], writes_fail: bool = False):
    class FakeWriter:
        released = 0

        def __init__(self, path, fourcc, fps, size) -> None:
            self.tag = fourcc
            self.path = path
            opened.append(fourcc)

        def isOpened(self) -> bool:  # noqa: N802
            return self.tag not in failing

        def release(self) -> None:
            FakeWriter.released += 1

        def write(self, img) -> None:
            if writes_fail:
                raise OSError("disk full")

        @staticmethod
        def fourcc(*chars: str) -> str:
            return "".join(chars)

    return FakeWriter


def _recorder_with_frame(tmp_path: Path, size: tuple[int, int] = (W, H)) -> ClipRecorder:
    rec = ClipRecorder(tmp_path, pre_s=1.0, post_s=1.0, fps_provider=lambda: 10.0)
    img = np.zeros((size[1], size[0], 3), np.uint8)
    rec.on_frame(Frame(0, 0.0, img), img)
    return rec


def test_codec_falls_back_to_vp8_webm(tmp_path, monkeypatch, caplog) -> None:
    import securita.clips as clips

    opened: list[str] = []
    monkeypatch.setattr(clips.cv2, "VideoWriter", _fake_writer_cls({"avc1"}, opened))
    monkeypatch.setattr(clips, "_warned", set())
    rec = _recorder_with_frame(tmp_path)
    with caplog.at_level("WARNING"):
        path = rec.start(_alert(0.0))
    assert opened == ["avc1", "VP80"]
    assert path.suffix == ".webm"
    assert any("VP80" in r.message for r in caplog.records)


def test_codec_falls_back_to_mp4v(tmp_path, monkeypatch, caplog) -> None:
    import securita.clips as clips

    opened: list[str] = []
    monkeypatch.setattr(clips.cv2, "VideoWriter", _fake_writer_cls({"avc1", "VP80"}, opened))
    monkeypatch.setattr(clips, "_warned", set())
    rec = _recorder_with_frame(tmp_path)
    with caplog.at_level("WARNING"):
        path = rec.start(_alert(0.0))
    assert opened == ["avc1", "VP80", "mp4v"]
    assert path.suffix == ".mp4"
    assert any("mp4v" in r.message for r in caplog.records)


def test_odd_frame_size_skips_h264(tmp_path, monkeypatch) -> None:
    import securita.clips as clips

    opened: list[str] = []
    monkeypatch.setattr(clips.cv2, "VideoWriter", _fake_writer_cls(set(), opened))
    rec = _recorder_with_frame(tmp_path, size=(W + 1, H))
    assert rec.start(_alert(0.0)).suffix == ".webm"
    assert opened == ["VP80"]


def test_no_codec_opens_raises(tmp_path, monkeypatch) -> None:
    import securita.clips as clips

    opened: list[str] = []
    monkeypatch.setattr(
        clips.cv2, "VideoWriter", _fake_writer_cls({"avc1", "VP80", "mp4v"}, opened)
    )
    rec = _recorder_with_frame(tmp_path)
    with pytest.raises(RuntimeError):
        rec.start(_alert(0.0))


def test_failed_first_write_releases_writer(tmp_path, monkeypatch) -> None:
    import securita.clips as clips

    opened: list[str] = []
    fake = _fake_writer_cls(set(), opened, writes_fail=True)
    monkeypatch.setattr(clips.cv2, "VideoWriter", fake)
    rec = _recorder_with_frame(tmp_path)
    with pytest.raises(OSError):
        rec.start(_alert(0.0))
    assert fake.released == 1
    rec.flush()
    assert fake.released == 1  # nothing left open


def test_start_without_buffered_frames_raises(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path, pre_s=1.0, post_s=1.0, fps_provider=lambda: 10.0)
    with pytest.raises(RuntimeError):
        rec.start(_alert(0.0))


def test_extend_open_clip_and_closed_clip(tmp_path: Path) -> None:
    rec = ClipRecorder(tmp_path, pre_s=1.0, post_s=1.0, fps_provider=lambda: 10.0)
    path: Path | None = None
    for i in range(60):
        f, a = _frame(i, i / 10.0)
        rec.on_frame(f, a)
        if i == 10:
            path = rec.start(_alert(1.0))  # would end at 2.0
            assert rec.extend(path, 4.0)
            assert rec.extend(path, 3.0)  # never shortens
    assert path is not None
    assert not rec.extend(path, 9.0)  # closed by now
    rec.flush()
    # frames t in [0.0, 4.0]: 41 frames
    assert abs(_count_frames(path) - 41) <= 3
