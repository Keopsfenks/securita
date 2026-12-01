"""Pose + tracker throughput benchmark."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from securita.pose import PoseEstimator
from securita.sources import open_source
from securita.tracking import PersonTracker

WARMUP_FRAMES = 10
TRACKER_FRAME_RATE = 15

EstimatorFactory = Callable[[str, str], PoseEstimator]


@dataclass(frozen=True)
class BenchResult:
    mode: str
    device: str
    frames: int  # frames actually measured (after warm-up)
    requested: int
    mean_fps: float


def measure_fps(
    factory: EstimatorFactory,
    video: str,
    mode: str,
    device: str,
    frames: int = 200,
    warmup: int = WARMUP_FRAMES,
) -> BenchResult:
    """Mean FPS of ``estimate`` + ``tracker.update`` over ``frames`` frames after warm-up.

    Decoding time is excluded. Fewer frames are measured if the video is shorter.
    """
    estimator = factory(mode, device)
    tracker = PersonTracker(frame_rate=TRACKER_FRAME_RATE)
    measured = 0
    elapsed = 0.0
    with open_source(video) as source:
        for i, frame in enumerate(source):
            if i >= warmup + frames:
                break
            start = time.perf_counter()
            poses = estimator.estimate(frame.image)
            tracker.update(poses, frame.t)
            took = time.perf_counter() - start
            if i >= warmup:
                measured += 1
                elapsed += took
    fps = measured / elapsed if elapsed > 0 else 0.0
    return BenchResult(mode, device, measured, frames, fps)


def format_bench_table(results: list[BenchResult]) -> str:
    lines = ["| mode | device | frames | mean_fps |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.mode} | {r.device} | {r.frames} | {r.mean_fps:.1f} |")
    short = sorted({(r.frames, r.requested) for r in results if r.frames < r.requested})
    for frames, requested in short:
        lines.append("")
        lines.append(
            f"Note: video had only {frames} of {requested} requested frames after warm-up."
        )
    return "\n".join(lines)
