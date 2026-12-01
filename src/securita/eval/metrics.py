"""Event-level metrics, label files and the eval Markdown table.

Labels format (one JSON file per video)::

    {"video": "x.mp4", "events": [{"start": 4.0, "end": 6.5, "type": "CONCEALMENT"}]}

``video`` is relative to the JSON file's directory; normal-only videos use ``"events": []``.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

TOLERANCE_S = 2.0
TRUTH_TYPE = "CONCEALMENT"


@dataclass(frozen=True)
class MatchResult:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float


def _ratio(num: int, den: int) -> float:
    return 1.0 if den == 0 else num / den


def match_events(
    preds: list[float],
    truths: list[tuple[float, float]],
    tolerance: float = TOLERANCE_S,
) -> MatchResult:
    """Maximum matching of prediction times to truth intervals.

    A prediction matches a truth when it lies in ``[start - tolerance, end + tolerance]``.
    Each truth and each prediction is matched at most once. Predictions are taken in time
    order and each goes to the earliest-ending free truth that contains it, which is
    optimal for point-to-interval matching (nested intervals included). Precision/recall
    are 1.0 when their denominator is 0.
    """
    free = sorted(truths, key=lambda iv: (iv[1], iv[0]))
    tp = 0
    for t in sorted(preds):
        for i, (start, end) in enumerate(free):
            if start - tolerance <= t <= end + tolerance:
                del free[i]
                tp += 1
                break
    fp = len(preds) - tp
    fn = len(truths) - tp
    return MatchResult(tp, fp, fn, _ratio(tp, tp + fp), _ratio(tp, tp + fn))


def false_alarms_per_hour(fp: int, duration_s: float) -> float | None:
    """False alarms per hour, or None when the duration is zero (undefined)."""
    return fp / (duration_s / 3600.0) if duration_s > 0 else None


class LabelEvent(BaseModel):
    start: float
    end: float
    type: str

    @model_validator(mode="after")
    def _valid_interval(self) -> "LabelEvent":
        if self.start < 0 or self.end < 0:
            raise ValueError("start and end must not be negative")
        if self.start > self.end:
            raise ValueError("start must not be after end")
        return self


class LabelFile(BaseModel):
    video: str
    events: list[LabelEvent] = Field(default_factory=list)


@dataclass(frozen=True)
class LabeledVideo:
    video: Path
    events: list[LabelEvent]

    @property
    def truths(self) -> list[tuple[float, float]]:
        return [(e.start, e.end) for e in self.events if e.type == TRUTH_TYPE]


def load_labels(directory: Path) -> list[LabeledVideo]:
    """Parse every ``*.json`` in ``directory`` (sorted by name). Raises OSError/ValueError."""
    if not directory.is_dir():
        raise OSError(f"labels directory not found: {directory}")
    files = sorted(directory.glob("*.json"))
    if not files:
        raise ValueError(f"no *.json label files in {directory}")
    out: list[LabeledVideo] = []
    for path in files:
        try:
            label = LabelFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except ValueError as exc:  # JSONDecodeError and pydantic ValidationError
            raise ValueError(f"invalid label file {path}: {' '.join(str(exc).split())}") from exc
        out.append(LabeledVideo(path.parent / label.video, label.events))
    return out


@dataclass(frozen=True)
class VideoResult:
    name: str
    duration_s: float
    truths: int
    preds: int
    match: MatchResult


def aggregate(results: list[VideoResult]) -> VideoResult:
    tp = sum(r.match.tp for r in results)
    fp = sum(r.match.fp for r in results)
    fn = sum(r.match.fn for r in results)
    match = MatchResult(tp, fp, fn, _ratio(tp, tp + fp), _ratio(tp, tp + fn))
    return VideoResult(
        "TOTAL",
        sum(r.duration_s for r in results),
        sum(r.truths for r in results),
        sum(r.preds for r in results),
        match,
    )


_HEADER = (
    "video",
    "duration_s",
    "truths",
    "preds",
    "TP",
    "FP",
    "FN",
    "precision",
    "recall",
    "FA/h",
)


def format_eval_table(results: list[VideoResult]) -> str:
    rows = [*results, aggregate(results)]
    lines = [
        "| " + " | ".join(_HEADER) + " |",
        "|" + "|".join("---" for _ in _HEADER) + "|",
    ]
    for r in rows:
        m = r.match
        fa_h = false_alarms_per_hour(m.fp, r.duration_s)
        cells = (
            r.name,
            f"{r.duration_s:.1f}",
            str(r.truths),
            str(r.preds),
            str(m.tp),
            str(m.fp),
            str(m.fn),
            f"{m.precision:.2f}",
            f"{m.recall:.2f}",
            "n/a" if fa_h is None else f"{fa_h:.1f}",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
