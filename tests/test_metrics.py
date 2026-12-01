"""Evaluation metrics, labels, eval CLI and benchmark formatting."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from securita import cli
from securita.cli import app
from securita.config import AppConfig
from securita.eval import MatchResult, false_alarms_per_hour, match_events
from securita.eval.bench import BenchResult, format_bench_table, measure_fps
from securita.pose import PoseEstimator
from securita.types import PersonPose
from tests.synthetic import make_pose
from tests.test_pipeline import ScriptedEstimator, make_config_dict, write_video


def test_exact_hit() -> None:
    r = match_events([5.0], [(4.0, 6.0)])
    assert r == MatchResult(tp=1, fp=0, fn=0, precision=1.0, recall=1.0)


def test_within_tolerance() -> None:
    assert match_events([8.0], [(4.0, 6.0)]).tp == 1  # end + 2
    assert match_events([2.0], [(4.0, 6.0)]).tp == 1  # start - 2


def test_outside_tolerance_is_fp_and_fn() -> None:
    r = match_events([8.1], [(4.0, 6.0)])
    assert (r.tp, r.fp, r.fn) == (0, 1, 1)
    assert r.precision == 0.0 and r.recall == 0.0


def test_one_truth_matches_once() -> None:
    r = match_events([4.5, 5.0, 5.5], [(4.0, 6.0)])
    assert (r.tp, r.fp, r.fn) == (1, 2, 0)
    assert r.precision == pytest.approx(1 / 3) and r.recall == 1.0


def test_each_prediction_matches_once() -> None:
    r = match_events([5.0], [(4.0, 5.0), (5.5, 6.0)])
    assert (r.tp, r.fp, r.fn) == (1, 0, 1)


def test_nested_truths_matched_optimally() -> None:
    # Sorting by start would give 4.5 to the long truth and leave 9.0 unmatched.
    r = match_events([4.5, 9.0], [(0.0, 10.0), (4.0, 5.0)])
    assert (r.tp, r.fp, r.fn) == (2, 0, 0)


def test_empty_preds_and_truths() -> None:
    r = match_events([], [])
    assert (r.tp, r.fp, r.fn, r.precision, r.recall) == (0, 0, 0, 1.0, 1.0)
    assert match_events([], [(1.0, 2.0)]).recall == 0.0
    assert match_events([1.0], []).precision == 0.0


def test_false_alarms_per_hour() -> None:
    assert false_alarms_per_hour(3, 1800.0) == pytest.approx(6.0)
    assert false_alarms_per_hour(0, 100.0) == 0.0
    assert false_alarms_per_hour(2, 0.0) is None


def test_eval_table_prints_na_for_zero_duration() -> None:
    from securita.eval.metrics import VideoResult, format_eval_table

    table = format_eval_table([VideoResult("empty.mp4", 0.0, 0, 1, match_events([1.0], []))])
    rows = [ln for ln in table.splitlines() if ln.startswith("| empty.mp4")]
    assert rows[0].rstrip(" |").endswith("n/a")


@pytest.mark.parametrize(
    "event",
    [
        {"start": 5.0, "end": 4.0, "type": "CONCEALMENT"},
        {"start": -1.0, "end": 4.0, "type": "CONCEALMENT"},
        {"start": 1.0, "end": -0.5, "type": "CONCEALMENT"},
    ],
)
def test_label_validator_rejects_bad_intervals(tmp_path: Path, event: dict) -> None:
    from securita.eval.metrics import load_labels

    (tmp_path / "a.json").write_text(
        json.dumps({"video": "a.mp4", "events": [event]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid label file"):
        load_labels(tmp_path)


# -- eval CLI -------------------------------------------------------------


class NoAlertEstimator:
    def estimate(self, image: np.ndarray) -> list[PersonPose]:
        return [make_pose()]


def _label(directory: Path, name: str, events: list[dict[str, object]]) -> None:
    write_video(directory / f"{name}.mp4")
    (directory / f"{name}.json").write_text(
        json.dumps({"video": f"{name}.mp4", "events": events}), encoding="utf-8"
    )


def _config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(make_config_dict(tmp_path, tmp_path / "unused.mp4")), encoding="utf-8"
    )
    return path


def test_cli_eval_total_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    conceal = {"start": 2.0, "end": 3.5, "type": "CONCEALMENT"}
    _label(labels, "hit", [conceal])  # alert ~2.8 -> TP
    _label(labels, "fp", [])  # alert, no truth -> FP
    _label(labels, "miss", [conceal])  # no alert -> FN
    _label(labels, "other", [{"start": 2.0, "end": 3.5, "type": "EXIT"}])  # type ignored
    cfg_path = _config_file(tmp_path)

    def factory(config: AppConfig) -> PoseEstimator:
        source = config.cameras[0].source
        if "miss" in source or "other" in source:
            return NoAlertEstimator()
        return ScriptedEstimator(2.0)

    monkeypatch.setattr(cli, "_make_estimator", factory)
    result = CliRunner().invoke(app, ["eval", "--labels", str(labels), "--config", str(cfg_path)])
    assert result.exit_code == 0, result.output
    rows = [
        [c.strip() for c in ln.strip("|").split("|")]
        for ln in result.output.splitlines()
        if ln.startswith("|")
    ]
    assert rows[0][:2] == ["video", "duration_s"]
    assert [r[0] for r in rows[2:]] == ["fp.mp4", "hit.mp4", "miss.mp4", "other.mp4", "TOTAL"]
    total = dict(zip(rows[0], rows[-1], strict=True))
    assert (total["truths"], total["preds"]) == ("2", "2")
    assert (total["TP"], total["FP"], total["FN"]) == ("1", "1", "1")
    assert (total["precision"], total["recall"]) == ("0.50", "0.50")
    assert float(total["duration_s"]) == pytest.approx(23.6, abs=0.5)
    assert float(total["FA/h"]) == pytest.approx(1 / (23.6 / 3600), rel=0.05)


def test_cli_eval_bad_labels_dir_exits_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["eval", "--labels", str(tmp_path / "nope"), "--config", str(_config_file(tmp_path))],
    )
    assert result.exit_code == 2
    assert "Traceback" not in result.output


# -- bench ----------------------------------------------------------------


def test_measure_fps_and_table(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    write_video(video, seconds=3)  # 30 frames
    made: list[tuple[str, str]] = []

    def factory(mode: str, device: str) -> PoseEstimator:
        made.append((mode, device))
        return NoAlertEstimator()

    results = [
        measure_fps(factory, str(video), mode, "cpu", frames=200)
        for mode in ("lightweight", "balanced")
    ]
    assert made == [("lightweight", "cpu"), ("balanced", "cpu")]
    assert all(r.frames == 20 and r.requested == 200 and r.mean_fps > 0 for r in results)
    table = format_bench_table(results)
    lines = table.splitlines()
    assert lines[0] == "| mode | device | frames | mean_fps |"
    assert lines[2].startswith("| lightweight | cpu | 20 |")
    assert "only 20 of 200" in table


def test_format_bench_table_full_run_has_no_note() -> None:
    table = format_bench_table([BenchResult("balanced", "cpu", 200, 200, 12.345)])
    assert table.splitlines()[2] == "| balanced | cpu | 200 | 12.3 |"
    assert "only" not in table


def test_cli_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "v.mp4"
    write_video(video, seconds=3)
    monkeypatch.setattr(cli, "_bench_estimator", lambda mode, device: NoAlertEstimator())
    result = CliRunner().invoke(
        app, ["bench", "--video", str(video), "--modes", "lightweight,balanced", "--devices", "cpu"]
    )
    assert result.exit_code == 0, result.output
    assert "| lightweight | cpu | 20 |" in result.output
    assert "| balanced | cpu | 20 |" in result.output
    bad = CliRunner().invoke(app, ["bench", "--video", str(video), "--modes", "turbo"])
    assert bad.exit_code == 2
