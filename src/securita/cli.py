"""Command line interface: ``securita run`` and ``securita purge``."""

import logging
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import uvicorn
import yaml
from fastapi import FastAPI
from pydantic import ValidationError

from securita.config import AppConfig, load_config
from securita.eval.bench import BenchResult, format_bench_table, measure_fps
from securita.eval.metrics import VideoResult, format_eval_table, load_labels, match_events
from securita.notify import build_notifier
from securita.pipeline import Pipeline
from securita.pose import PoseEstimator, RtmlibPoseEstimator
from securita.sources import open_source
from securita.store import AlertStore
from securita.types import Alert
from securita.web.app import create_app
from securita.zone_editor import apply_zones, run_zone_editor, write_reference_frame

app = typer.Typer(
    help="Securita: flags suspicious behavior from store cameras.", no_args_is_help=True
)

ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to the YAML config.")]


def _make_estimator(config: AppConfig) -> PoseEstimator:
    return RtmlibPoseEstimator(config.pose.mode, config.pose.device)


def _utf8_stdout() -> None:
    """Alert lines contain an em dash; make legacy Windows consoles cope."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def format_alert(alert: Alert, clip_path: Path | None) -> str:
    clip = clip_path if clip_path is not None else "(no clip)"
    reasons = ",".join(r.name for r in alert.reasons)
    return (
        f"[{alert.camera_id}] t={alert.t:.1f}s track #{alert.track_id} "
        f"{alert.level.value.upper()} {alert.score:.2f} "
        f"suspicious behavior — review ({reasons}) -> {clip}"
    )


def _print_alert(alert: Alert, clip_path: Path | None, is_upgrade: bool) -> None:
    line = format_alert(alert, clip_path)
    typer.echo(f"  ↑ upgrade {line}" if is_upgrade else line)


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code=2)


def _load(path: Path) -> AppConfig:
    try:
        return load_config(path)
    except OSError as exc:
        _fail(f"error: cannot read config {path}: {exc.strerror or exc}")
    except yaml.YAMLError as exc:
        _fail(f"error: invalid YAML in {path}: {' '.join(str(exc).split())}")
    except ValidationError as exc:
        first = exc.errors()[0]
        _fail(f"error: invalid config {path}: {first['loc']}: {first['msg']}")


def _purge(config: AppConfig) -> int:
    with AlertStore(Path(config.storage.db_path)) as store:
        return store.purge_older_than(
            config.storage.retention_days, clips_dir=Path(config.storage.clips_dir)
        )


@app.callback()
def main() -> None:
    """Securita command line."""


@app.command()
def run(
    config: ConfigOpt,
    camera: Annotated[str, typer.Option("--camera", help="Camera id from the config.")],
    show: Annotated[bool, typer.Option("--show", help="Display frames; press q to quit.")] = False,
    debug: Annotated[
        bool, typer.Option("--debug", help="Log securita debug messages (e.g. item reads).")
    ] = False,
) -> None:
    """Process one camera, printing a line per alert."""
    if debug:
        logging.basicConfig(format="%(asctime)s %(name)s %(levelname)s %(message)s")
        logging.getLogger("securita").setLevel(logging.DEBUG)
    cfg = _load(config)
    if camera not in {c.id for c in cfg.cameras}:
        known = ", ".join(c.id for c in cfg.cameras) or "none"
        typer.echo(f"Unknown camera id {camera!r} (configured: {known})", err=True)
        raise typer.Exit(code=2)
    _utf8_stdout()
    _purge(cfg)
    try:
        pipeline = Pipeline(
            cfg, camera, estimator=_make_estimator(cfg), notifier=build_notifier(cfg)
        )
        pipeline.run(show=show, on_alert=_print_alert)
    except (OSError, RuntimeError) as exc:  # missing/unopenable source, model load failure
        _fail(f"error: {exc}")


@app.command()
def purge(config: ConfigOpt) -> None:
    """Delete alerts (and clips) older than storage.retention_days."""
    typer.echo(str(_purge(_load(config))))


@app.command()
def zones(
    config: ConfigOpt,
    camera: Annotated[str, typer.Option("--camera", help="Camera id from the config.")],
    save_frame: Annotated[
        bool,
        typer.Option("--save-frame", help="Also write data/zones_<camera>.png for the docs."),
    ] = False,
) -> None:
    """Draw zone polygons on the camera's first frame and save them to the config."""
    cfg = _load(config)
    cam = next((c for c in cfg.cameras if c.id == camera), None)
    if cam is None:
        known = ", ".join(c.id for c in cfg.cameras) or "none"
        _fail(f"Unknown camera id {camera!r} (configured: {known})")
    try:
        with open_source(cam.source, max_retries=3) as src:
            frame = next(src, None)
    except (OSError, RuntimeError) as exc:  # missing/unopenable source
        _fail(f"error: {exc}")
    if frame is None:
        _fail(f"error: could not read a frame from camera {camera!r}")
    if save_frame:
        out = Path("data") / f"zones_{camera}.png"
        write_reference_frame(frame.image, out)
        typer.echo(f"wrote {out}")
    result = run_zone_editor(frame.image, cam.zones, window=f"securita zones: {camera}")
    if result is None:
        typer.echo("quit without saving")
        return
    try:
        apply_zones(config, camera, result)
    except (OSError, ValidationError) as exc:
        _fail(f"error: cannot save zones to {config}: {exc}")
    typer.echo(f"saved {len(result)} zone(s) for camera {camera!r} to {config}")


def _serve(app: FastAPI, host: str, port: int) -> None:
    uvicorn.run(app, host=host, port=port)


@app.command()
def web(config: ConfigOpt) -> None:
    """Serve the local alert review panel on web.host:web.port."""
    cfg = _load(config)
    typer.echo(f"Review panel: http://{cfg.web.host}:{cfg.web.port}")
    _serve(create_app(cfg), cfg.web.host, cfg.web.port)


def _bench_estimator(mode: str, device: str) -> PoseEstimator:
    return RtmlibPoseEstimator(mode, device)


_MODES = ("lightweight", "balanced", "performance")
_DEVICES = ("cpu", "cuda")


@app.command(name="eval")
def eval_(
    labels: Annotated[Path, typer.Option("--labels", help="Directory of label *.json files.")],
    config: ConfigOpt,
    camera: Annotated[
        str | None, typer.Option("--camera", help="Camera id whose zones to use (default: first).")
    ] = None,
) -> None:
    """Run the pipeline (no clips, no DB) on labeled videos and print a Markdown table."""
    cfg = _load(config)
    if not cfg.cameras:
        _fail(f"error: no cameras configured in {config}")
    cam_id = camera if camera is not None else cfg.cameras[0].id
    if cam_id not in {c.id for c in cfg.cameras}:
        known = ", ".join(c.id for c in cfg.cameras)
        _fail(f"Unknown camera id {cam_id!r} (configured: {known})")
    try:
        videos = load_labels(labels)
    except (OSError, ValueError) as exc:
        _fail(f"error: {exc}")
    results: list[VideoResult] = []
    for item in videos:
        run_cfg = cfg.model_copy(deep=True)
        for cam in run_cfg.cameras:
            if cam.id == cam_id:
                cam.source = str(item.video)
        preds: list[float] = []

        def collect(
            alert: Alert, clip: Path | None, is_upgrade: bool, sink: list[float] = preds
        ) -> None:
            if not is_upgrade:
                sink.append(alert.t)

        pipeline = Pipeline(run_cfg, cam_id, estimator=_make_estimator(run_cfg), dry_run=True)
        try:
            pipeline.run(on_alert=collect)
        except (OSError, RuntimeError) as exc:
            _fail(f"error: {item.video}: {exc}")
        truths = item.truths
        match = match_events(preds, truths)
        results.append(
            VideoResult(item.video.name, pipeline.last_t, len(truths), len(preds), match)
        )
    typer.echo(format_eval_table(results))


@app.command()
def bench(
    video: Annotated[Path, typer.Option("--video", help="Video file to benchmark on.")],
    modes: Annotated[
        str, typer.Option("--modes", help="Comma-separated pose modes.")
    ] = "lightweight,balanced",
    devices: Annotated[str, typer.Option("--devices", help="Comma-separated devices.")] = "cpu",
    frames: Annotated[int, typer.Option("--frames", min=1, help="Frames to time.")] = 200,
) -> None:
    """Measure pose estimation + tracking FPS and print a Markdown table."""
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    device_list = [d.strip() for d in devices.split(",") if d.strip()]
    for m in mode_list:
        if m not in _MODES:
            _fail(f"error: unknown mode {m!r} (choose from {', '.join(_MODES)})")
    for d in device_list:
        if d not in _DEVICES:
            _fail(f"error: unknown device {d!r} (choose from {', '.join(_DEVICES)})")
    if not mode_list or not device_list:
        _fail("error: --modes and --devices must not be empty")
    results: list[BenchResult] = []
    try:
        for m in mode_list:
            for d in device_list:
                results.append(measure_fps(_bench_estimator, str(video), m, d, frames=frames))
    except (OSError, RuntimeError) as exc:
        _fail(f"error: {exc}")
    typer.echo(format_bench_table(results))
