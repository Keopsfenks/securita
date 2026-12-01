"""Command line interface: ``securita run`` and ``securita purge``."""

import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from pydantic import ValidationError

from securita.config import AppConfig, load_config
from securita.pipeline import Pipeline
from securita.pose import PoseEstimator, RtmlibPoseEstimator
from securita.sources import open_source
from securita.store import AlertStore
from securita.types import Alert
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
        return store.purge_older_than(config.storage.retention_days)


@app.callback()
def main() -> None:
    """Securita command line."""


@app.command()
def run(
    config: ConfigOpt,
    camera: Annotated[str, typer.Option("--camera", help="Camera id from the config.")],
    show: Annotated[bool, typer.Option("--show", help="Display frames; press q to quit.")] = False,
) -> None:
    """Process one camera, printing a line per alert."""
    cfg = _load(config)
    if camera not in {c.id for c in cfg.cameras}:
        known = ", ".join(c.id for c in cfg.cameras) or "none"
        typer.echo(f"Unknown camera id {camera!r} (configured: {known})", err=True)
        raise typer.Exit(code=2)
    _utf8_stdout()
    _purge(cfg)
    try:
        pipeline = Pipeline(cfg, camera, estimator=_make_estimator(cfg))
        pipeline.run(show=show, on_alert=lambda a, p: typer.echo(format_alert(a, p)))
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
