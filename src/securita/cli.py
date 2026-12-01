"""Command line interface: ``securita run`` and ``securita purge``."""

import sys
from pathlib import Path
from typing import Annotated

import typer

from securita.config import AppConfig, load_config
from securita.pipeline import Pipeline
from securita.pose import PoseEstimator, RtmlibPoseEstimator
from securita.store import AlertStore
from securita.types import Alert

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


def format_alert(alert: Alert, clip_path: Path) -> str:
    reasons = ",".join(r.name for r in alert.reasons)
    return (
        f"[{alert.camera_id}] t={alert.t:.1f}s track #{alert.track_id} "
        f"{alert.level.value.upper()} {alert.score:.2f} "
        f"suspicious behavior — review ({reasons}) -> {clip_path}"
    )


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
    cfg = load_config(config)
    if camera not in {c.id for c in cfg.cameras}:
        known = ", ".join(c.id for c in cfg.cameras) or "none"
        typer.echo(f"Unknown camera id {camera!r} (configured: {known})", err=True)
        raise typer.Exit(code=2)
    _utf8_stdout()
    _purge(cfg)
    pipeline = Pipeline(cfg, camera, estimator=_make_estimator(cfg))
    pipeline.run(show=show, on_alert=lambda a, p: typer.echo(format_alert(a, p)))


@app.command()
def purge(config: ConfigOpt) -> None:
    """Delete alerts (and clips) older than storage.retention_days."""
    typer.echo(str(_purge(load_config(config))))
