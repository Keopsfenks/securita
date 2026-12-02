"""Pydantic configuration models and YAML loader."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

ZoneKind = Literal["shelf", "checkout", "exit"]


class ZoneConfig(BaseModel):
    name: str
    kind: ZoneKind
    polygon: list[tuple[float, float]]

    @field_validator("polygon")
    @classmethod
    def _at_least_three_points(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(v) < 3:
            raise ValueError("polygon must have at least 3 points")
        return v


class CameraConfig(BaseModel):
    id: str
    source: str
    zones: list[ZoneConfig] = Field(default_factory=list)


class RuleConfig(BaseModel):
    kp_min_score: float = 0.3
    reach_to_torso_window_s: float = 3.0
    torso_dwell_s: float = 0.5
    checkout_dwell_s: float = 3.0
    loitering_s: float = 60.0
    track_ttl_s: float = 5.0
    score_concealment: float = 0.5
    score_exit_without_checkout: float = 0.5
    score_loitering: float = 0.2
    alert_threshold: float = 0.5
    high_threshold: float = 0.9
    cooldown_s: float = 10.0
    tracker_max_gap_s: float = 1.5  # a track unmatched for longer than this is dropped
    item_detection: bool = True  # detect whether a person is holding an item
    require_item_for_concealment: bool = True  # concealment only counts while holding an item
    item_patch_scale: float = 0.35  # spot side as a fraction of torso height (min 16 px)
    item_change_threshold: float = 12.0  # pixel-difference level that counts as a change
    # longest wait (s) for an unoccluded view of the spot after the hand leaves
    item_settle_s: float = 2.0
    item_debug_overlay: bool = False  # draw item-detection debug info on frames


class PoseConfig(BaseModel):
    mode: Literal["lightweight", "balanced", "performance"] = "balanced"
    device: Literal["cpu", "cuda"] = "cpu"


class StorageConfig(BaseModel):
    db_path: str = "data/securita.db"
    clips_dir: str = "clips"
    retention_days: int = 7
    clip_pre_s: float = 5.0
    clip_post_s: float = 5.0
    blur_faces: bool = False
    purge_interval_s: float = 3600.0  # `run` re-applies retention this often (wall clock)


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token: str | None = None
    chat_id: str | None = None


class AppConfig(BaseModel):
    cameras: list[CameraConfig] = Field(default_factory=list)
    rules: RuleConfig = Field(default_factory=RuleConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
