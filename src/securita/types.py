"""Shared immutable data types passed between pipeline stages.

Dataclasses holding numpy arrays use ``eq=False`` so that comparisons fall back to
identity instead of producing ambiguous element-wise array results.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


@dataclass(frozen=True, eq=False)
class Frame:
    index: int
    t: float
    image: np.ndarray  # (H, W, 3) BGR


@dataclass(frozen=True, eq=False)
class PersonPose:
    bbox: np.ndarray  # (4,) xyxy
    keypoints: np.ndarray  # (17, 2)
    scores: np.ndarray  # (17,)


@dataclass(frozen=True, eq=False)
class TrackedPerson:
    track_id: int
    pose: PersonPose


class EventType(StrEnum):
    SHELF_REACH = "shelf_reach"
    CONCEALMENT = "concealment"
    CHECKOUT_VISIT = "checkout_visit"
    EXIT = "exit"
    LOITERING = "loitering"


@dataclass(frozen=True)
class Event:
    track_id: int
    type: EventType
    t: float
    detail: str = ""


class AlertLevel(StrEnum):
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class Alert:
    camera_id: str
    track_id: int
    t: float
    level: AlertLevel
    score: float
    reasons: tuple[EventType, ...]
