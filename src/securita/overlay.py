"""Drawing helpers: pose skeletons and zone polygons. All functions return new images."""

from collections.abc import Iterable

import cv2
import numpy as np

from securita.items import Spot
from securita.types import TrackedPerson
from securita.zones import ZoneMap

MIN_SCORE = 0.3
RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
GRAY = (160, 160, 160)
ZONE_COLORS = {"shelf": BLUE, "checkout": GREEN, "exit": YELLOW}
FILL_ALPHA = 0.3

# COCO-17 limb pairs.
LIMBS: tuple[tuple[int, int], ...] = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
)


def draw_skeleton(
    image: np.ndarray,
    people: Iterable[TrackedPerson],
    highlight: set[int] | frozenset[int] = frozenset(),
    holding: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Return a copy of ``image`` with each person's skeleton and ``#id`` label drawn.

    Highlighted track ids are drawn red, all others green. A limb is drawn only when both
    endpoints meet ``MIN_SCORE``; visible keypoints are drawn as small filled circles.
    Tracks in ``holding`` get `` holding`` appended to the label, drawn orange.
    People with no visible keypoints are skipped entirely.
    """
    out = image.copy()
    for person in people:
        pose = person.pose
        visible = pose.scores >= MIN_SCORE
        if not visible.any():
            continue
        color = RED if person.track_id in highlight else GREEN
        pts = pose.keypoints.astype(int)
        for a, b in LIMBS:
            if visible[a] and visible[b]:
                cv2.line(out, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for idx in np.flatnonzero(visible):
            cv2.circle(out, tuple(pts[idx]), 3, color, -1, cv2.LINE_AA)
        x0, y0 = int(pose.bbox[0]), int(pose.bbox[1])
        held = person.track_id in holding
        cv2.putText(
            out,
            f"#{person.track_id} holding" if held else f"#{person.track_id}",
            (x0, max(12, y0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            ORANGE if held else color,
            1,
            cv2.LINE_AA,
        )
    return out


def draw_item_spots(image: np.ndarray, spots: Iterable[Spot]) -> np.ndarray:
    """Return a copy of ``image`` with each item spot boxed: orange if missing, else gray."""
    out = image.copy()
    for spot in spots:
        x0, y0, x1, y1 = spot.box
        cv2.rectangle(out, (x0, y0), (x1, y1), ORANGE if spot.missing else GRAY, 1)
    return out


def draw_zones(image: np.ndarray, zone_map: ZoneMap) -> np.ndarray:
    """Return a copy of ``image`` with each zone filled (30%), outlined (2 px) and labelled."""
    out = image.copy()
    for zone in zone_map.zones:
        color = ZONE_COLORS[zone.kind]
        poly = np.round(zone.polygon).astype(np.int32)
        mask = np.zeros(out.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], color)
        blended = cv2.addWeighted(layer, FILL_ALPHA, out, 1 - FILL_ALPHA, 0)
        inside = mask.astype(bool)
        out[inside] = blended[inside]
        cv2.polylines(out, [poly], isClosed=True, color=color, thickness=2)
        x, y = int(poly[0][0]), int(poly[0][1])
        cv2.putText(
            out,
            zone.name,
            (x + 4, max(12, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return out
