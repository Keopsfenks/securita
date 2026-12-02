import numpy as np

from securita.config import ZoneConfig
from securita.items import Spot
from securita.overlay import draw_item_spots, draw_skeleton, draw_zones
from securita.types import TrackedPerson
from securita.zones import ZoneMap
from tests.synthetic import make_pose


def _blank(h: int = 720, w: int = 1280) -> np.ndarray:
    return np.full((h, w, 3), 40, dtype=np.uint8)


def _square(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_draw_skeleton_same_shape_and_no_mutation() -> None:
    image = _blank()
    original = image.copy()
    people = [TrackedPerson(track_id=1, pose=make_pose())]
    out = draw_skeleton(image, people)
    assert out.shape == image.shape
    assert out.dtype == image.dtype
    assert np.array_equal(image, original)
    assert np.any(out != image)


def test_draw_skeleton_highlight_uses_red_others_green() -> None:
    image = _blank()
    people = [
        TrackedPerson(track_id=1, pose=make_pose()),
        TrackedPerson(track_id=2, pose=make_pose(offset=(-300, 0))),
    ]
    out = draw_skeleton(image, people, highlight={2})
    # Left person (track 1) is green-only pixels somewhere; right person (track 2) red.
    red = np.all(out == (0, 0, 255), axis=2)
    green = np.all(out == (0, 255, 0), axis=2)
    # Track 2 (highlighted, shifted left to x~280-400) is red; track 1 (x~580-700) is green.
    assert red[:, :450].any()
    assert not red[:, 550:].any()
    assert green[:, 550:].any()
    assert not green[:, :450].any()


def test_draw_skeleton_with_no_visible_keypoints_draws_nothing() -> None:
    image = _blank()
    people = [TrackedPerson(track_id=1, pose=make_pose(scores=np.zeros(17)))]
    out = draw_skeleton(image, people)
    assert np.array_equal(out, image)


def test_draw_skeleton_empty_people_returns_copy() -> None:
    image = _blank()
    out = draw_skeleton(image, [])
    assert np.array_equal(out, image)
    assert out is not image


def _zone_map() -> ZoneMap:
    return ZoneMap(
        [
            ZoneConfig(name="s", kind="shelf", polygon=_square(0, 0, 200, 200)),
            ZoneConfig(name="c", kind="checkout", polygon=_square(300, 0, 500, 200)),
            ZoneConfig(name="e", kind="exit", polygon=_square(600, 0, 800, 200)),
        ]
    )


def test_draw_zones_same_shape_and_no_mutation() -> None:
    image = _blank()
    original = image.copy()
    out = draw_zones(image, _zone_map())
    assert out.shape == image.shape
    assert np.array_equal(image, original)
    assert np.any(out != image)


def test_draw_zones_colors_by_kind() -> None:
    image = _blank()
    out = draw_zones(image, _zone_map())
    # Interior of each zone is 30% blended toward its color, so each interior is
    # distinct and dominated by the zone color channel.
    shelf = out[100, 100].astype(int)  # blue (255,0,0)
    checkout = out[100, 400].astype(int)  # green (0,255,0)
    exit_ = out[100, 700].astype(int)  # yellow (0,255,255)
    assert shelf[0] > shelf[1] and shelf[0] > shelf[2]
    assert checkout[1] > checkout[0] and checkout[1] > checkout[2]
    assert exit_[1] > 40 and exit_[2] > 40 and exit_[0] < exit_[2]


def test_draw_zones_empty_map_returns_equal_image() -> None:
    image = _blank()
    out = draw_zones(image, ZoneMap([]))
    assert np.array_equal(out, image)
    assert out is not image


ORANGE = (0, 165, 255)
GRAY = (160, 160, 160)


def test_holding_label_drawn_orange() -> None:
    image = _blank()
    people = [TrackedPerson(track_id=1, pose=make_pose())]
    plain = draw_skeleton(image, people)
    held = draw_skeleton(image, people, holding=frozenset({1}))
    assert not np.all(plain == ORANGE, axis=2).any()
    assert np.all(held == ORANGE, axis=2).any()
    # The skeleton itself keeps its normal green.
    assert np.all(held == (0, 255, 0), axis=2).any()


def test_draw_item_spots_colors_missing_orange_else_gray() -> None:
    image = _blank()
    original = image.copy()
    out = draw_item_spots(
        image, [Spot((100, 100, 150, 150), True), Spot((300, 100, 350, 150), False)]
    )
    assert np.array_equal(image, original)
    assert tuple(out[100, 120]) == ORANGE
    assert tuple(out[100, 320]) == GRAY
    assert draw_item_spots(image, []) is not image
