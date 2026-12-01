"""Interactive zone editor: draw polygons on a camera frame and save them to the YAML config."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml

from securita.config import AppConfig, ZoneConfig, ZoneKind
from securita.overlay import draw_zones
from securita.zones import ZoneMap

Point = tuple[float, float]

KIND_KEYS: dict[int, ZoneKind] = {
    ord("s"): "shelf",
    ord("S"): "shelf",
    ord("c"): "checkout",
    ord("C"): "checkout",
    ord("e"): "exit",
    ord("E"): "exit",
}
ENTER_KEYS = (13, 10)
ESC_KEY = 27
MIN_POINTS = 3
KIND_PROMPT = "press s (shelf), c (checkout) or e (exit)"
HELP_LINES = (
    "Click: add point   s/c/e: close polygon as shelf/checkout/exit",
    "u: undo   q: save and quit   Esc: quit without saving",
    "Keys go to this window: click it first if nothing happens",
)

Action = Literal["continue", "save", "cancel"]


def apply_zones(config_path: str | Path, camera_id: str, zones: list[ZoneConfig]) -> None:
    """Replace one camera's ``zones`` list in the YAML config and write the file back.

    The file is loaded as a plain mapping and written with ``yaml.safe_dump``, so the
    other cameras and top-level keys keep their values. YAML comments are NOT preserved.
    The resulting document is validated with :class:`AppConfig` before anything is written,
    so an invalid zone never reaches disk. The write is atomic (temporary file in the same
    directory, then ``os.replace``). Raises ``KeyError`` for an unknown camera id.
    """
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    cameras = raw.get("cameras") or []
    target = next(
        (c for c in cameras if isinstance(c, dict) and c.get("id") == camera_id),
        None,
    )
    if target is None:
        raise KeyError(camera_id)
    target["zones"] = [
        {
            "name": z.name,
            "kind": z.kind,
            "polygon": [[float(x), float(y)] for x, y in z.polygon],
        }
        for z in zones
    ]
    AppConfig.model_validate(raw)
    _atomic_write(path, yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers see either the old or the new file."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class ZoneEditorState:
    """Pure editing state: the polygon being drawn plus the finished zones."""

    def __init__(self, zones: Iterable[ZoneConfig] = ()) -> None:
        self._zones: list[ZoneConfig] = list(zones)
        self._points: list[Point] = []
        self.awaiting_kind = False

    @property
    def points(self) -> list[Point]:
        return list(self._points)

    @property
    def zones(self) -> list[ZoneConfig]:
        return list(self._zones)

    def add_point(self, pt: Point) -> None:
        self._points.append((float(pt[0]), float(pt[1])))
        self.awaiting_kind = False

    def request_close(self) -> bool:
        """Start closing the polygon; returns False (and does nothing) with < 3 points."""
        if len(self._points) < MIN_POINTS:
            return False
        self.awaiting_kind = True
        return True

    def undo(self) -> None:
        """Remove the last point; if there are no points, remove the last zone."""
        self.awaiting_kind = False
        if self._points:
            self._points.pop()
        elif self._zones:
            self._zones.pop()

    def close_polygon(self, kind: ZoneKind) -> ZoneConfig:
        """Turn the current points into a zone named ``<kind>_<n>``.

        ``n`` continues from the number of existing zones of that kind. Raises
        ``ValueError`` if fewer than three points were drawn.
        """
        if len(self._points) < MIN_POINTS:
            raise ValueError(f"a polygon needs at least {MIN_POINTS} points")
        n = sum(1 for z in self._zones if z.kind == kind) + 1
        taken = {z.name for z in self._zones}
        while f"{kind}_{n}" in taken:
            n += 1
        zone = ZoneConfig(name=f"{kind}_{n}", kind=kind, polygon=list(self._points))
        self._zones.append(zone)
        self._points = []
        self.awaiting_kind = False
        return zone


def handle_key(state: ZoneEditorState, key: int) -> tuple[Action, str]:
    """Apply one key press (``-1`` = none) to ``state``; return the action and a status line.

    s/c/e (either case) close the current polygon directly; Enter is optional and only
    shows the kind prompt. Case-insensitive so Caps Lock doesn't silently swallow keys.
    """
    if key == ESC_KEY:
        return "cancel", ""
    if key in (ord("q"), ord("Q")):
        return "save", ""
    if key in KIND_KEYS:
        if len(state.points) < MIN_POINTS:
            return "continue", f"need at least {MIN_POINTS} points to close a polygon"
        zone = state.close_polygon(KIND_KEYS[key])
        return "continue", f"added {zone.name}"
    if key in ENTER_KEYS:
        if not state.request_close():
            return "continue", f"need at least {MIN_POINTS} points to close a polygon"
        return "continue", KIND_PROMPT
    if key in (ord("u"), ord("U")):
        state.undo()
        return "continue", ""
    if state.awaiting_kind:
        return "continue", KIND_PROMPT
    return "continue", ""


def _render(frame: np.ndarray, state: ZoneEditorState, status: str) -> np.ndarray:
    out = draw_zones(frame, ZoneMap(state.zones))
    pts = [(int(round(x)), int(round(y))) for x, y in state.points]
    for a, b in zip(pts, pts[1:], strict=False):
        cv2.line(out, a, b, (255, 255, 255), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(out, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
    band_h = 16 * len(HELP_LINES) + 24
    out[-band_h:] = (out[-band_h:] * 0.3).astype(np.uint8)
    for i, line in enumerate(HELP_LINES):
        cv2.putText(
            out,
            line,
            (8, out.shape[0] - band_h + 22 + 18 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if status:
        cv2.putText(
            out,
            status,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def run_zone_editor(
    frame: np.ndarray, zones: Iterable[ZoneConfig], window: str = "securita zones"
) -> list[ZoneConfig] | None:
    """Open an OpenCV window to edit zones on ``frame``.

    Returns the final zone list when the user presses ``q`` (save), or ``None`` when the
    user presses Esc or closes the window (nothing saved). Not unit-tested: needs a display.
    """
    state = ZoneEditorState(zones)
    status = ""
    status_until = 0
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state.add_point((x, y))

    cv2.setMouseCallback(window, on_mouse)
    tick = 0
    try:
        while True:
            cv2.imshow(window, _render(frame, state, status))
            raw = cv2.waitKey(30)
            key = -1 if raw == -1 else raw & 0xFF
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            tick += 1
            action, new_status = handle_key(state, key)
            if action == "cancel":
                return None
            if action == "save":
                return state.zones
            if new_status:
                status, status_until = new_status, tick + 60  # keep it ~2 s
            elif tick > status_until:
                status = ""
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def write_reference_frame(image: np.ndarray, path: str | Path) -> None:
    """Write a camera frame as PNG for the docs (``securita zones --save-frame``)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image)
