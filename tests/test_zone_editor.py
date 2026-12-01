from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from securita.config import ZoneConfig, load_config
from securita.zone_editor import ZoneEditorState, apply_zones, handle_key

SQUARE = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]

CONFIG_TEXT = """\
cameras:
  - id: cam1
    source: data/cam1.mp4
    zones:
      - name: shelf-a
        kind: shelf
        polygon: [[0, 0], [10, 0], [10, 10]]
  - id: cam2
    source: data/cam2.mp4
    zones:
      - name: exit-1
        kind: exit
        polygon: [[1, 1], [5, 1], [5, 5]]
rules:
  kp_min_score: 0.4
"""


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(CONFIG_TEXT, encoding="utf-8")
    return path


def test_apply_zones_replaces_only_target_camera(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    before = yaml.safe_load(path.read_text(encoding="utf-8"))

    apply_zones(path, "cam1", [ZoneConfig(name="checkout_1", kind="checkout", polygon=SQUARE)])

    after = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(after) == set(before)
    assert after["rules"] == before["rules"]
    assert after["cameras"][1] == before["cameras"][1]
    assert after["cameras"][0]["id"] == "cam1"
    assert after["cameras"][0]["source"] == "data/cam1.mp4"
    assert after["cameras"][0]["zones"] == [
        {
            "name": "checkout_1",
            "kind": "checkout",
            "polygon": [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
        }
    ]
    cfg = load_config(path)
    assert [z.name for z in cfg.cameras[0].zones] == ["checkout_1"]


def test_apply_zones_unknown_camera_raises_key_error(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    before = path.read_bytes()
    with pytest.raises(KeyError):
        apply_zones(path, "nope", [])
    assert path.read_bytes() == before


def test_apply_zones_invalid_polygon_leaves_file_unchanged(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    before = path.read_bytes()
    # model_construct skips validation, so the bad polygon reaches apply_zones.
    bad = ZoneConfig.model_construct(name="shelf_1", kind="shelf", polygon=[(0.0, 0.0), (1.0, 1.0)])
    with pytest.raises(ValidationError):
        apply_zones(path, "cam1", [bad])
    assert path.read_bytes() == before


def test_state_auto_names_per_kind() -> None:
    state = ZoneEditorState()
    for pt in SQUARE[:3]:
        state.add_point(pt)
    assert state.close_polygon("shelf").name == "shelf_1"
    for pt in SQUARE[:3]:
        state.add_point(pt)
    assert state.close_polygon("checkout").name == "checkout_1"
    for pt in SQUARE[:3]:
        state.add_point(pt)
    assert state.close_polygon("shelf").name == "shelf_2"
    assert [z.name for z in state.zones] == ["shelf_1", "checkout_1", "shelf_2"]
    assert state.points == []


def test_state_names_continue_from_existing_zones() -> None:
    existing = [ZoneConfig(name="shelf_1", kind="shelf", polygon=SQUARE)]
    state = ZoneEditorState(existing)
    for pt in SQUARE[:3]:
        state.add_point(pt)
    assert state.close_polygon("shelf").name == "shelf_2"


def test_state_refuses_to_close_with_fewer_than_three_points() -> None:
    state = ZoneEditorState()
    state.add_point((0.0, 0.0))
    state.add_point((5.0, 5.0))
    with pytest.raises(ValueError):
        state.close_polygon("exit")
    assert state.zones == []
    assert len(state.points) == 2


def test_undo_removes_last_point_then_last_zone() -> None:
    state = ZoneEditorState()
    for pt in SQUARE[:3]:
        state.add_point(pt)
    state.close_polygon("exit")
    state.add_point((1.0, 1.0))
    state.add_point((2.0, 2.0))

    state.undo()
    assert state.points == [(1.0, 1.0)]
    assert [z.name for z in state.zones] == ["exit_1"]

    state.undo()
    assert state.points == []
    assert [z.name for z in state.zones] == ["exit_1"]

    state.undo()
    assert state.zones == []


def test_undo_on_empty_state_is_noop() -> None:
    state = ZoneEditorState()
    state.undo()
    assert state.points == []
    assert state.zones == []


def test_request_close_needs_three_points_and_is_cleared_by_new_point() -> None:
    state = ZoneEditorState()
    state.add_point((0.0, 0.0))
    assert state.request_close() is False
    assert state.awaiting_kind is False

    for pt in SQUARE[1:3]:
        state.add_point(pt)
    assert state.request_close() is True
    assert state.awaiting_kind is True

    state.add_point((9.0, 9.0))
    assert state.awaiting_kind is False


def test_apply_zones_writes_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import securita.zone_editor as ze

    path = _write_config(tmp_path)
    calls: list[tuple[str, str]] = []
    real_replace = ze.os.replace

    def spy(src, dst) -> None:
        calls.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(ze.os, "replace", spy)
    apply_zones(path, "cam1", [ZoneConfig(name="exit_1", kind="exit", polygon=SQUARE)])
    assert len(calls) == 1
    src, dst = calls[0]
    assert Path(dst) == path and Path(src).parent == path.parent
    assert load_config(path).cameras[0].zones[0].name == "exit_1"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.yaml"]  # no temp file left


def test_apply_zones_failed_write_keeps_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import securita.zone_editor as ze

    path = _write_config(tmp_path)

    def fail(src, dst) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ze.os, "replace", fail)
    with pytest.raises(OSError):
        apply_zones(path, "cam1", [])
    assert path.read_text(encoding="utf-8") == CONFIG_TEXT
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.yaml"]


def _three_points() -> ZoneEditorState:
    state = ZoneEditorState()
    for pt in [(0, 0), (10, 0), (10, 10)]:
        state.add_point(pt)
    return state


@pytest.mark.parametrize("key", [ord("s"), ord("S")])
def test_kind_key_closes_polygon_without_enter(key: int) -> None:
    state = _three_points()
    action, _status = handle_key(state, key)
    assert action == "continue"
    assert [z.name for z in state.zones] == ["shelf_1"]
    assert state.points == []


@pytest.mark.parametrize(("key", "kind"), [(ord("c"), "checkout"), (ord("E"), "exit")])
def test_kind_key_after_enter(key: int, kind: str) -> None:
    state = _three_points()
    handle_key(state, 13)
    assert state.awaiting_kind
    handle_key(state, key)
    assert [z.kind for z in state.zones] == [kind]


def test_kind_key_with_too_few_points_explains() -> None:
    state = ZoneEditorState()
    state.add_point((0, 0))
    action, status = handle_key(state, ord("s"))
    assert action == "continue"
    assert state.zones == []
    assert "3 points" in status


def test_save_and_cancel_keys() -> None:
    state = _three_points()
    assert handle_key(state, ord("Q"))[0] == "save"
    assert handle_key(state, 27)[0] == "cancel"


def test_no_key_keeps_awaiting_prompt() -> None:
    state = _three_points()
    handle_key(state, 13)
    _action, status = handle_key(state, -1)
    assert state.awaiting_kind
    assert "s (shelf)" in status
