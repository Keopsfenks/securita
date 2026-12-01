"""Person tracking: assigns stable ids to poses across frames."""

from dataclasses import dataclass

import numpy as np

from securita.types import PersonPose, TrackedPerson


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes: ``a`` (N,4), ``b`` (M,4) -> (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


@dataclass
class _Track:
    track_id: int
    bbox: np.ndarray
    hits: int = 1
    missed: int = 0


class PersonTracker:
    """Greedy IoU tracker; deliberately simple, swappable for ByteTrack later.

    Tracks are matched to new poses by highest IoU first (>= ``min_iou``). A track is
    returned once it has ``min_hits`` hits and is deleted after more than ``max_missed``
    consecutive missed frames (default: ``frame_rate``, about one second).
    The ``t`` argument of ``update`` is accepted for interface stability and unused.
    """

    def __init__(
        self,
        frame_rate: int = 15,
        min_iou: float = 0.3,
        min_hits: int = 2,
        max_missed: int | None = None,
    ) -> None:
        self.min_iou = min_iou
        self.min_hits = min_hits
        self.max_missed = frame_rate if max_missed is None else max_missed
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, poses: list[PersonPose], t: float) -> list[TrackedPerson]:
        del t  # unused; kept for interface stability
        boxes = np.array([p.bbox for p in poses], dtype=np.float64).reshape(-1, 4)
        track_boxes = np.array([tr.bbox for tr in self._tracks]).reshape(-1, 4)
        iou = _iou_matrix(track_boxes, boxes)

        matched: dict[int, int] = {}  # pose index -> track index
        used_tracks: set[int] = set()
        if iou.size:
            order = np.argsort(-iou, axis=None, kind="stable")
            for flat in order:
                ti, pi = divmod(int(flat), iou.shape[1])
                if iou[ti, pi] < self.min_iou:
                    break
                if ti in used_tracks or pi in matched:
                    continue
                matched[pi] = ti
                used_tracks.add(ti)

        for ti, tr in enumerate(self._tracks):
            if ti not in used_tracks:
                tr.missed += 1
        for pi, ti in matched.items():
            tr = self._tracks[ti]
            tr.bbox = boxes[pi].copy()
            tr.hits += 1
            tr.missed = 0

        result: list[TrackedPerson] = []
        new_tracks: list[_Track] = []
        for pi, pose in enumerate(poses):
            if pi in matched:
                tr = self._tracks[matched[pi]]
            else:
                tr = _Track(self._next_id, boxes[pi].copy())
                self._next_id += 1
                new_tracks.append(tr)
            if tr.hits >= self.min_hits:
                result.append(TrackedPerson(tr.track_id, pose))

        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed] + new_tracks
        return result
