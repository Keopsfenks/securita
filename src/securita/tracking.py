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
    last_t: float  # source time of the last matched detection
    hits: int = 1


class PersonTracker:
    """Greedy IoU tracker; deliberately simple, swappable for ByteTrack later.

    Tracks are matched to new poses by highest IoU first (>= ``min_iou``). A track is
    returned once it has ``min_hits`` hits. Time logic uses the source timestamp ``t``:
    a confirmed track is deleted once unmatched for more than ``max_gap_s`` seconds; a
    tentative (unconfirmed) track is deleted on its first missed frame.
    """

    def __init__(self, max_gap_s: float = 1.5, min_iou: float = 0.3, min_hits: int = 2) -> None:
        self.max_gap_s = max_gap_s
        self.min_iou = min_iou
        self.min_hits = min_hits
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, poses: list[PersonPose], t: float) -> list[TrackedPerson]:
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

        for pi, ti in matched.items():
            tr = self._tracks[ti]
            tr.bbox = boxes[pi].copy()
            tr.hits += 1
            tr.last_t = t

        result: list[TrackedPerson] = []
        new_tracks: list[_Track] = []
        for pi, pose in enumerate(poses):
            if pi in matched:
                tr = self._tracks[matched[pi]]
            else:
                tr = _Track(self._next_id, boxes[pi].copy(), last_t=t)
                self._next_id += 1
                new_tracks.append(tr)
            if tr.hits >= self.min_hits:
                result.append(TrackedPerson(tr.track_id, pose))

        kept = [
            tr
            for ti, tr in enumerate(self._tracks)
            if ti in used_tracks or (tr.hits >= self.min_hits and t - tr.last_t <= self.max_gap_s)
        ]
        self._tracks = kept + new_tracks
        return result
