"""
ZEEX AI - Per-camera FrameRecognizer.

Each camera owns one FrameRecognizer instance with isolated tracker + alert
state. The recognizer is pure compute: it takes a frame and a snapshot-save
callback; CSV logging and S3 sync live in the worker/sinks layer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None  # type: ignore

from face_pipeline import (
    FaceDetector, FaceEmbedder, KnownFaces, MatchResult, PersonDetector,
    draw_label, load_known_faces, match_embedding, resize_keep_aspect,
)


GREEN = (0, 200, 0)
RED = (0, 0, 220)
ORANGE = (0, 140, 240)
YELLOW = (0, 200, 220)
CYAN = (255, 210, 80)
MAGENTA = (255, 80, 255)

Box = Tuple[int, int, int, int]


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bb = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def _draw_empty_banner(frame):
    text = "EMPTY ZONE / NO PERSON"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    pad_x, pad_y = 18, 12
    x1 = max(0, (frame.shape[1] - tw) // 2 - pad_x)
    y1 = max(34, (frame.shape[0] - th) // 2 - pad_y)
    x2 = min(frame.shape[1] - 1, x1 + tw + 2 * pad_x)
    y2 = min(frame.shape[0] - 1, y1 + th + 2 * pad_y)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (22, 96, 130), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 190, 255), 2)
    cv2.putText(frame, text, (x1 + pad_x, y2 - pad_y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_low_banner(frame, total, required):
    text = f"LOW OCCUPANCY  {total} < {required}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    pad_x, pad_y = 14, 9
    x1, y1 = 12, 34
    x2 = x1 + tw + 2 * pad_x
    y2 = y1 + th + 2 * pad_y
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 80, 200), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
    cv2.putText(frame, text, (x1 + pad_x, y2 - pad_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)


@dataclass
class TrackedFace:
    track_id: int
    box: Box
    label: str
    color: Tuple[int, int, int]
    worker_id: Optional[str]
    score: float
    last_seen: int
    last_embedded: int
    missed_frames: int = 0


@dataclass
class TrackedPerson:
    track_id: int
    box: Box
    score: float
    last_seen: int
    missed_frames: int = 0


@dataclass
class FrameStats:
    camera_id: str = ""
    zone_id: str = ""
    fps: float = 0.0
    detections: int = 0
    known_count: int = 0
    unknown_count: int = 0
    far_face_count: int = 0
    person_no_face_count: int = 0
    total_people_count: int = 0
    no_person_frame_count: int = 0
    empty_zone: bool = False
    zone_status: str = "IDLE"
    default_people: int = 0
    alert_now: bool = False
    alert_type: str = "OK"     # OK | LOW_OCCUPANCY | EMPTY_ZONE | NO_DATA
    alert_message: str = ""
    known_worker_ids: List[str] = field(default_factory=list)
    last_snapshot_filename: str = ""
    no_data: bool = False
    is_day: bool = True


def _hhmm_to_minutes(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _box_center(box: Box) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


class FrameRecognizer:
    """Pure per-frame compute. Owns its own models + tracker state."""

    def __init__(self, cam_cfg: dict, models: dict,
                 snapshot_cadence_day_seconds: float = 60.0,
                 snapshot_cadence_night_seconds: float = 900.0,
                 day_start_hhmm: str = "06:00",
                 day_end_hhmm: str = "18:00",
                 timezone_name: str = "Asia/Kolkata",
                 snapshot_quality: int = 85,
                 on_snapshot_bytes: Optional[Callable[[str, str, bytes, dict], None]] = None):
        rec = cam_cfg["recognition"]
        per = cam_cfg["person_detection"]

        self.camera_id = cam_cfg["camera_id"]
        self.zone_id = cam_cfg["zone_id"]
        self.default_people = int(cam_cfg.get("default_people", 1))
        roi = cam_cfg.get("roi") or {}
        self.roi_enabled = bool(roi.get("enabled", False))
        self.roi_polygon = list(roi.get("polygon") or [])
        self.roi_exclude_polygons = list(roi.get("exclude_polygons") or [])
        self.roi_draw = bool(roi.get("draw", self.roi_enabled))

        self.threshold = float(rec["cosine_threshold"])
        self.detect_every_n = max(1, int(rec.get("detect_every_n_frames", 1)))
        self.min_face_for_embed = int(rec.get("min_face_for_embed", 24))
        self.empty_zone_threshold_frames = max(1, int(rec.get("empty_zone_threshold_frames", 8)))
        self.track_iou_threshold = float(rec.get("track_iou_threshold", 0.20))
        self.track_max_age_frames = max(1, int(rec.get("track_max_age_frames", 3)))
        self.dedup_iou_threshold = float(rec.get("dedup_iou_threshold", 0.45))
        self.reembed_every_n_frames = max(1, int(rec.get("reembed_every_n_frames", 8)))
        self.require_person_body = bool(rec.get("require_person_body", True))
        self.large_face_trust_px = int(rec.get("large_face_trust_px", 80))

        # Detectors share global model paths but each FrameRecognizer wraps its
        # own ultralytics YOLO instance (cheap to load once, holds GPU memory).
        self.detector = FaceDetector(
            str(models["yolo_face_model"]),
            conf=float(rec["yolo_conf"]),
            imgsz=int(rec.get("yolo_imgsz", 1280)),
            min_aspect=float(rec.get("face_min_aspect", 0.55)),
            max_aspect=float(rec.get("face_max_aspect", 1.8)),
        )
        self.embedder = FaceEmbedder(str(models["sface_model"]))
        self.known: KnownFaces = load_known_faces(str(models["encodings_file"]))

        self.person_enabled = bool(per.get("enabled", False))
        self.person_detector: Optional[PersonDetector] = None
        if self.person_enabled:
            self.person_detector = PersonDetector(
                str(models["yolo_person_model"]),
                conf=float(per.get("conf", 0.35)),
                imgsz=int(per.get("imgsz", 1280)),
                min_height_px=int(per.get("min_height_px", 38)),
                min_aspect_ratio=float(per.get("min_aspect_ratio", 0.6)),
                max_aspect_ratio=float(per.get("max_aspect_ratio", 5.0)),
                max_area_frac=float(per.get("max_area_frac", 0.85)),
            )

        alerts = cam_cfg["alerts"]
        self.min_people_required = int(self.default_people)
        self.low_threshold_frames = max(1, int(alerts.get("low_people_threshold_frames", 5)))
        self.snapshot_cadence_day_seconds = float(snapshot_cadence_day_seconds)
        self.snapshot_cadence_night_seconds = float(snapshot_cadence_night_seconds)
        self.day_start_min = _hhmm_to_minutes(day_start_hhmm)
        self.day_end_min = _hhmm_to_minutes(day_end_hhmm)
        self.tz = ZoneInfo(timezone_name) if ZoneInfo else None
        self.snapshot_quality = int(snapshot_quality)
        self.on_snapshot_bytes = on_snapshot_bytes

        self.frame_idx = 0
        self.tracked: List[TrackedFace] = []
        self.tracked_persons: List[TrackedPerson] = []
        self._next_track_id = 1
        self._no_person_frame_count = 0
        self._low_count_frames = 0
        self._last_snapshot_ts = 0.0
        self._t_prev = time.time()
        self._fps = 0.0
        self.last_snapshot_filename = ""

    # -------- public mutators (used by /admin settings endpoint) --------

    def _is_day_now(self) -> bool:
        now = datetime.now(self.tz) if self.tz else datetime.now()
        m = now.hour * 60 + now.minute
        if self.day_start_min <= self.day_end_min:
            return self.day_start_min <= m < self.day_end_min
        # window wraps midnight (uncommon for a "day" window but handled)
        return m >= self.day_start_min or m < self.day_end_min

    def _current_snapshot_cadence(self) -> float:
        return (self.snapshot_cadence_day_seconds if self._is_day_now()
                else self.snapshot_cadence_night_seconds)

    def apply_settings(self, *, threshold=None, detect_every=None, yolo_imgsz=None,
                       yolo_conf=None, min_face=None, empty_zone_frames=None,
                       person_enabled=None, person_conf=None,
                       min_people_required=None, low_people_frames=None,
                       snapshot_cadence_day_seconds=None,
                       snapshot_cadence_night_seconds=None,
                       day_start_hhmm=None, day_end_hhmm=None) -> None:
        if threshold is not None:
            self.threshold = float(threshold)
        if detect_every is not None:
            self.detect_every_n = max(1, int(detect_every))
        if yolo_imgsz is not None:
            self.detector.imgsz = int(yolo_imgsz)
        if yolo_conf is not None:
            self.detector.conf = float(yolo_conf)
        if min_face is not None:
            self.min_face_for_embed = int(min_face)
        if empty_zone_frames is not None:
            self.empty_zone_threshold_frames = max(1, int(empty_zone_frames))
        if person_enabled is not None:
            self.person_enabled = bool(person_enabled)
        if person_conf is not None and self.person_detector is not None:
            self.person_detector.conf = float(person_conf)
        if min_people_required is not None:
            self.min_people_required = max(0, int(min_people_required))
            self._low_count_frames = 0
        if low_people_frames is not None:
            self.low_threshold_frames = max(1, int(low_people_frames))
        if snapshot_cadence_day_seconds is not None:
            self.snapshot_cadence_day_seconds = float(snapshot_cadence_day_seconds)
        if snapshot_cadence_night_seconds is not None:
            self.snapshot_cadence_night_seconds = float(snapshot_cadence_night_seconds)
        if day_start_hhmm is not None:
            self.day_start_min = _hhmm_to_minutes(str(day_start_hhmm))
        if day_end_hhmm is not None:
            self.day_end_min = _hhmm_to_minutes(str(day_end_hhmm))

    def reset_tracker_state(self) -> None:
        self.frame_idx = 0
        self.tracked.clear()
        self.tracked_persons.clear()
        self._no_person_frame_count = 0
        self._low_count_frames = 0
        self._t_prev = time.time()
        self._fps = 0.0

    # -------- helpers --------

    def _next_id(self) -> int:
        nid = self._next_track_id
        self._next_track_id += 1
        return nid

    def _label_for(self, m: MatchResult):
        if m.worker_id is None:
            return "UNKNOWN", RED
        rec = m.record
        zone_part = f" | {rec.zone}" if rec and rec.zone else ""
        return f"[{m.worker_id}] {m.name}{zone_part}  ({m.score:.2f})", GREEN

    @staticmethod
    def _face_inside_person(face_box: Box, person_box: Box) -> bool:
        fx1, fy1, fx2, fy2 = face_box
        px1, py1, px2, py2 = person_box
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        if not (px1 <= cx <= px2 and py1 <= cy <= py2):
            return False
        return cy <= (py1 + (py2 - py1) * 0.7)

    @staticmethod
    def _dedup(items, *, iou_thresh, score_fn):
        if len(items) <= 1:
            return list(items)
        kept = []
        for it in sorted(items, key=score_fn, reverse=True):
            if any(_iou(it.box, k.box) > iou_thresh for k in kept):
                continue
            kept.append(it)
        return kept

    def _greedy_iou_match(self, tracks_boxes, det_boxes):
        if not tracks_boxes or not det_boxes:
            return {}, [], list(range(len(tracks_boxes)))
        ious = []
        for ti, tb in enumerate(tracks_boxes):
            for di, db in enumerate(det_boxes):
                v = _iou(tb, db)
                if v >= self.track_iou_threshold:
                    ious.append((v, ti, di))
        ious.sort(reverse=True)
        used_t: set = set(); used_d: set = set()
        match: Dict[int, int] = {}
        for v, ti, di in ious:
            if ti in used_t or di in used_d:
                continue
            match[ti] = di
            used_t.add(ti); used_d.add(di)
        unmatched_t = [i for i in range(len(tracks_boxes)) if i not in used_t]
        return match, list(used_d), unmatched_t

    def _polygon_points(self, polygon, shape) -> List[Tuple[int, int]]:
        if len(polygon) < 3:
            return []
        h, w = shape[:2]
        pts: List[Tuple[int, int]] = []
        for pt in polygon:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                continue
            x, y = float(pt[0]), float(pt[1])
            # Values in 0..1 are treated as normalized frame coordinates.
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                x *= w
                y *= h
            pts.append((
                max(0, min(w - 1, int(round(x)))),
                max(0, min(h - 1, int(round(y)))),
            ))
        return pts if len(pts) >= 3 else []

    def _roi_points(self, shape) -> List[Tuple[int, int]]:
        if not self.roi_enabled:
            return []
        return self._polygon_points(self.roi_polygon, shape)

    def _box_in_roi(self, box: Box, shape) -> bool:
        pts = self._roi_points(shape)
        if not pts:
            return True
        cx, cy = _box_center(box)
        point = (float(cx), float(cy))
        include_poly = np.asarray(pts, dtype=np.int32)
        if cv2.pointPolygonTest(include_poly, point, False) < 0:
            return False
        for exclude in self.roi_exclude_polygons:
            exclude_pts = self._polygon_points(exclude, shape)
            if not exclude_pts:
                continue
            exclude_poly = np.asarray(exclude_pts, dtype=np.int32)
            if cv2.pointPolygonTest(exclude_poly, point, False) >= 0:
                return False
        return True

    def _draw_roi(self, frame) -> None:
        if not self.roi_draw:
            return
        pts = self._roi_points(frame.shape)
        if pts:
            poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [poly], isClosed=True, color=CYAN, thickness=2)
        for exclude in self.roi_exclude_polygons:
            exclude_pts = self._polygon_points(exclude, frame.shape)
            if not exclude_pts:
                continue
            poly = np.asarray(exclude_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [poly], isClosed=True, color=MAGENTA, thickness=2)

    def _step_face(self, proc, person_boxes):
        det = self.detector.detect(proc)
        det_boxes: List[Box] = [(x1, y1, x2, y2) for (x1, y1, x2, y2, _c) in det]
        det_boxes = [box for box in det_boxes if self._box_in_roi(box, proc.shape)]
        if self.require_person_body and self.person_enabled and self.person_detector is not None:
            kept = []
            for box in det_boxes:
                _x1, y1, _x2, y2 = box
                bh = y2 - y1
                if bh >= self.large_face_trust_px:
                    kept.append(box); continue
                if person_boxes and any(self._face_inside_person(box, pb) for pb in person_boxes):
                    kept.append(box)
            det_boxes = kept

        track_boxes = [t.box for t in self.tracked]
        match, _md, _ut = self._greedy_iou_match(track_boxes, det_boxes)

        for ti, di in match.items():
            tr = self.tracked[ti]
            new_box = det_boxes[di]
            tr.box = new_box
            tr.last_seen = self.frame_idx
            tr.missed_frames = 0
            x1, y1, x2, y2 = new_box
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < self.min_face_for_embed:
                tr.label = "FACE (too far)"; tr.color = YELLOW
                tr.worker_id = None; tr.score = 0.0
                continue
            high_conf = tr.worker_id is not None and tr.score >= self.threshold + 0.05
            stale = (self.frame_idx - tr.last_embedded) >= self.reembed_every_n_frames
            if high_conf and not stale:
                continue
            emb = self.embedder.embed(proc, new_box)
            if emb is None:
                continue
            m = match_embedding(emb, self.known, self.threshold)
            label, color = self._label_for(m)
            tr.label = label; tr.color = color
            tr.worker_id = m.worker_id; tr.score = m.score
            tr.last_embedded = self.frame_idx

        used_d = set(match.values())
        for di, box in enumerate(det_boxes):
            if di in used_d:
                continue
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < self.min_face_for_embed:
                self.tracked.append(TrackedFace(self._next_id(), box, "FACE (too far)",
                                                YELLOW, None, 0.0,
                                                self.frame_idx, self.frame_idx))
                continue
            emb = self.embedder.embed(proc, box)
            if emb is None:
                continue
            m = match_embedding(emb, self.known, self.threshold)
            label, color = self._label_for(m)
            self.tracked.append(TrackedFace(self._next_id(), box, label, color,
                                            m.worker_id, m.score,
                                            self.frame_idx, self.frame_idx))

        kept: List[TrackedFace] = []
        for ti, tr in enumerate(self.tracked):
            if ti in match:
                kept.append(tr); continue
            tr.missed_frames += 1
            if tr.missed_frames <= self.track_max_age_frames:
                kept.append(tr)
        self.tracked = kept

        self.tracked = self._dedup(
            self.tracked,
            iou_thresh=self.dedup_iou_threshold,
            score_fn=lambda t: (1 if t.worker_id is not None else 0,
                                float(t.score), t.last_seen, -t.missed_frames),
        )

    def _step_person(self, proc):
        if self.person_detector is None or not self.person_enabled:
            self.tracked_persons = []
            return
        det = self.person_detector.detect(proc)
        det_pairs = [
            ((x1, y1, x2, y2), c)
            for (x1, y1, x2, y2, c) in det
            if self._box_in_roi((x1, y1, x2, y2), proc.shape)
        ]
        det_boxes: List[Box] = [box for box, _c in det_pairs]
        det_confs = [c for _box, c in det_pairs]

        track_boxes = [tp.box for tp in self.tracked_persons]
        match, _md, _ut = self._greedy_iou_match(track_boxes, det_boxes)

        for ti, di in match.items():
            tp = self.tracked_persons[ti]
            tp.box = det_boxes[di]
            tp.score = float(det_confs[di])
            tp.last_seen = self.frame_idx
            tp.missed_frames = 0

        used_d = set(match.values())
        for di, box in enumerate(det_boxes):
            if di in used_d:
                continue
            self.tracked_persons.append(TrackedPerson(
                self._next_id(), box, float(det_confs[di]), self.frame_idx,
            ))

        kept: List[TrackedPerson] = []
        for ti, tp in enumerate(self.tracked_persons):
            if ti in match:
                kept.append(tp); continue
            tp.missed_frames += 1
            if tp.missed_frames <= self.track_max_age_frames:
                kept.append(tp)
        self.tracked_persons = kept

        self.tracked_persons = self._dedup(
            self.tracked_persons,
            iou_thresh=self.dedup_iou_threshold,
            score_fn=lambda t: (float(t.score), t.last_seen, -t.missed_frames),
        )

    def _save_snapshot(self, annotated, *, alert_type, total, known, unknown,
                       person_no_face, far_faces) -> Optional[str]:
        """Encode the annotated frame to JPEG bytes and hand it to the
        on_snapshot_bytes callback (which uploads to S3). No local file is
        written."""
        now = time.time()
        ts_struct = time.localtime(now)
        ts_compact = time.strftime("%Y%m%d_%H%M%S", ts_struct)
        ts_human = time.strftime("%Y-%m-%d %H:%M:%S", ts_struct)
        filename = f"{alert_type}_{ts_compact}_{int((now % 1) * 1000):03d}.jpg"
        ok, jpeg = cv2.imencode(".jpg", annotated,
                                [int(cv2.IMWRITE_JPEG_QUALITY), self.snapshot_quality])
        if not ok:
            return None
        jpeg_bytes = jpeg.tobytes()
        meta = {
            "timestamp": ts_human,
            "camera_id": self.camera_id,
            "zone_id": self.zone_id,
            "alert_type": alert_type,
            "min_people_required": self.min_people_required,
            "total_people": int(total),
            "known": int(known),
            "unknown": int(unknown),
            "person_no_face": int(person_no_face),
            "far_faces": int(far_faces),
            "snapshot": filename,
        }
        if self.on_snapshot_bytes is not None:
            try:
                self.on_snapshot_bytes(self.camera_id, filename, jpeg_bytes, meta)
            except Exception:
                pass
        # The unused json import is intentionally left out; meta serialization
        # is handled in the bytes callback if needed.
        self._last_snapshot_ts = now
        self.last_snapshot_filename = filename
        return filename

    # -------- main entrypoint --------

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, FrameStats]:
        self.frame_idx += 1
        proc, scale = resize_keep_aspect(frame_bgr, 0)

        is_detect = (self.frame_idx == 1 or (self.frame_idx % self.detect_every_n == 0))
        if is_detect:
            self._step_person(proc)
            self._step_face(proc, [tp.box for tp in self.tracked_persons])

        now = time.time()
        dt = now - self._t_prev
        self._t_prev = now
        if dt > 0:
            inst = 1.0 / dt
            self._fps = inst if self._fps == 0 else (0.8 * self._fps + 0.2 * inst)

        out = frame_bgr.copy()
        inv = 1.0 / scale if scale != 0 else 1.0
        self._draw_roi(out)

        face_boxes = [t.box for t in self.tracked]
        filtered_persons: List[TrackedPerson] = []
        for tp in self.tracked_persons:
            if not any(self._face_inside_person(fb, tp.box) for fb in face_boxes):
                filtered_persons.append(tp)

        for tp in filtered_persons:
            x1, y1, x2, y2 = tp.box
            if scale != 1.0:
                x1 = int(x1 * inv); y1 = int(y1 * inv)
                x2 = int(x2 * inv); y2 = int(y2 * inv)
            draw_label(out, (x1, y1, x2, y2),
                       f"PERSON (no face)  ({tp.score:.2f})", ORANGE)

        known_n = unknown_n = far_n = 0
        known_ids: List[str] = []
        for t in self.tracked:
            x1, y1, x2, y2 = t.box
            if scale != 1.0:
                x1 = int(x1 * inv); y1 = int(y1 * inv)
                x2 = int(x2 * inv); y2 = int(y2 * inv)
            draw_label(out, (x1, y1, x2, y2), t.label, t.color)
            if t.color == YELLOW:
                far_n += 1
            elif t.worker_id is None:
                unknown_n += 1
            else:
                known_n += 1
                if t.worker_id and t.worker_id not in known_ids:
                    known_ids.append(t.worker_id)

        person_no_face_n = len(filtered_persons)
        total_n = known_n + unknown_n + far_n + person_no_face_n
        if total_n == 0:
            self._no_person_frame_count += 1
        else:
            self._no_person_frame_count = 0
        empty_zone = self._no_person_frame_count >= self.empty_zone_threshold_frames
        if empty_zone:
            zone_status = "EMPTY_ZONE"
        elif self._no_person_frame_count > 0:
            zone_status = "CHECKING_EMPTY_ZONE"
        else:
            zone_status = "OCCUPIED_ZONE"

        # Low-occupancy state machine
        alert_now = False; alert_type = "OK"; alert_msg = ""
        if self.min_people_required > 0 and total_n < self.min_people_required:
            self._low_count_frames += 1
            if self._low_count_frames >= self.low_threshold_frames:
                alert_now = True
                if total_n == 0:
                    alert_type = "EMPTY_ZONE"
                    alert_msg = "No person detected in zone"
                else:
                    alert_type = "LOW_OCCUPANCY"
                    alert_msg = f"{total_n} present, required {self.min_people_required}"
        else:
            self._low_count_frames = 0

        # HUD
        hud = (f"{self.camera_id} {zone_status}  FPS:{self._fps:5.1f}  "
               f"k:{known_n} u:{unknown_n} far:{far_n} no-face:{person_no_face_n} total:{total_n}  "
               f"req:{self.min_people_required}")
        cv2.rectangle(out, (0, 0), (out.shape[1], 26), (24, 24, 24), -1)
        cv2.putText(out, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (235, 235, 235), 1, cv2.LINE_AA)

        if empty_zone:
            _draw_empty_banner(out)
        elif alert_now:
            _draw_low_banner(out, total_n, self.min_people_required)

        # Snapshot save (rate-limited; cadence depends on day/night window)
        is_day = self._is_day_now()
        snap_name = ""
        current_cadence = self._current_snapshot_cadence()
        if alert_now and (time.time() - self._last_snapshot_ts) >= current_cadence:
            snap_frame = out
            if alert_type == "EMPTY_ZONE" and not empty_zone:
                snap_frame = out.copy()
                _draw_empty_banner(snap_frame)
            snap_name = self._save_snapshot(
                snap_frame, alert_type=alert_type, total=total_n,
                known=known_n, unknown=unknown_n,
                person_no_face=person_no_face_n, far_faces=far_n,
            ) or ""

        return out, FrameStats(
            camera_id=self.camera_id,
            zone_id=self.zone_id,
            fps=self._fps,
            detections=len(self.tracked),
            known_count=known_n,
            unknown_count=unknown_n,
            far_face_count=far_n,
            person_no_face_count=person_no_face_n,
            total_people_count=total_n,
            no_person_frame_count=self._no_person_frame_count,
            empty_zone=empty_zone,
            zone_status=zone_status,
            default_people=self.default_people,
            alert_now=alert_now,
            alert_type=alert_type,
            alert_message=alert_msg,
            known_worker_ids=known_ids,
            last_snapshot_filename=snap_name or self.last_snapshot_filename,
            is_day=is_day,
        )

    def workers_payload(self) -> list[dict]:
        counts: Dict[str, int] = {}
        for wid in self.known.worker_ids:
            counts[wid] = counts.get(wid, 0) + 1
        rows = []
        for wid, rec in self.known.workers.items():
            rows.append({
                "worker_id": wid, "name": rec.name, "role": rec.role,
                "zone": rec.zone, "shift": rec.shift,
                "encodings": counts.get(wid, 0),
            })
        return rows
