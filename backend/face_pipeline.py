"""
ZEEX AI - Face Pipeline
Shared building blocks: YOLOv8n-face detector + SFace embedder + cosine matcher.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class FaceDetector:
    def __init__(self, model_path: str, conf: float = 0.4, imgsz: int = 1280,
                 iou: float = 0.5, min_aspect: float = 0.55,
                 max_aspect: float = 1.8, device: str = "cpu"):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.iou = iou
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.device = device

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        results = self.model.predict(
            frame_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            verbose=False, device=self.device,
        )
        out: List[Tuple[int, int, int, int, float]] = []
        if not results:
            return out
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        h, w = frame_bgr.shape[:2]
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            x1 = max(0, int(x1)); y1 = max(0, int(y1))
            x2 = min(w - 1, int(x2)); y2 = min(h - 1, int(y2))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            ar = bw / float(bh)
            if ar < self.min_aspect or ar > self.max_aspect:
                continue
            out.append((x1, y1, x2, y2, float(c)))
        return out


class PersonDetector:
    PERSON_CLASS_ID = 0

    def __init__(self, model_path: str, conf: float = 0.5, imgsz: int = 960,
                 iou: float = 0.5, min_height_px: int = 70,
                 min_aspect_ratio: float = 1.4, max_aspect_ratio: float = 4.5,
                 max_area_frac: float = 0.55, device: str = "cpu"):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.iou = iou
        self.min_height_px = min_height_px
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.max_area_frac = max_area_frac
        self.device = device

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        results = self.model.predict(
            frame_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            classes=[self.PERSON_CLASS_ID], verbose=False, device=self.device,
        )
        out: List[Tuple[int, int, int, int, float]] = []
        if not results:
            return out
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            x1 = max(0, int(x1)); y1 = max(0, int(y1))
            x2 = min(w - 1, int(x2)); y2 = min(h - 1, int(y2))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            if bh < self.min_height_px:
                continue
            ar = bh / float(bw)
            if ar < self.min_aspect_ratio or ar > self.max_aspect_ratio:
                continue
            if frame_area > 0 and (bw * bh) / frame_area > self.max_area_frac:
                continue
            out.append((x1, y1, x2, y2, float(c)))
        return out


class FaceEmbedder:
    EMBED_DIM = 128

    def __init__(self, model_path: str):
        self.recognizer = cv2.FaceRecognizerSF.create(model_path, "", 0, 0)

    def _preprocess_crop(self, frame_bgr, box):
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            return None
        pad_x = int(bw * 0.15); pad_y = int(bh * 0.15)
        h, w = frame_bgr.shape[:2]
        cx1 = max(0, x1 - pad_x); cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x); cy2 = min(h, y2 + pad_y)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        ch, cw = crop.shape[:2]
        interp = cv2.INTER_AREA if (cw >= 112 and ch >= 112) else cv2.INTER_CUBIC
        return cv2.resize(crop, (112, 112), interpolation=interp)

    def embed(self, frame_bgr, box):
        aligned = self._preprocess_crop(frame_bgr, box)
        if aligned is None:
            return None
        feat = self.recognizer.feature(aligned)
        v = feat.flatten().astype(np.float32)
        n = np.linalg.norm(v)
        if n < 1e-9:
            return None
        return v / n


@dataclass
class WorkerRecord:
    worker_id: str
    name: str
    role: str = ""
    zone: str = ""
    shift: str = ""


@dataclass
class KnownFaces:
    embeddings: np.ndarray
    worker_ids: List[str]
    workers: dict

    @property
    def is_empty(self) -> bool:
        return self.embeddings.size == 0


def save_known_faces(known: KnownFaces, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump({
            "embeddings": known.embeddings,
            "worker_ids": known.worker_ids,
            "workers": {wid: vars(rec) for wid, rec in known.workers.items()},
        }, f)


def load_known_faces(path: str) -> KnownFaces:
    with open(path, "rb") as f:
        data = pickle.load(f)
    workers = {wid: WorkerRecord(**rec) for wid, rec in data["workers"].items()}
    return KnownFaces(
        embeddings=np.asarray(data["embeddings"], dtype=np.float32),
        worker_ids=list(data["worker_ids"]),
        workers=workers,
    )


@dataclass
class MatchResult:
    worker_id: Optional[str]
    name: str
    score: float
    record: Optional[WorkerRecord]


def match_embedding(query, known: KnownFaces, threshold: float) -> MatchResult:
    if known.is_empty:
        return MatchResult(None, "UNKNOWN", 0.0, None)
    sims = known.embeddings @ query
    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])
    if best_score < threshold:
        return MatchResult(None, "UNKNOWN", best_score, None)
    wid = known.worker_ids[best_idx]
    rec = known.workers.get(wid)
    name = rec.name if rec else wid
    return MatchResult(wid, name, best_score, rec)


def draw_label(frame, box, text, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    pad = 4
    label_y2 = y1
    label_y1 = max(0, y1 - th - 2 * pad)
    cv2.rectangle(frame, (x1, label_y1), (x1 + tw + 2 * pad, label_y2), color, -1)
    cv2.putText(frame, text, (x1 + pad, label_y2 - pad),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def resize_keep_aspect(frame, target_w: int):
    if target_w <= 0:
        return frame, 1.0
    h, w = frame.shape[:2]
    if w == target_w:
        return frame, 1.0
    scale = target_w / float(w)
    new_size = (target_w, int(round(h * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA), scale
