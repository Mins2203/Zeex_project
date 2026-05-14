"""
ZEEX AI - Encode Faces (multi-camera deploy variant).

Walks a dataset/ folder of <worker_id>/<image>.jpg, runs YOLOv8n-face + SFace,
joins with workers.csv metadata, writes encodings.pkl.

Usage:
    python encode_faces.py \
        --dataset /var/zeex/dataset \
        --workers-csv /var/zeex/workers.csv \
        --config config.yaml \
        --out encodings.pkl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from face_pipeline import (
    FaceDetector, FaceEmbedder, KnownFaces, WorkerRecord,
    load_yaml, save_known_faces,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_workers_csv(csv_path: Path) -> dict:
    if not csv_path.exists():
        print(f"[!] workers.csv not found at {csv_path} - proceeding without metadata.")
        return {}
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    if "worker_id" not in df.columns:
        raise ValueError("workers.csv must contain a 'worker_id' column")
    workers: dict = {}
    for _, row in df.iterrows():
        wid = str(row["worker_id"]).strip()
        if not wid:
            continue
        workers[wid] = WorkerRecord(
            worker_id=wid,
            name=row.get("name", "").strip(),
            role=row.get("role", "").strip(),
            zone=row.get("zone", "").strip(),
            shift=row.get("shift", "").strip(),
        )
    return workers


def pick_largest_face(boxes):
    if not boxes:
        return None
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dataset", required=True,
                    help="Folder containing <worker_id>/<image>.jpg subfolders")
    ap.add_argument("--workers-csv", required=True)
    ap.add_argument("--out", default="encodings.pkl")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    g = cfg.get("globals", {}) or {}
    paths = g.get("paths", {}) or {}
    rec = cfg.get("recognition_defaults", {}) or {}
    base = Path(args.config).resolve().parent

    yolo_path = (base / paths.get("yolo_face_model", "models/yolov8n-face.pt")).resolve()
    sface_path = (base / paths.get("sface_model", "models/face_recognition_sface_2021dec.onnx")).resolve()

    dataset_dir = Path(args.dataset).resolve()
    workers_csv = Path(args.workers_csv).resolve()
    out_path = Path(args.out).resolve()

    print(f"[i] dataset:     {dataset_dir}")
    print(f"[i] workers_csv: {workers_csv}")
    print(f"[i] out:         {out_path}")
    print(f"[i] yolo:        {yolo_path}")
    print(f"[i] sface:       {sface_path}")

    if not dataset_dir.exists():
        print(f"[X] dataset folder missing: {dataset_dir}")
        return 1

    workers_meta = load_workers_csv(workers_csv)
    detector = FaceDetector(
        str(yolo_path),
        conf=float(rec.get("yolo_conf", 0.30)),
        imgsz=int(rec.get("yolo_imgsz", 1280)),
    )
    embedder = FaceEmbedder(str(sface_path))

    embeddings, worker_ids, enrolled = [], [], {}
    total_imgs = total_ok = total_no_face = 0

    for wdir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        wid = wdir.name.strip()
        rec_obj = workers_meta.get(wid) or WorkerRecord(worker_id=wid, name=wid)
        per_worker = 0
        for img_path in sorted(wdir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            total_imgs += 1
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            boxes = detector.detect(img)
            best = pick_largest_face(boxes)
            if best is None:
                total_no_face += 1
                print(f"  [!] no face: {wid}/{img_path.name}")
                continue
            x1, y1, x2, y2, _ = best
            emb = embedder.embed(img, (x1, y1, x2, y2))
            if emb is None:
                continue
            embeddings.append(emb); worker_ids.append(wid)
            per_worker += 1; total_ok += 1
        if per_worker > 0:
            enrolled[wid] = rec_obj
            print(f"  [+] {wid} ({rec_obj.name or '?'}): {per_worker} encodings")

    if not embeddings:
        print("[X] no embeddings extracted")
        return 2

    known = KnownFaces(
        embeddings=np.vstack(embeddings).astype(np.float32),
        worker_ids=worker_ids,
        workers=enrolled,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_known_faces(known, str(out_path))
    print(f"[i] images={total_imgs} ok={total_ok} no_face={total_no_face} workers={len(enrolled)}")
    print(f"[i] saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
