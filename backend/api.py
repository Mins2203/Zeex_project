"""
ZEEX AI CCTV - FastAPI orchestrator.

Endpoints:
  POST /api/auth/login                       -> JWT
  GET  /api/cameras                          -> list (id, zone, running, schedule)
  POST /api/cameras/{id}/start    (admin)    -> activate
  POST /api/cameras/{id}/stop     (admin)    -> deactivate
  GET  /api/cameras/{id}/frame    (user)     -> latest annotated JPEG
  GET  /api/cameras/{id}/status   (user)     -> live stats
  POST /api/cameras/{id}/settings (admin)    -> hyperparam update (in-memory + persisted)
  GET  /api/workers                          -> known workers (from encodings.pkl)
  GET  /api/health                           -> readiness
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Path as FPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import auth as auth_mod
from auth import (
    AuthService, LoginRequest, LoginResponse, UserOut,
    init_auth, get_auth, require_user, require_admin,
)
from cameras.registry import CameraRegistry
from config_loader import (
    load_config, save_config, resolved_camera_configs, update_camera_in_config,
)
from recognizer import FrameStats
from scheduler.scheduler import CameraScheduler
from sinks.csv_writer import CSVWriter
from sinks.s3_sync import S3Sync


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
USERS_PATH = BASE_DIR / "users.json"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


class AppState:
    cfg: dict = {}
    registry: Optional[CameraRegistry] = None
    scheduler: Optional[CameraScheduler] = None
    csv_writer: Optional[CSVWriter] = None
    s3_sync: Optional[S3Sync] = None


state = AppState()


def _resolve_models(cfg: dict) -> dict:
    g = cfg.get("globals", {}) or {}
    p = g.get("paths", {}) or {}
    return {
        "encodings_file": (BASE_DIR / p.get("encodings_file", "encodings.pkl")).resolve(),
        "yolo_face_model": (BASE_DIR / p.get("yolo_face_model", "models/yolov8n-face.pt")).resolve(),
        "yolo_person_model": (BASE_DIR / p.get("yolo_person_model", "models/yolov8n.pt")).resolve(),
        "sface_model": (BASE_DIR / p.get("sface_model", "models/face_recognition_sface_2021dec.onnx")).resolve(),
    }


def _wire_sinks(stats: FrameStats) -> None:
    """Called by every CameraWorker on each processed frame."""
    if state.csv_writer is None:
        return
    snap_key = ""
    if stats.alert_now and stats.last_snapshot_filename and state.s3_sync:
        snap_key = state.s3_sync.snapshot_key(
            stats.camera_id, stats.last_snapshot_filename,
        )
    state.csv_writer.write(stats, snapshot_s3_key=snap_key)


def _on_snapshot_bytes(camera_id: str, filename: str, jpeg_bytes: bytes,
                       meta: dict) -> None:
    """Direct-to-S3 snapshot upload. Recognizer hands us the JPEG bytes; no
    local file is written."""
    if state.s3_sync is None or not state.s3_sync.enabled:
        return
    state.s3_sync.put_snapshot_bytes(camera_id, filename, jpeg_bytes)
    try:
        import json as _json
        state.s3_sync.put_snapshot_meta(
            camera_id, filename, _json.dumps(meta, indent=2),
        )
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- Load config ----
    cfg = load_config(CONFIG_PATH)
    state.cfg = cfg
    g = cfg.get("globals", {}) or {}

    # ---- Auth ----
    auth_cfg = g.get("auth", {}) or {}
    init_auth(AuthService(
        users_path=USERS_PATH,
        jwt_secret=auth_cfg.get("jwt_secret", "CHANGE_ME"),
        jwt_expiry_hours=int(auth_cfg.get("jwt_expiry_hours", 12)),
    ))

    # ---- Sinks (S3-only; no local persistence) ----
    intervals = g.get("intervals", {}) or {}
    aws = g.get("aws", {}) or {}
    s3_sync = S3Sync(
        enabled=bool(aws.get("enabled", False)),
        region=str(aws.get("region", "ap-south-1")),
        bucket=str(aws.get("s3_bucket", "")),
        logs_prefix=str(aws.get("s3_logs_prefix", "logs")),
        snapshots_prefix=str(aws.get("s3_snapshots_prefix", "snapshots")),
    )
    state.s3_sync = s3_sync
    s3_sync.start()

    csv_writer = CSVWriter(
        s3=s3_sync,
        write_interval_seconds=float(intervals.get("log_write_seconds", 30)),
    )
    state.csv_writer = csv_writer

    # ---- Registry ----
    models = _resolve_models(cfg)
    sched_cfg = g.get("schedule", {}) or {}
    tz = sched_cfg.get("timezone", "Asia/Kolkata")
    registry = CameraRegistry(
        cam_configs=resolved_camera_configs(cfg),
        models=models,
        max_concurrent=int((g.get("limits") or {}).get("max_concurrent_cameras", 4)),
        snapshot_cadence_day_seconds=float(
            intervals.get("snapshot_seconds_day",
                          intervals.get("snapshot_seconds", 60))),
        snapshot_cadence_night_seconds=float(
            intervals.get("snapshot_seconds_night", 900)),
        day_start_hhmm=str(sched_cfg.get("day_start", "06:00")),
        day_end_hhmm=str(sched_cfg.get("day_end", "18:00")),
        timezone_name=tz,
        no_data_threshold_seconds=float(intervals.get("no_data_threshold_seconds", 10)),
        snapshot_quality=int(cfg.get("alerts_defaults", {}).get("snapshot_jpeg_quality", 85)),
        on_stats=_wire_sinks,
        on_snapshot_bytes=_on_snapshot_bytes,
    )
    state.registry = registry

    # ---- Scheduler ----
    sched = CameraScheduler(registry=registry, timezone=tz)
    sched.start()
    state.scheduler = sched

    log.info("startup complete: cameras=%d s3_enabled=%s bucket=%s",
             len(registry.cam_configs), s3_sync.enabled, s3_sync.bucket)
    try:
        yield
    finally:
        log.info("shutting down")
        if state.scheduler:
            state.scheduler.shutdown()
        if state.registry:
            state.registry.stop_all()
        if state.s3_sync:
            state.s3_sync.stop()


app = FastAPI(title="ZEEX CCTV Orchestrator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ===================== Auth =====================

@app.post("/api/auth/login", response_model=LoginResponse)
def login(req: LoginRequest):
    svc = get_auth()
    user = svc.authenticate(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = svc.make_token(user)
    return LoginResponse(
        token=token,
        user=UserOut(username=user["username"], role=user.get("role", "viewer")),
    )


@app.get("/api/auth/me", response_model=UserOut)
def me(user: dict = Depends(require_user)):
    return UserOut(username=user["sub"], role=user.get("role", "viewer"))


# ===================== Health =====================

@app.get("/api/health")
def health():
    g = state.cfg.get("globals", {}) or {}
    models = _resolve_models(state.cfg) if state.cfg else {}
    required = {k: Path(v).exists() for k, v in models.items()}
    return {
        "ok": all(required.values()),
        "s3_enabled": bool(state.s3_sync and state.s3_sync.enabled),
        "s3_bucket": state.s3_sync.bucket if state.s3_sync else "",
        "required_files": {k: str(v) for k, v in models.items()},
        "required_files_present": required,
        "timezone": (g.get("schedule") or {}).get("timezone", "?"),
    }


# ===================== Cameras =====================

@app.get("/api/cameras")
def list_cameras(_=Depends(require_user)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    return {"cameras": state.registry.list_cameras()}


@app.post("/api/cameras/{camera_id}/start")
def start_camera(camera_id: str = FPath(...), _=Depends(require_admin)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    res = state.registry.start(camera_id)
    if not res.get("ok"):
        raise HTTPException(400, res.get("error", "Failed to start"))
    return res


@app.post("/api/cameras/{camera_id}/stop")
def stop_camera(camera_id: str = FPath(...), _=Depends(require_admin)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    return state.registry.stop(camera_id)


@app.get("/api/cameras/{camera_id}/frame")
def camera_frame(camera_id: str = FPath(...), _=Depends(require_user)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    w = state.registry.get_worker(camera_id)
    if w is None:
        return Response(status_code=204)
    jpeg = w.latest_jpeg()
    if jpeg is None:
        return Response(status_code=204)
    return Response(
        content=jpeg, media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/cameras/{camera_id}/status")
def camera_status(camera_id: str = FPath(...), _=Depends(require_user)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    w = state.registry.get_worker(camera_id)
    if w is None:
        return {"running": False, "message": "not-started", "stats": {}}
    return {
        "running": w.running,
        "message": w.status_message,
        "stats": w.latest_stats(),
    }


class SettingsPatch(BaseModel):
    # in-memory + persisted to config.yaml
    threshold: Optional[float] = None
    detect_every: Optional[int] = None
    yolo_imgsz: Optional[int] = None
    yolo_conf: Optional[float] = None
    min_face: Optional[int] = None
    empty_zone_frames: Optional[int] = None
    person_enabled: Optional[bool] = None
    person_conf: Optional[float] = None
    min_people_required: Optional[int] = None
    low_people_frames: Optional[int] = None
    snapshot_cadence_day_seconds: Optional[float] = None
    snapshot_cadence_night_seconds: Optional[float] = None
    day_start_hhmm: Optional[str] = None  # global day-vs-night boundary
    day_end_hhmm: Optional[str] = None
    log_write_seconds: Optional[float] = None         # global CSV cadence
    no_data_threshold_seconds: Optional[float] = None # global NO_DATA detection threshold
    default_people: Optional[int] = None
    schedule_start: Optional[str] = None  # per-camera operating window
    schedule_end: Optional[str] = None
    enabled: Optional[bool] = None


@app.post("/api/cameras/{camera_id}/settings")
def update_settings(camera_id: str, req: SettingsPatch, _=Depends(require_admin)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")

    # Live-apply (only affects the running worker)
    worker_kwargs = {
        k: v for k, v in {
            "threshold": req.threshold,
            "detect_every": req.detect_every,
            "yolo_imgsz": req.yolo_imgsz,
            "yolo_conf": req.yolo_conf,
            "min_face": req.min_face,
            "empty_zone_frames": req.empty_zone_frames,
            "person_enabled": req.person_enabled,
            "person_conf": req.person_conf,
            "min_people_required": req.min_people_required,
            "low_people_frames": req.low_people_frames,
            "snapshot_cadence_day_seconds": req.snapshot_cadence_day_seconds,
            "snapshot_cadence_night_seconds": req.snapshot_cadence_night_seconds,
            "day_start_hhmm": req.day_start_hhmm,
            "day_end_hhmm": req.day_end_hhmm,
        }.items() if v is not None
    }
    # Other globals: CSV cadence + NO_DATA threshold (apply live to running workers + sinks).
    if req.log_write_seconds is not None and state.csv_writer is not None:
        state.csv_writer.write_interval = float(req.log_write_seconds)
    if req.no_data_threshold_seconds is not None and state.registry is not None:
        state.registry.no_data_threshold_seconds = float(req.no_data_threshold_seconds)
        for cid in state.registry.known_camera_ids():
            w = state.registry.get_worker(cid)
            if w is not None:
                w.no_data_threshold = float(req.no_data_threshold_seconds)

    if worker_kwargs:
        # Day/night settings are global (apply to all running workers).
        if (req.snapshot_cadence_day_seconds is not None
                or req.snapshot_cadence_night_seconds is not None
                or req.day_start_hhmm is not None
                or req.day_end_hhmm is not None):
            global_kwargs = {k: v for k, v in worker_kwargs.items()
                             if k in {"snapshot_cadence_day_seconds",
                                      "snapshot_cadence_night_seconds",
                                      "day_start_hhmm", "day_end_hhmm"}}
            for cid in state.registry.known_camera_ids():
                w = state.registry.get_worker(cid)
                if w is not None:
                    try:
                        w.apply_settings(**global_kwargs)
                    except Exception:
                        pass
            # Also update registry defaults so cameras started later inherit them.
            if req.snapshot_cadence_day_seconds is not None:
                state.registry.snapshot_cadence_day_seconds = float(req.snapshot_cadence_day_seconds)
            if req.snapshot_cadence_night_seconds is not None:
                state.registry.snapshot_cadence_night_seconds = float(req.snapshot_cadence_night_seconds)
            if req.day_start_hhmm is not None:
                state.registry.day_start_hhmm = req.day_start_hhmm
            if req.day_end_hhmm is not None:
                state.registry.day_end_hhmm = req.day_end_hhmm
            # Drop global keys from per-camera apply so we don't double-apply
            for k in ("snapshot_cadence_day_seconds", "snapshot_cadence_night_seconds",
                      "day_start_hhmm", "day_end_hhmm"):
                worker_kwargs.pop(k, None)
        if worker_kwargs:
            state.registry.apply_settings(camera_id, **worker_kwargs)

    # Persist to config.yaml so changes survive restart
    patch: dict = {}
    rec_patch = {}
    if req.threshold is not None: rec_patch["cosine_threshold"] = req.threshold
    if req.detect_every is not None: rec_patch["detect_every_n_frames"] = req.detect_every
    if req.yolo_imgsz is not None: rec_patch["yolo_imgsz"] = req.yolo_imgsz
    if req.yolo_conf is not None: rec_patch["yolo_conf"] = req.yolo_conf
    if req.min_face is not None: rec_patch["min_face_for_embed"] = req.min_face
    if req.empty_zone_frames is not None: rec_patch["empty_zone_threshold_frames"] = req.empty_zone_frames
    if rec_patch: patch["recognition"] = rec_patch

    per_patch = {}
    if req.person_enabled is not None: per_patch["enabled"] = req.person_enabled
    if req.person_conf is not None: per_patch["conf"] = req.person_conf
    if per_patch: patch["person_detection"] = per_patch

    alerts_patch = {}
    if req.low_people_frames is not None:
        alerts_patch["low_people_threshold_frames"] = req.low_people_frames
    if alerts_patch: patch["alerts"] = alerts_patch

    if req.default_people is not None: patch["default_people"] = req.default_people
    if req.enabled is not None: patch["enabled"] = req.enabled
    if req.schedule_start is not None or req.schedule_end is not None:
        patch["schedule"] = {}
        if req.schedule_start is not None: patch["schedule"]["start"] = req.schedule_start
        if req.schedule_end is not None: patch["schedule"]["end"] = req.schedule_end

    # Persist global day/night cadence + window + intervals to config.yaml
    cfg_dirty = False
    has_global_change = any(v is not None for v in (
        req.snapshot_cadence_day_seconds, req.snapshot_cadence_night_seconds,
        req.day_start_hhmm, req.day_end_hhmm,
        req.log_write_seconds, req.no_data_threshold_seconds,
    ))
    if has_global_change:
        g = state.cfg.setdefault("globals", {})
        intervals_blk = g.setdefault("intervals", {})
        sched_blk = g.setdefault("schedule", {})
        if req.snapshot_cadence_day_seconds is not None:
            intervals_blk["snapshot_seconds_day"] = float(req.snapshot_cadence_day_seconds)
        if req.snapshot_cadence_night_seconds is not None:
            intervals_blk["snapshot_seconds_night"] = float(req.snapshot_cadence_night_seconds)
        if req.log_write_seconds is not None:
            intervals_blk["log_write_seconds"] = float(req.log_write_seconds)
        if req.no_data_threshold_seconds is not None:
            intervals_blk["no_data_threshold_seconds"] = float(req.no_data_threshold_seconds)
        if req.day_start_hhmm is not None:
            sched_blk["day_start"] = req.day_start_hhmm
        if req.day_end_hhmm is not None:
            sched_blk["day_end"] = req.day_end_hhmm
        cfg_dirty = True

    if patch:
        ok = update_camera_in_config(state.cfg, camera_id, patch)
        if ok:
            cfg_dirty = True
            new_resolved = resolved_camera_configs(state.cfg)
            if camera_id in new_resolved:
                state.registry.update_cam_config(camera_id, new_resolved[camera_id])
                if state.scheduler is not None:
                    state.scheduler.reschedule_one(camera_id)

    if cfg_dirty:
        save_config(state.cfg, CONFIG_PATH)

    return {"ok": True, "camera_id": camera_id}


# ===================== Workers =====================

@app.get("/api/workers")
def workers(_=Depends(require_user)):
    if state.registry is None:
        raise HTTPException(503, "Registry not ready")
    # Workers list comes from the encodings.pkl loaded by any FrameRecognizer.
    for cam_id in state.registry.known_camera_ids():
        w = state.registry.get_worker(cam_id)
        if w is not None:
            return {"workers": w.recognizer.workers_payload()}
    # No worker exists yet -> spin up a temporary recognizer just to load encodings
    from face_pipeline import load_known_faces
    enc_path = _resolve_models(state.cfg)["encodings_file"]
    if not Path(enc_path).exists():
        return {"workers": []}
    known = load_known_faces(str(enc_path))
    counts: dict = {}
    for wid in known.worker_ids:
        counts[wid] = counts.get(wid, 0) + 1
    return {"workers": [
        {"worker_id": wid, "name": rec.name, "role": rec.role,
         "zone": rec.zone, "shift": rec.shift, "encodings": counts.get(wid, 0)}
        for wid, rec in known.workers.items()
    ]}
