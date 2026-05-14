"""Camera registry. Holds all CameraWorker instances and gates concurrency."""
from __future__ import annotations

import threading
from typing import Callable, Dict, List, Optional

from cameras.worker import CameraWorker


class CameraRegistry:
    def __init__(self, cam_configs: Dict[str, dict], models: dict,
                 max_concurrent: int,
                 snapshot_cadence_day_seconds: float,
                 snapshot_cadence_night_seconds: float,
                 day_start_hhmm: str, day_end_hhmm: str, timezone_name: str,
                 no_data_threshold_seconds: float,
                 snapshot_quality: int,
                 on_stats: Optional[Callable] = None,
                 on_snapshot_bytes: Optional[Callable] = None):
        self.cam_configs = dict(cam_configs)
        self.models = models
        self.max_concurrent = int(max_concurrent)
        self.snapshot_cadence_day_seconds = snapshot_cadence_day_seconds
        self.snapshot_cadence_night_seconds = snapshot_cadence_night_seconds
        self.day_start_hhmm = day_start_hhmm
        self.day_end_hhmm = day_end_hhmm
        self.timezone_name = timezone_name
        self.no_data_threshold_seconds = no_data_threshold_seconds
        self.snapshot_quality = snapshot_quality
        self._on_stats = on_stats
        self._on_snapshot_bytes = on_snapshot_bytes

        self._lock = threading.Lock()
        self._workers: Dict[str, CameraWorker] = {}

    def list_cameras(self) -> List[dict]:
        out = []
        for cam_id, cfg in self.cam_configs.items():
            w = self._workers.get(cam_id)
            out.append({
                "camera_id": cam_id,
                "zone_id": cfg["zone_id"],
                "rtsp_url": cfg["rtsp_url"],
                "default_people": cfg["default_people"],
                "enabled": cfg["enabled"],
                "schedule": cfg["schedule"],
                "running": bool(w and w.running),
                "status": w.status_message if w else "not-started",
                "receiving_data": bool(w and w.is_receiving_data()) if w else False,
            })
        return out

    def known_camera_ids(self) -> List[str]:
        return list(self.cam_configs.keys())

    def _make_worker(self, cam_id: str) -> CameraWorker:
        cfg = self.cam_configs[cam_id]
        return CameraWorker(
            cam_cfg=cfg, models=self.models,
            snapshot_cadence_day_seconds=self.snapshot_cadence_day_seconds,
            snapshot_cadence_night_seconds=self.snapshot_cadence_night_seconds,
            day_start_hhmm=self.day_start_hhmm,
            day_end_hhmm=self.day_end_hhmm,
            timezone_name=self.timezone_name,
            no_data_threshold_seconds=self.no_data_threshold_seconds,
            snapshot_quality=self.snapshot_quality,
            on_stats=self._on_stats,
            on_snapshot_bytes=self._on_snapshot_bytes,
        )

    def start(self, cam_id: str) -> dict:
        with self._lock:
            if cam_id not in self.cam_configs:
                return {"ok": False, "error": f"Unknown camera {cam_id}"}
            running = [w for w in self._workers.values() if w.running]
            if (cam_id not in self._workers or not self._workers[cam_id].running) \
                    and len(running) >= self.max_concurrent:
                return {"ok": False,
                        "error": f"Concurrency limit reached ({self.max_concurrent})"}
            w = self._workers.get(cam_id)
            if w is None:
                w = self._make_worker(cam_id)
                self._workers[cam_id] = w
            if not w.running:
                w.start()
            return {"ok": True, "camera_id": cam_id, "running": True}

    def stop(self, cam_id: str) -> dict:
        with self._lock:
            w = self._workers.get(cam_id)
            if not w:
                return {"ok": True, "camera_id": cam_id, "running": False}
        w.stop()
        return {"ok": True, "camera_id": cam_id, "running": False}

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for w in workers:
            try:
                w.stop()
            except Exception:
                pass

    def get_worker(self, cam_id: str) -> Optional[CameraWorker]:
        return self._workers.get(cam_id)

    def apply_settings(self, cam_id: str, **kwargs) -> dict:
        w = self._workers.get(cam_id)
        if w is None:
            return {"ok": False, "error": "Camera not started"}
        w.apply_settings(**kwargs)
        return {"ok": True}

    def update_cam_config(self, cam_id: str, new_cfg: dict) -> None:
        self.cam_configs[cam_id] = new_cfg
