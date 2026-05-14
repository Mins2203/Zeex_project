"""Per-camera worker. Owns RTSPSource + FrameRecognizer + sink callbacks.

Snapshots and CSV rows go directly to S3 via callbacks — no local disk
involvement.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict
from typing import Callable, Optional

import cv2

from recognizer import FrameRecognizer, FrameStats
from cameras.sources import RTSPSource


class CameraWorker:
    def __init__(self, cam_cfg: dict, models: dict,
                 snapshot_cadence_day_seconds: float,
                 snapshot_cadence_night_seconds: float,
                 day_start_hhmm: str, day_end_hhmm: str, timezone_name: str,
                 no_data_threshold_seconds: float,
                 snapshot_quality: int,
                 on_stats: Optional[Callable[[FrameStats], None]] = None,
                 on_snapshot_bytes: Optional[Callable[[str, str, bytes, dict], None]] = None):
        self.camera_id = cam_cfg["camera_id"]
        self.zone_id = cam_cfg["zone_id"]
        self.rtsp_url = cam_cfg["rtsp_url"]
        self.cam_cfg = cam_cfg
        self.no_data_threshold = float(no_data_threshold_seconds)

        self.recognizer = FrameRecognizer(
            cam_cfg=cam_cfg,
            models=models,
            snapshot_cadence_day_seconds=snapshot_cadence_day_seconds,
            snapshot_cadence_night_seconds=snapshot_cadence_night_seconds,
            day_start_hhmm=day_start_hhmm,
            day_end_hhmm=day_end_hhmm,
            timezone_name=timezone_name,
            snapshot_quality=snapshot_quality,
            on_snapshot_bytes=on_snapshot_bytes,
        )
        self.source = RTSPSource(self.rtsp_url, name=self.camera_id)

        self._on_stats = on_stats

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_stats: dict = {}
        self._running = False
        self._message = "idle"
        self._last_frame_ts = 0.0
        self._last_no_data_emit_ts = 0.0

    @property
    def running(self) -> bool:
        return self._running

    @property
    def status_message(self) -> str:
        return f"{self._message} (src={self.source.status})"

    def is_receiving_data(self) -> bool:
        if self._last_frame_ts == 0.0:
            return False
        return (time.time() - self._last_frame_ts) < self.no_data_threshold

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._stop.clear()
            self.recognizer.reset_tracker_state()
            self.source.start()
            self._last_frame_ts = 0.0
            self._last_no_data_emit_ts = 0.0
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name=f"cam-{self.camera_id}")
            self._running = True
            self._message = "starting"
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self.source.stop(timeout=timeout)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._message = "stopped"

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def latest_stats(self) -> dict:
        with self._lock:
            return dict(self._latest_stats)

    def apply_settings(self, **kwargs) -> None:
        self.recognizer.apply_settings(**kwargs)

    def _emit_no_data(self) -> None:
        now = time.time()
        secs = int(now - self._last_frame_ts) if self._last_frame_ts > 0 else -1
        msg = (f"No data received from camera ({secs}s)"
               if secs >= 0 else "No data received from camera")
        stats = FrameStats(
            camera_id=self.camera_id,
            zone_id=self.zone_id,
            default_people=self.recognizer.default_people,
            alert_now=True,
            alert_type="NO_DATA",
            alert_message=msg,
            no_data=True,
            zone_status="NO_DATA",
        )
        with self._lock:
            self._latest_stats = asdict(stats)
            self._message = "no-data"
        if self._on_stats is not None:
            try:
                self._on_stats(stats)
            except Exception:
                pass
        self._last_no_data_emit_ts = now

    def _loop(self) -> None:
        last_id = 0
        try:
            while not self._stop.is_set():
                frame, last_id = self.source.latest(last_id)
                if frame is None:
                    now = time.time()
                    if (self._last_frame_ts == 0.0
                            or (now - self._last_frame_ts) > self.no_data_threshold):
                        if (now - self._last_no_data_emit_ts) >= 5.0:
                            self._emit_no_data()
                    time.sleep(0.05)
                    continue

                self._last_frame_ts = time.time()
                annotated, stats = self.recognizer.process(frame)
                ok, jpeg = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78],
                )
                if not ok:
                    continue
                with self._lock:
                    self._latest_jpeg = jpeg.tobytes()
                    self._latest_stats = asdict(stats)
                    self._message = "running"
                if self._on_stats is not None:
                    try:
                        self._on_stats(stats)
                    except Exception:
                        pass
        finally:
            with self._lock:
                self._running = False
                self._message = "stopped"
