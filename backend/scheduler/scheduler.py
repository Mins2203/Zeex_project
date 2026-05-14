"""Per-camera time-window scheduler.

For each enabled camera, schedule a daily start at HH:MM and stop at HH:MM
(local TZ from config.globals.schedule.timezone). On boot, also auto-start
cameras whose current local time is within their window.
"""
from __future__ import annotations

import logging
from datetime import datetime, time as dt_time
from typing import Dict

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None  # type: ignore

from cameras.registry import CameraRegistry

log = logging.getLogger("scheduler")


def _parse_hhmm(s: str) -> dt_time:
    h, m = s.split(":")
    return dt_time(hour=int(h), minute=int(m))


def _within_window(now: dt_time, start: dt_time, end: dt_time) -> bool:
    if start <= end:
        return start <= now < end
    return now >= start or now < end  # window wraps midnight


class CameraScheduler:
    def __init__(self, registry: CameraRegistry, timezone: str = "Asia/Kolkata"):
        self.registry = registry
        self.tz_name = timezone
        self.tz = ZoneInfo(timezone) if ZoneInfo else None
        self._sched = BackgroundScheduler(timezone=timezone)
        self._jobs: Dict[str, list[str]] = {}  # cam_id -> [start_job, stop_job]

    def _now_local(self) -> dt_time:
        now = datetime.now(self.tz) if self.tz else datetime.now()
        return now.time()

    def _schedule_camera(self, cam_id: str, cfg: dict) -> None:
        for old_job in self._jobs.get(cam_id, []):
            try:
                self._sched.remove_job(old_job)
            except Exception:
                pass
        self._jobs[cam_id] = []
        if not cfg.get("enabled"):
            return

        start = _parse_hhmm(cfg["schedule"]["start"])
        end = _parse_hhmm(cfg["schedule"]["end"])

        start_job = self._sched.add_job(
            self._start_cam, args=[cam_id],
            trigger=CronTrigger(hour=start.hour, minute=start.minute,
                                timezone=self.tz_name),
            id=f"start-{cam_id}", replace_existing=True,
        )
        stop_job = self._sched.add_job(
            self._stop_cam, args=[cam_id],
            trigger=CronTrigger(hour=end.hour, minute=end.minute,
                                timezone=self.tz_name),
            id=f"stop-{cam_id}", replace_existing=True,
        )
        self._jobs[cam_id] = [start_job.id, stop_job.id]

        # Auto-start if currently in-window
        if _within_window(self._now_local(), start, end):
            self._start_cam(cam_id)

    def _start_cam(self, cam_id: str) -> None:
        log.info("scheduler: starting %s", cam_id)
        res = self.registry.start(cam_id)
        if not res.get("ok"):
            log.warning("scheduler: start failed for %s: %s", cam_id, res.get("error"))

    def _stop_cam(self, cam_id: str) -> None:
        log.info("scheduler: stopping %s", cam_id)
        self.registry.stop(cam_id)

    def reschedule_all(self) -> None:
        for cam_id, cfg in self.registry.cam_configs.items():
            self._schedule_camera(cam_id, cfg)

    def reschedule_one(self, cam_id: str) -> None:
        cfg = self.registry.cam_configs.get(cam_id)
        if cfg is not None:
            self._schedule_camera(cam_id, cfg)

    def start(self) -> None:
        self._sched.start()
        self.reschedule_all()

    def shutdown(self) -> None:
        try:
            self._sched.shutdown(wait=False)
        except Exception:
            pass
