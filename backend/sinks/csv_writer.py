"""S3-direct CSV writer.

For each (camera_id, UTC date) the day's rows live in memory. On every write
(rate-limited to write_interval_seconds), the full CSV text is re-PUT to S3
at logs/<YYYY-MM-DD>/<camera_id>.csv. No local files are written.

On the first write of a new (camera, date), we try to GET the existing CSV
from S3 first so a backend restart mid-day doesn't lose earlier rows.
"""
from __future__ import annotations

import csv
import io
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from recognizer import FrameStats
from sinks.s3_sync import S3Sync

log = logging.getLogger("csv_writer")


CSV_COLUMNS = [
    "timestamp_utc", "camera_id", "zone_id", "default_people",
    "people_in_frame", "known_count", "unknown_count", "known_worker_ids",
    "alert_type", "alert_message", "snapshot_s3_key",
]


class CSVWriter:
    """Thread-safe in-memory + S3-direct CSV sink."""

    def __init__(self, s3: S3Sync, write_interval_seconds: float):
        self.s3 = s3
        self.write_interval = float(write_interval_seconds)
        self._lock = threading.Lock()
        self._buffers: Dict[Tuple[str, str], List[dict]] = {}
        self._last_write: Dict[str, float] = {}
        self._seeded: set[Tuple[str, str]] = set()

    @staticmethod
    def _serialize(rows: List[dict]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        return buf.getvalue()

    def _seed_from_s3(self, key: Tuple[str, str], dt: datetime) -> None:
        """Best-effort: GET the existing CSV from S3 so this day's earlier
        rows survive a backend restart. No-op if not enabled / not found."""
        if not self.s3.enabled:
            return
        cam_id, _date_str = key
        text = self.s3.get_csv_text(cam_id, dt)
        if not text:
            return
        rows: List[dict] = []
        try:
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                # Only carry forward fields we expect
                rows.append({c: row.get(c, "") for c in CSV_COLUMNS})
        except Exception as e:
            log.warning("Failed parsing existing CSV for %s/%s: %s",
                        cam_id, _date_str, e)
            return
        if rows:
            self._buffers[key] = rows
            log.info("CSV seeded from S3 for %s (%d rows)", cam_id, len(rows))

    def write(self, stats: FrameStats, *, snapshot_s3_key: str = "",
              force: bool = False) -> Optional[str]:
        cam = stats.camera_id
        if not cam:
            return None
        now = time.time()
        with self._lock:
            last = self._last_write.get(cam, 0.0)
            if not force and (now - last) < self.write_interval:
                return None
            self._last_write[cam] = now

        dt = datetime.now(timezone.utc)
        date_str = dt.strftime("%Y-%m-%d")
        key = (cam, date_str)
        ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        row = {
            "timestamp_utc": ts,
            "camera_id": cam,
            "zone_id": stats.zone_id,
            "default_people": stats.default_people,
            "people_in_frame": stats.total_people_count,
            "known_count": stats.known_count,
            "unknown_count": stats.unknown_count,
            "known_worker_ids": "|".join(stats.known_worker_ids),
            "alert_type": stats.alert_type,
            "alert_message": stats.alert_message,
            "snapshot_s3_key": snapshot_s3_key,
        }

        with self._lock:
            if key not in self._seeded:
                self._seeded.add(key)
                # Seed only once per (cam, date). If S3 is disabled or the file
                # doesn't exist this returns immediately.
                self._seed_from_s3(key, dt)
            self._buffers.setdefault(key, []).append(row)
            csv_text = self._serialize(self._buffers[key])

        s3_key = self.s3.put_csv_text(cam, dt, csv_text)
        if s3_key is None and self.s3.enabled:
            # PUT failed but row is still in buffer — next interval will
            # re-PUT the full state, so we self-heal automatically.
            pass
        return s3_key
