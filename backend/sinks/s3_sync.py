"""Direct-to-S3 sink. No local fallback.

When enabled, CSV rows live in CSVWriter's in-memory buffer and the full day's
CSV is re-PUT on each write interval. Snapshots are PUT as bytes immediately.

When disabled (aws.enabled=false), all uploads are no-ops and a loud warning
is logged on startup so the user knows data is being dropped.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional, Dict

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
    _BOTO_OK = True
except Exception:
    _BOTO_OK = False

log = logging.getLogger("s3_sync")


class S3Sync:
    def __init__(self, enabled: bool, region: str, bucket: str,
                 logs_prefix: str, snapshots_prefix: str):
        self.enabled = bool(enabled) and _BOTO_OK
        self.region = region
        self.bucket = (bucket or "").strip()
        self.logs_prefix = logs_prefix.strip("/")
        self.snapshots_prefix = snapshots_prefix.strip("/")
        self._client = None
        self._last_err_log: Dict[str, float] = {}
        self._err_log_min_interval = 300.0

        if not _BOTO_OK and enabled:
            log.warning("boto3 not importable; S3 disabled — data WILL be dropped")
        if not self.bucket and enabled:
            log.warning("aws.s3_bucket is empty; S3 disabled — data WILL be dropped")
            self.enabled = False

        if not self.enabled:
            log.warning(
                "S3 is DISABLED. With local storage off, logs and snapshots "
                "will be DROPPED. Set globals.aws.enabled=true and configure "
                "the bucket + IAM role to retain data."
            )
            return

        try:
            self._client = boto3.client("s3", region_name=region)
            self._client.head_bucket(Bucket=self.bucket)
            log.info("S3 ready: bucket=%s region=%s logs=%s snapshots=%s",
                     self.bucket, region, self.logs_prefix, self.snapshots_prefix)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "?")
            log.error("S3 canary head_bucket failed (code=%s): %s. "
                      "Check bucket name, IAM role, and bucket region.", code, e)
            self._client = None
            self.enabled = False
        except (BotoCoreError, Exception) as e:
            log.error("S3 canary head_bucket failed: %s", e)
            self._client = None
            self.enabled = False

    # ---------- keys ----------

    def csv_key(self, camera_id: str, dt: Optional[datetime] = None) -> str:
        dt = dt or datetime.now(timezone.utc)
        return f"{self.logs_prefix}/{dt.strftime('%Y-%m-%d')}/{camera_id}.csv"

    def snapshot_key(self, camera_id: str, filename: str,
                     dt: Optional[datetime] = None) -> str:
        dt = dt or datetime.now(timezone.utc)
        return f"{self.snapshots_prefix}/{dt.strftime('%Y-%m-%d')}/{camera_id}/{filename}"

    # ---------- error log throttling ----------

    def _log_err(self, key: str, msg: str, exc: BaseException) -> None:
        now = time.time()
        last = self._last_err_log.get(key, 0.0)
        if (now - last) >= self._err_log_min_interval:
            self._last_err_log[key] = now
            log.warning("%s: %s", msg, exc)

    # ---------- byte-based uploads ----------

    def put_csv_text(self, camera_id: str, dt: datetime, csv_text: str) -> Optional[str]:
        if not self.enabled or self._client is None:
            return None
        key = self.csv_key(camera_id, dt)
        try:
            self._client.put_object(
                Bucket=self.bucket, Key=key,
                Body=csv_text.encode("utf-8"),
                ContentType="text/csv",
            )
            return key
        except (BotoCoreError, ClientError) as e:
            self._log_err(f"csv:{key}", f"CSV put failed for {key}", e)
            return None
        except Exception as e:
            self._log_err(f"csv:{key}", f"CSV put error for {key}", e)
            return None

    def get_csv_text(self, camera_id: str, dt: datetime) -> Optional[str]:
        """Used at startup / new-day rollover to recover the existing CSV."""
        if not self.enabled or self._client is None:
            return None
        key = self.csv_key(camera_id, dt)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            body = resp["Body"].read()
            return body.decode("utf-8", errors="replace")
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404"}:
                return None
            self._log_err(f"csv-get:{key}", f"CSV get failed for {key}", e)
            return None
        except Exception:
            return None

    def put_snapshot_bytes(self, camera_id: str, filename: str,
                           jpeg_bytes: bytes,
                           dt: Optional[datetime] = None) -> Optional[str]:
        if not self.enabled or self._client is None:
            return None
        key = self.snapshot_key(camera_id, filename, dt=dt)
        try:
            self._client.put_object(
                Bucket=self.bucket, Key=key,
                Body=jpeg_bytes,
                ContentType="image/jpeg",
            )
            return key
        except (BotoCoreError, ClientError) as e:
            self._log_err(f"snap:{camera_id}", f"snapshot put failed for {key}", e)
            return None
        except Exception as e:
            self._log_err(f"snap:{camera_id}", f"snapshot put error for {key}", e)
            return None

    def put_snapshot_meta(self, camera_id: str, filename: str,
                          meta_json: str,
                          dt: Optional[datetime] = None) -> Optional[str]:
        if not self.enabled or self._client is None:
            return None
        # Replace .jpg with .json
        meta_filename = filename.rsplit(".", 1)[0] + ".json"
        key = self.snapshot_key(camera_id, meta_filename, dt=dt)
        try:
            self._client.put_object(
                Bucket=self.bucket, Key=key,
                Body=meta_json.encode("utf-8"),
                ContentType="application/json",
            )
            return key
        except Exception:
            return None

    # ---------- lifecycle ----------

    def start(self) -> None:
        # Kept for API parity with the older disk-watching sync. No background
        # loop is needed because every write is direct.
        pass

    def stop(self, _timeout: float = 5.0) -> None:
        pass
