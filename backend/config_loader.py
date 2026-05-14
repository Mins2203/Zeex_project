"""Load + merge config.yaml into per-camera resolved configs."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base) if base else {}
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolved_camera_configs(cfg: dict) -> Dict[str, dict]:
    """Returns {camera_id: resolved_camera_block} with defaults merged in."""
    rec_def = cfg.get("recognition_defaults", {}) or {}
    per_def = cfg.get("person_detection_defaults", {}) or {}
    alt_def = cfg.get("alerts_defaults", {}) or {}
    sched_def_start = cfg.get("globals", {}).get("schedule", {}).get("default_start", "06:00")
    sched_def_end = cfg.get("globals", {}).get("schedule", {}).get("default_end", "22:00")

    resolved: Dict[str, dict] = {}
    for cam in cfg.get("cameras", []) or []:
        cam_id = str(cam.get("camera_id", "")).strip()
        if not cam_id:
            continue
        sched = cam.get("schedule") or {}
        resolved[cam_id] = {
            "camera_id": cam_id,
            "zone_id": str(cam.get("zone_id", "Zone-?")),
            "rtsp_url": str(cam.get("rtsp_url", "")),
            "default_people": int(cam.get("default_people", 1)),
            "enabled": bool(cam.get("enabled", False)),
            "schedule": {
                "start": str(sched.get("start", sched_def_start)),
                "end": str(sched.get("end", sched_def_end)),
            },
            "recognition": _merge(rec_def, cam.get("recognition") or {}),
            "person_detection": _merge(per_def, cam.get("person_detection") or {}),
            "alerts": _merge(alt_def, cam.get("alerts") or {}),
            "roi": cam.get("roi") or {"enabled": False, "polygon": [], "draw": False},
        }
    return resolved


def list_camera_ids(cfg: dict) -> List[str]:
    return [str(c.get("camera_id", "")) for c in (cfg.get("cameras") or []) if c.get("camera_id")]


def find_camera_entry(cfg: dict, camera_id: str) -> dict | None:
    for cam in cfg.get("cameras", []) or []:
        if str(cam.get("camera_id", "")) == camera_id:
            return cam
    return None


def update_camera_in_config(cfg: dict, camera_id: str, patch: dict) -> bool:
    """Mutates cfg in place. Returns True if camera was found and updated.

    `patch` keys recognised:
      enabled, default_people, schedule.start, schedule.end,
      recognition.{...}, person_detection.{...}, alerts.{...}, rtsp_url, zone_id
    """
    entry = find_camera_entry(cfg, camera_id)
    if entry is None:
        return False
    for k, v in (patch or {}).items():
        if k in {"recognition", "person_detection", "alerts", "schedule"} and isinstance(v, dict):
            entry[k] = _merge(entry.get(k) or {}, v)
        else:
            entry[k] = v
    return True
