"use client";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  CameraInfo, cameraStatus, clearAuth, getUser, listCameras,
  startCamera, stopCamera, updateSettings,
} from "@/lib/api";

/**
 * Each setting has its own "Apply" checkbox. Only fields whose checkbox is
 * checked are sent in the PATCH on Save. Unchecked fields are left alone on
 * the backend (which keeps using the current config / live value).
 *
 * Settings are split into:
 *   - Per-camera: applied only to the currently-selected camera
 *   - Global   : applied to all cameras + persisted in globals.* in config.yaml
 */

type Settings = {
  // per-camera
  threshold: number;
  detect_every: number;
  yolo_imgsz: number;
  yolo_conf: number;
  min_face: number;
  empty_zone_frames: number;
  person_enabled: boolean;
  person_conf: number;
  default_people: number;
  low_people_frames: number;
  schedule_start: string;
  schedule_end: string;
  // global
  snapshot_cadence_day_seconds: number;
  snapshot_cadence_night_seconds: number;
  day_start_hhmm: string;
  day_end_hhmm: string;
  log_write_seconds: number;
  no_data_threshold_seconds: number;
};

type Apply = Record<keyof Settings, boolean>;

const DEFAULTS: Settings = {
  threshold: 0.55, detect_every: 3, yolo_imgsz: 640, yolo_conf: 0.30,
  min_face: 24, empty_zone_frames: 8, person_enabled: true, person_conf: 0.25,
  default_people: 2, low_people_frames: 5,
  schedule_start: "06:00", schedule_end: "22:00",
  snapshot_cadence_day_seconds: 60, snapshot_cadence_night_seconds: 900,
  day_start_hhmm: "06:00", day_end_hhmm: "18:00",
  log_write_seconds: 30, no_data_threshold_seconds: 10,
};

function noneApply(): Apply {
  const out: any = {};
  for (const k of Object.keys(DEFAULTS)) out[k] = false;
  return out as Apply;
}

// Translate Settings field names -> backend SettingsPatch field names.
// Most match 1:1; only a few diverge.
const FIELD_TO_PATCH: Partial<Record<keyof Settings, string>> = {
  // identity translations omitted -- only renames listed
};

export default function AdminPage() {
  const router = useRouter();
  const [user] = useState(() => getUser());
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [selected, setSelected] = useState("");
  const [running, setRunning] = useState(false);
  const [settings, setSettings] = useState<Settings>(DEFAULTS);
  const [apply, setApply] = useState<Apply>(noneApply());
  const [msg, setMsg] = useState<string>("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!user) { router.replace("/login"); return; }
    if (user.role !== "admin") { router.replace("/viewer"); return; }
  }, [user, router]);

  // Initial fetch + periodic refresh so dropdown text is live (off/live).
  useEffect(() => {
    let cancel = false;
    async function refresh() {
      try {
        const cs = await listCameras();
        if (cancel) return;
        setCameras(cs);
        setSelected((cur) => cur || cs[0]?.camera_id || "");
        const cur = cs.find((c) => c.camera_id === (selected || cs[0]?.camera_id));
        if (cur) {
          setRunning(cur.running);
          setSettings((s) => ({
            ...s,
            default_people: cur.default_people,
            schedule_start: cur.schedule.start,
            schedule_end: cur.schedule.end,
          }));
        }
      } catch {}
    }
    refresh();
    const id = setInterval(refresh, 2000);
    return () => { cancel = true; clearInterval(id); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  // Poll running state per selected camera (faster feedback than the list poll).
  useEffect(() => {
    if (!selected) return;
    let cancel = false;
    const id = setInterval(async () => {
      try {
        const s = await cameraStatus(selected);
        if (!cancel) setRunning(s.running);
      } catch {}
    }, 1500);
    return () => { cancel = true; clearInterval(id); };
  }, [selected]);

  async function doStart() {
    setBusy(true); setMsg("");
    try { await startCamera(selected); setMsg("Started"); }
    catch (e: any) { setMsg(`Error: ${e.message}`); }
    finally { setBusy(false); }
  }
  async function doStop() {
    setBusy(true); setMsg("");
    try { await stopCamera(selected); setMsg("Stopped"); }
    catch (e: any) { setMsg(`Error: ${e.message}`); }
    finally { setBusy(false); }
  }

  async function applyAll() {
    setBusy(true); setMsg("");
    try {
      const patch: Record<string, unknown> = {};
      (Object.keys(apply) as (keyof Settings)[]).forEach((k) => {
        if (apply[k]) {
          const backendKey = FIELD_TO_PATCH[k] ?? k;
          patch[backendKey as string] = settings[k];
        }
      });
      if (Object.keys(patch).length === 0) {
        setMsg("Nothing checked — no changes sent.");
      } else {
        await updateSettings(selected, patch);
        setMsg(`Saved ${Object.keys(patch).length} field(s).`);
        // After save, uncheck everything so future saves only apply new edits.
        setApply(noneApply());
      }
    } catch (e: any) { setMsg(`Error: ${e.message}`); }
    finally { setBusy(false); }
  }
  function logout() { clearAuth(); router.replace("/login"); }

  // -------- row helpers --------

  function row(name: keyof Settings, label: string, input: React.ReactNode,
               hint?: string) {
    const checked = apply[name];
    return (
      <>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => setApply({ ...apply, [name]: e.target.checked })}
            title="Tick to include this field in the next Save"
          />
          <label style={{ opacity: checked ? 1 : 0.7 }}>{label}</label>
        </div>
        <div>
          {input}
          {hint && <div style={{ fontSize: 11, opacity: 0.55, marginTop: 2 }}>{hint}</div>}
        </div>
      </>
    );
  }

  function numField(name: keyof Settings, step = 1, min?: number, max?: number) {
    const checked = apply[name];
    return (
      <input
        type="number" step={step} min={min} max={max}
        value={settings[name] as number}
        disabled={!checked}
        onChange={(e) => setSettings({ ...settings, [name]: Number(e.target.value) })}
      />
    );
  }
  function txtField(name: keyof Settings) {
    const checked = apply[name];
    return (
      <input
        value={settings[name] as string}
        disabled={!checked}
        onChange={(e) => setSettings({ ...settings, [name]: e.target.value })}
      />
    );
  }
  function boolField(name: keyof Settings) {
    const checked = apply[name];
    return (
      <input
        type="checkbox"
        checked={settings[name] as boolean}
        disabled={!checked}
        onChange={(e) => setSettings({ ...settings, [name]: e.target.checked })}
      />
    );
  }

  return (
    <>
      <div className="top-nav">
        <b>ZEEX CCTV — Admin</b>
        <span className="pill">{user?.role}</span>
        <div className="spacer" />
        <a href="/viewer" className="btn secondary">Viewer</a>
        <button className="btn secondary" onClick={logout}>Sign out</button>
      </div>
      <div className="container">

        {/* Camera selector + start/stop */}
        <div className="card row">
          <label>Camera</label>
          <select value={selected} onChange={(e) => setSelected(e.target.value)}>
            {cameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.camera_id} ({c.zone_id}){" "}
                {c.running
                  ? (c.receiving_data === false ? "⚠ NO DATA" : "● live")
                  : "○ off"}
              </option>
            ))}
          </select>
          <span className={`pill ${running ? "ok" : "bad"}`}>
            {running ? "running" : "stopped"}
          </span>
          {running
            ? <button className="btn danger" disabled={busy} onClick={doStop}>Stop</button>
            : <button className="btn" disabled={busy} onClick={doStart}>Start</button>}
          {msg && <span style={{ opacity: 0.8 }}>{msg}</span>}
        </div>

        <p style={{ opacity: 0.7, fontSize: 13, marginBottom: 8 }}>
          Tick a row's checkbox to override that setting. Untick to keep the
          current value. Only ticked rows are sent on <b>Save settings</b>.
        </p>

        <div className="row" style={{ alignItems: "flex-start" }}>

          {/* Per-camera: recognition */}
          <div className="card" style={{ flex: 1, minWidth: 380 }}>
            <h2>Per-camera — Recognition</h2>
            <div className="kv">
              {row("threshold", "Cosine threshold", numField("threshold", 0.01, 0, 1))}
              {row("detect_every", "Detect every N frames", numField("detect_every", 1, 1, 30))}
              {row("yolo_imgsz", "YOLO imgsz", numField("yolo_imgsz", 32, 320, 1920))}
              {row("yolo_conf", "YOLO face conf", numField("yolo_conf", 0.01, 0, 1))}
              {row("min_face", "Min face px (for embed)", numField("min_face", 1, 8, 200))}
              {row("empty_zone_frames", "Empty-zone frames", numField("empty_zone_frames", 1, 1, 200))}
            </div>
          </div>

          {/* Per-camera: person + alerts */}
          <div className="card" style={{ flex: 1, minWidth: 360 }}>
            <h2>Per-camera — Person + Alerts</h2>
            <div className="kv">
              {row("person_enabled", "Person detection", boolField("person_enabled"))}
              {row("person_conf", "Person conf", numField("person_conf", 0.01, 0, 1))}
              {row("default_people", "Default people (alert threshold)", numField("default_people", 1, 0, 50))}
              {row("low_people_frames", "Low-people frames", numField("low_people_frames", 1, 1, 200))}
            </div>
          </div>

          {/* Per-camera: schedule */}
          <div className="card" style={{ flex: 1, minWidth: 260 }}>
            <h2>Per-camera — Operating schedule</h2>
            <div className="kv">
              {row("schedule_start", "Start (HH:MM)", txtField("schedule_start"))}
              {row("schedule_end", "End (HH:MM)", txtField("schedule_end"))}
            </div>
            <p style={{ opacity: 0.6, fontSize: 12, marginTop: 10 }}>
              Timezone is from config.yaml (globals.schedule.timezone).
            </p>
          </div>
        </div>

        <div className="row" style={{ alignItems: "flex-start" }}>

          {/* Global: snapshot cadence */}
          <div className="card" style={{ flex: 1, minWidth: 380 }}>
            <h2>Global — Snapshot cadence (day vs night)</h2>
            <div className="kv">
              {row("day_start_hhmm", "Day window start (HH:MM)", txtField("day_start_hhmm"))}
              {row("day_end_hhmm",   "Day window end (HH:MM)",   txtField("day_end_hhmm"))}
              {row("snapshot_cadence_day_seconds",   "Day cadence (s)",
                   numField("snapshot_cadence_day_seconds", 5, 5, 3600))}
              {row("snapshot_cadence_night_seconds", "Night cadence (s)",
                   numField("snapshot_cadence_night_seconds", 30, 30, 86400))}
            </div>
            <p style={{ opacity: 0.6, fontSize: 12, marginTop: 10 }}>
              While the camera is in LOW_OCCUPANCY / EMPTY_ZONE: snapshots are
              saved at the day cadence inside the day window, night cadence outside.
              Applies to all cameras.
            </p>
          </div>

          {/* Global: intervals */}
          <div className="card" style={{ flex: 1, minWidth: 360 }}>
            <h2>Global — Logging + detection intervals</h2>
            <div className="kv">
              {row("log_write_seconds", "CSV row cadence (s)",
                   numField("log_write_seconds", 5, 5, 600),
                   "How often a row is appended to S3 CSV per camera.")}
              {row("no_data_threshold_seconds", "NO_DATA threshold (s)",
                   numField("no_data_threshold_seconds", 1, 2, 600),
                   "Mark camera as NO_DATA after this many seconds without a frame.")}
            </div>
          </div>
        </div>

        <div className="card row">
          <button className="btn" disabled={busy || !selected} onClick={applyAll}>
            Save settings
          </button>
          <span style={{ opacity: 0.7, fontSize: 13 }}>
            Only ticked rows are applied. Changes persist to config.yaml and
            take effect live on running workers.
          </span>
        </div>
      </div>
    </>
  );
}
