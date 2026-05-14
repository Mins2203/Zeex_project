"use client";
import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  cameraStatus, clearAuth, CameraInfo, CameraStats,
  fetchFrameBlob, getUser, listCameras,
} from "@/lib/api";

export default function ViewerPage() {
  const router = useRouter();
  const [user, setUser] = useState(() => getUser());
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [stats, setStats] = useState<CameraStats>({});
  const [running, setRunning] = useState(false);
  const [imgUrl, setImgUrl] = useState<string | null>(null);
  const lastUrl = useRef<string | null>(null);

  useEffect(() => {
    if (!user) router.replace("/login");
  }, [user, router]);

  // Initial load + periodic refresh so dropdown reflects admin start/stop live.
  useEffect(() => {
    let cancel = false;
    async function refresh() {
      try {
        const cs = await listCameras();
        if (cancel) return;
        setCameras(cs);
        // Pick a default camera once
        setSelected((cur) => {
          if (cur) return cur;
          const firstRunning = cs.find((c) => c.running);
          return (firstRunning ?? cs[0])?.camera_id ?? "";
        });
      } catch {}
    }
    refresh();
    const id = setInterval(refresh, 3000);
    return () => { cancel = true; clearInterval(id); };
  }, []);

  // Poll status + frame
  useEffect(() => {
    if (!selected) return;
    let cancel = false;

    async function tick() {
      try {
        const s = await cameraStatus(selected);
        if (cancel) return;
        setRunning(s.running);
        setStats(s.stats);
      } catch {}
      try {
        const url = await fetchFrameBlob(selected);
        if (cancel) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        if (lastUrl.current) URL.revokeObjectURL(lastUrl.current);
        lastUrl.current = url;
        setImgUrl(url);
      } catch {}
    }
    tick();
    const id = setInterval(tick, 250);
    return () => { cancel = true; clearInterval(id); };
  }, [selected]);

  function logout() {
    clearAuth();
    router.replace("/login");
  }

  return (
    <>
      <div className="top-nav">
        <b>ZEEX CCTV</b>
        <span className="pill">{user?.role}</span>
        <div className="spacer" />
        {user?.role === "admin" && (
          <a href="/admin" className="btn secondary">Admin</a>
        )}
        <button className="btn secondary" onClick={logout}>Sign out</button>
      </div>
      <div className="container">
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
          <span className={`pill ${
            !running ? "bad" : stats.no_data ? "warn" : "ok"
          }`}>
            {!running ? "not streaming" : stats.no_data ? "NO DATA" : "running"}
          </span>
        </div>

        <div className="row" style={{ alignItems: "flex-start" }}>
          <div className="card" style={{ flex: 2, minWidth: 480 }}>
            <h2>Live</h2>
            {stats.no_data && (
              <div style={{
                padding: "10px 14px", marginBottom: 10, borderRadius: 6,
                background: "#4c0e0e", color: "#fca5a5", fontWeight: 600,
                border: "1px solid #b91c1c",
              }}>
                ⚠ No data received from RTSP stream
                {stats.alert_message ? ` — ${stats.alert_message}` : ""}
              </div>
            )}
            {imgUrl ? (
              <img src={imgUrl} alt="stream" className="stream"
                   style={{ opacity: stats.no_data ? 0.4 : 1 }} />
            ) : (
              <div style={{ padding: 60, textAlign: "center", opacity: 0.6 }}>
                {running
                  ? (stats.no_data
                      ? "Camera connected but receiving no frames."
                      : "Waiting for first frame…")
                  : "Camera is not streaming."}
              </div>
            )}
          </div>
          <div className="card" style={{ flex: 1, minWidth: 280 }}>
            <h2>Stats</h2>
            <div className="kv">
              <span>Zone</span><b>{stats.zone_id ?? "—"}</b>
              <span>FPS</span><b>{stats.fps?.toFixed(1) ?? "—"}</b>
              <span>People</span><b>{stats.total_people_count ?? 0}</b>
              <span>Known</span><b>{stats.known_count ?? 0}</b>
              <span>Unknown</span><b>{stats.unknown_count ?? 0}</b>
              <span>Far / no-face</span>
              <b>{(stats.far_face_count ?? 0)} / {(stats.person_no_face_count ?? 0)}</b>
              <span>Required</span><b>{stats.default_people ?? 0}</b>
              <span>Status</span>
              <b>
                <span className={`pill ${
                  stats.alert_now ? "bad" : stats.zone_status === "OCCUPIED_ZONE" ? "ok" : "warn"
                }`}>
                  {stats.alert_type && stats.alert_type !== "OK"
                    ? stats.alert_type
                    : (stats.zone_status ?? "—")}
                </span>
              </b>
              <span>Workers seen</span>
              <b>{(stats.known_worker_ids ?? []).join(", ") || "—"}</b>
            </div>
            {stats.alert_message && (
              <p className="err" style={{ marginTop: 12 }}>{stats.alert_message}</p>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
