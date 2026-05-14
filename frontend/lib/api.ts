"use client";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";

export type Role = "admin" | "viewer";
export type User = { username: string; role: Role };

export type CameraInfo = {
  camera_id: string;
  zone_id: string;
  rtsp_url: string;
  default_people: number;
  enabled: boolean;
  schedule: { start: string; end: string };
  running: boolean;
  status: string;
  receiving_data?: boolean;
};

export type CameraStats = {
  camera_id?: string;
  zone_id?: string;
  fps?: number;
  total_people_count?: number;
  known_count?: number;
  unknown_count?: number;
  far_face_count?: number;
  person_no_face_count?: number;
  empty_zone?: boolean;
  zone_status?: string;
  default_people?: number;
  alert_now?: boolean;
  alert_type?: string;
  alert_message?: string;
  known_worker_ids?: string[];
  no_data?: boolean;
  is_day?: boolean;
};

function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("zeex_token");
}

export function getUser(): User | null {
  if (typeof window === "undefined") return null;
  const raw = localStorage.getItem("zeex_user");
  return raw ? (JSON.parse(raw) as User) : null;
}

export function clearAuth() {
  if (typeof window === "undefined") return;
  localStorage.removeItem("zeex_token");
  localStorage.removeItem("zeex_user");
}

async function http<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...((init?.headers as Record<string, string>) ?? {}),
  };
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (res.status === 401) {
    clearAuth();
    if (typeof window !== "undefined") window.location.href = "/login";
  }
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status} ${txt}`);
  }
  return res.json();
}

export async function login(username: string, password: string) {
  const data = await http<{ token: string; user: User }>("/api/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
  if (typeof window !== "undefined") {
    localStorage.setItem("zeex_token", data.token);
    localStorage.setItem("zeex_user", JSON.stringify(data.user));
  }
  return data.user;
}

export const listCameras = () =>
  http<{ cameras: CameraInfo[] }>("/api/cameras").then((r) => r.cameras);

export const startCamera = (id: string) =>
  http(`/api/cameras/${id}/start`, { method: "POST" });
export const stopCamera = (id: string) =>
  http(`/api/cameras/${id}/stop`, { method: "POST" });

export const cameraStatus = (id: string) =>
  http<{ running: boolean; message: string; stats: CameraStats }>(
    `/api/cameras/${id}/status`,
  );

export const updateSettings = (id: string, patch: Record<string, unknown>) =>
  http(`/api/cameras/${id}/settings`, { method: "POST", body: JSON.stringify(patch) });

export function frameUrl(cameraId: string): string {
  const token = getToken();
  const q = token ? `?t=${encodeURIComponent(token)}` : "";
  return `${API_BASE}/api/cameras/${cameraId}/frame${q}&_=${Date.now()}`;
}

// Auth-bearing frame fetch via blob (avoids exposing token in URL).
export async function fetchFrameBlob(cameraId: string): Promise<string | null> {
  const token = getToken();
  const res = await fetch(`${API_BASE}/api/cameras/${cameraId}/frame`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    cache: "no-store",
  });
  if (res.status === 204) return null;
  if (!res.ok) return null;
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}
