"use client";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { login } from "@/lib/api";

export default function LoginPage() {
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setErr(null);
    try {
      const user = await login(username.trim(), password);
      router.replace(user.role === "admin" ? "/admin" : "/viewer");
    } catch (ex) {
      setErr("Login failed. Check username/password.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="container" style={{ maxWidth: 420, marginTop: 80 }}>
      <h1>ZEEX CCTV — Login</h1>
      <div className="card">
        <form onSubmit={submit} className="col">
          <label>Username</label>
          <input value={username} onChange={(e) => setUsername(e.target.value)}
                 autoFocus required />
          <label>Password</label>
          <input type="password" value={password}
                 onChange={(e) => setPassword(e.target.value)} required />
          {err && <div className="err">{err}</div>}
          <button className="btn" disabled={busy} type="submit">
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
      </div>
    </div>
  );
}
