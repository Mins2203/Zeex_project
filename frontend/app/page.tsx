"use client";
import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { getUser } from "@/lib/api";

export default function Home() {
  const router = useRouter();
  useEffect(() => {
    const u = getUser();
    if (!u) router.replace("/login");
    else router.replace(u.role === "admin" ? "/admin" : "/viewer");
  }, [router]);
  return <div className="container">Redirecting…</div>;
}
