import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "ZEEX CCTV",
  description: "Multi-camera face recognition viewer",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
