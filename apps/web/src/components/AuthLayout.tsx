"use client";

import "@/app/login/login.css";

import { DM_Sans } from "next/font/google";
import { useState } from "react";

const dmSans = DM_Sans({ subsets: ["latin"], weight: ["300", "400", "500", "600"], display: "swap" });

/** Optional looping artwork for the left panel. Until the file exists, a CSS rendition of
 *  the same orange light bars is shown instead (the video simply never appears). */
const HERO_VIDEO = "/login/hero.mp4";

/**
 * Shared frame for /login and /signup, in the auth pages' own orange theme (the app itself
 * keeps its neutral theme): a white card on a dark-brown page, the artwork panel on the left
 * and the form on the right.
 */
export function AuthLayout({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}) {
  const [videoReady, setVideoReady] = useState(false);
  return (
    <main className={`dm ${dmSans.className}`}>
      <div className="dm-frame">
        <aside className="dm-art" aria-hidden="true">
          <div className="dm-art-bars">
            <span />
            <span />
            <span />
            <span />
            <span />
          </div>
          <video
            className={`dm-art-video${videoReady ? " ready" : ""}`}
            src={HERO_VIDEO}
            autoPlay
            muted
            loop
            playsInline
            preload="auto"
            onCanPlay={() => setVideoReady(true)}
          />
          <div className="dm-art-grain" />
          <h2 className="dm-art-headline">
            Turn your documents into answers you can trust.
          </h2>
        </aside>

        <section className="dm-form">
          <div className="dm-form-wrap">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img className="dm-logo" src="/login/logo.png" alt="DocMind" width={619} height={144} />
            <h1>{title}</h1>
            {subtitle && <p className="dm-sub">{subtitle}</p>}
            <hr className="dm-rule" />
            {children}
          </div>
        </section>
      </div>
    </main>
  );
}
