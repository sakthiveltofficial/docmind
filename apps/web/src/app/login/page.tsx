"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { type FormEvent, Suspense, useEffect, useState } from "react";

import { AuthLayout } from "@/components/AuthLayout";
import { safeNext, signIn, useAuth } from "@/lib/auth";

export default function LoginPage() {
  return (
    <Suspense>
      <Login />
    </Suspense>
  );
}

function Login() {
  const router = useRouter();
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const { user, loading } = useAuth();

  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [remember, setRemember] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const created = params.get("created") === "1";
  const [busy, setBusy] = useState(false);

  // Already signed in (valid refresh cookie): skip the form.
  useEffect(() => {
    if (!loading && user) router.replace(next);
  }, [loading, user, next, router]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    if (!username.trim() || !password) {
      setError("Enter your email address and password.");
      return;
    }
    setBusy(true);
    setError(null);
    const r = await signIn(username.trim(), password, remember);
    if (r.ok) {
      router.replace(next);
      return;
    }
    setError(r.error);
    setPassword("");
    setBusy(false);
  }

  const invalid = Boolean(error);
  const signupHref = next === "/chat" ? "/signup" : `/signup?next=${encodeURIComponent(next)}`;

  return (
    <AuthLayout title="Welcome back" subtitle="Sign in to DocMind to chat with your documents.">
      {error ? (
        <div className="dm-alert dm-alert-error" role="alert">
          {error}
        </div>
      ) : (
        created && (
          <div className="dm-alert dm-alert-success" role="status">
            Your account is ready. Sign in to start.
          </div>
        )
      )}

      <form onSubmit={onSubmit} noValidate>
        <label htmlFor="username">Your email</label>
        <div className={`dm-input${invalid ? " invalid" : ""}`}>
          <input
            id="username"
            name="username"
            type="text"
            inputMode="email"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="you@company.com"
            autoComplete="username"
            autoFocus
            aria-invalid={invalid}
            maxLength={254}
          />
        </div>

        <label htmlFor="password">Password</label>
        <div className={`dm-input${invalid ? " invalid" : ""}`}>
          <input
            id="password"
            name="password"
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Your password"
            autoComplete="current-password"
            aria-invalid={invalid}
            maxLength={1024}
          />
        </div>

        <label className="dm-check">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          <span>Remember me</span>
        </label>

        <button className="dm-btn" type="submit" disabled={busy}>
          {busy ? "Signing in…" : "Login"}
        </button>
      </form>

      <div className="dm-links">
        <p>
          <span className="muted">New to DocMind?</span> <Link href={signupHref}>Create an account</Link>
        </p>
      </div>
    </AuthLayout>
  );
}
