"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { type FormEvent, Suspense, useEffect, useState } from "react";

import { AuthLayout } from "@/components/AuthLayout";
import { safeNext, signUp, useAuth } from "@/lib/auth";

export default function SignupPage() {
  return (
    <Suspense>
      <Signup />
    </Suspense>
  );
}

type Field = "name" | "email" | "password";

function Signup() {
  const router = useRouter();
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const { user, loading } = useAuth();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<{ field?: Field; message: string } | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!loading && user) router.replace(next);
  }, [loading, user, next, router]);

  function validate(): { field: Field; message: string } | null {
    if (!name.trim()) return { field: "name", message: "Enter your full name." };
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email.trim())) return { field: "email", message: "Enter a valid email address." };
    if (password.length < 8) return { field: "password", message: "Use at least 8 characters for your password." };
    if (password.trim().toLowerCase() === email.trim().toLowerCase()) {
      return { field: "password", message: "Your password can't be your email address." };
    }
    return null;
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    const v = validate();
    if (v) {
      setError(v);
      return;
    }
    setBusy(true);
    setError(null);
    const r = await signUp(name.trim(), email.trim(), password);
    if (r.ok) {
      // No email in the URL: the sign-in page only learns that an account was just created.
      router.replace(r.signedIn ? next : `/login?created=1${next === "/chat" ? "" : `&next=${encodeURIComponent(next)}`}`);
      return;
    }
    const field: Field | undefined = /password/i.test(r.error) ? "password" : /email|account/i.test(r.error) ? "email" : undefined;
    setError({ field, message: r.error });
    setBusy(false);
  }

  const bad = (f: Field) => (error?.field === f ? " invalid" : "");
  const loginHref = next === "/chat" ? "/login" : `/login?next=${encodeURIComponent(next)}`;

  return (
    <AuthLayout title="Get Started" subtitle="Welcome to DocMind — let&apos;s get started">
      {error && (
        <div className="dm-alert dm-alert-error" role="alert">
          {error.message}
        </div>
      )}

      <form onSubmit={onSubmit} noValidate>
        <label htmlFor="name">Your name</label>
        <div className={`dm-input${bad("name")}`}>
          <input
            id="name"
            name="name"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Jane Doe"
            autoComplete="name"
            autoFocus
            aria-invalid={error?.field === "name"}
            maxLength={100}
          />
        </div>

        <label htmlFor="email">Your email</label>
        <div className={`dm-input${bad("email")}`}>
          <input
            id="email"
            name="email"
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@company.com"
            autoComplete="email"
            aria-invalid={error?.field === "email"}
            maxLength={254}
          />
        </div>

        <label htmlFor="password">Create new password</label>
        <div className={`dm-input${bad("password")}`}>
          <input
            id="password"
            name="password"
            type={showPassword ? "text" : "password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="At least 8 characters"
            autoComplete="new-password"
            aria-invalid={error?.field === "password"}
            maxLength={128}
          />
          <button
            type="button"
            className="dm-reveal"
            onClick={() => setShowPassword((v) => !v)}
            aria-label={showPassword ? "Hide password" : "Show password"}
          >
            {showPassword ? "Hide" : "Show"}
          </button>
        </div>

        <p className="dm-hint">Your files and chats are private to your account.</p>

        <button className="dm-btn" type="submit" disabled={busy}>
          {busy ? "Creating your account…" : "Create new account"}
        </button>
      </form>

      <div className="dm-links">
        <p>
          <span className="muted">Already have an account?</span> <Link href={loginHref}>Login</Link>
        </p>
      </div>
    </AuthLayout>
  );
}
