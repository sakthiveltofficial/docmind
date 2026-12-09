"use client";

/**
 * Browser half of sign-in. Talks only to our own /api/auth/* routes (see lib/server/session.ts).
 * The access token lives in memory only: a reload gets a fresh one from the httpOnly refresh
 * cookie, so nothing token-shaped is ever written to localStorage/sessionStorage.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export interface SessionUser {
  sub: string;
  username: string;
  name: string;
  email: string;
}

let accessToken: string | null = null;
let expiresAt = 0;
let inflight: Promise<boolean> | null = null;
const listeners = new Set<(u: SessionUser | null) => void>();

function decodeClaims(token: string): SessionUser | null {
  try {
    const b64 = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    const c = JSON.parse(decodeURIComponent(escape(atob(b64))));
    return { sub: c.sub, username: c.preferred_username ?? "", name: c.name ?? c.preferred_username ?? "", email: c.email ?? "" };
  } catch {
    return null;
  }
}

function setSession(token: string | null, expiresIn = 0) {
  accessToken = token;
  expiresAt = token ? Date.now() + expiresIn * 1000 : 0;
  const user = token ? decodeClaims(token) : null;
  listeners.forEach((l) => l(user));
}

async function post(path: string, body?: unknown): Promise<Response> {
  return fetch(path, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
    cache: "no-store",
  });
}

/** One refresh at a time: refresh tokens rotate, so parallel refreshes would invalidate each other. */
function refresh(): Promise<boolean> {
  inflight ??= (async () => {
    try {
      const res = await post("/api/auth/refresh");
      if (!res.ok) {
        setSession(null);
        return false;
      }
      const data = (await res.json()) as { access_token: string; expires_in: number };
      setSession(data.access_token, data.expires_in);
      return true;
    } catch {
      return false; // network blip: keep the current state, the next call retries
    } finally {
      inflight = null;
    }
  })();
  return inflight;
}

/** A valid access token, refreshed when it is within 30s of expiring; null when signed out. */
export async function getAccessToken(): Promise<string | null> {
  if (accessToken && Date.now() < expiresAt - 30_000) return accessToken;
  return (await refresh()) ? accessToken : null;
}

export async function signIn(
  username: string,
  password: string,
  remember: boolean,
): Promise<{ ok: true } | { ok: false; error: string }> {
  try {
    const res = await post("/api/auth/login", { username, password, remember });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) return { ok: false, error: data.error ?? "Sign-in failed. Try again." };
    setSession(data.access_token, data.expires_in);
    return { ok: true };
  } catch {
    return { ok: false, error: "Can't reach DocMind. Check your connection." };
  }
}

/** Creates a new account (with its own workspace) and signs it in. */
export async function signUp(
  name: string,
  email: string,
  password: string,
): Promise<{ ok: true; signedIn: boolean } | { ok: false; error: string }> {
  try {
    const res = await post("/api/auth/register", { name, email, password });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) return { ok: false, error: data.error ?? "Couldn't create your account. Try again." };
    if (!data.access_token) return { ok: true, signedIn: false }; // created; sign in next
    setSession(data.access_token, data.expires_in);
    return { ok: true, signedIn: true };
  } catch {
    return { ok: false, error: "Can't reach DocMind. Check your connection." };
  }
}

/** Sends the browser to the sign-in page, coming back to `returnTo` afterwards. */
export function goToLogin(returnTo = window.location.pathname + window.location.search) {
  const next = returnTo.startsWith("/login") ? "/chat" : returnTo;
  window.location.replace(`/login?next=${encodeURIComponent(next)}`);
}

/** Only same-site paths: never an absolute or protocol-relative URL (open redirect). */
export function safeNext(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//") || raw.startsWith("/\\") || raw.startsWith("/login") || raw.startsWith("/signup")) return "/chat";
  return raw;
}

interface AuthState {
  user: SessionUser | null;
  loading: boolean;
  login: () => void;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<SessionUser | null>(accessToken ? decodeClaims(accessToken) : null);
  const [loading, setLoading] = useState(!accessToken);

  useEffect(() => {
    // Leftovers of the previous redirect-based sign-in (tokens in web storage): remove them.
    for (const store of [window.localStorage, window.sessionStorage]) {
      Object.keys(store)
        .filter((k) => k.startsWith("oidc."))
        .forEach((k) => store.removeItem(k));
    }
    listeners.add(setUser);
    if (!accessToken) refresh().finally(() => setLoading(false));
    return () => {
      listeners.delete(setUser);
    };
  }, []);

  // Keep the session warm while the tab is open (also refreshes the rotating cookie).
  useEffect(() => {
    if (!user) return;
    const ms = Math.max(10_000, expiresAt - Date.now() - 60_000);
    const t = window.setTimeout(() => void refresh(), ms);
    return () => window.clearTimeout(t);
  }, [user]);

  const login = useCallback(() => goToLogin(), []);

  const logout = useCallback(async () => {
    await post("/api/auth/logout").catch(() => undefined);
    setSession(null);
    window.location.replace("/login");
  }, []);

  const value = useMemo(() => ({ user, loading, login, logout }), [user, loading, login, logout]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
