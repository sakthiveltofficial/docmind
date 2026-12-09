/**
 * Server-side half of sign-in (Next.js route handlers only, never bundled for the browser).
 *
 * The browser posts email + password to /api/auth/login. This module exchanges them with
 * Keycloak's token endpoint using a confidential client, then:
 *   - returns the short-lived ACCESS token to the page (kept in memory, never in storage);
 *   - keeps the REFRESH token in an httpOnly, SameSite=Strict cookie scoped to /api/auth,
 *     so page scripts (and any XSS) can never read it and other sites can't send it.
 */
import { type NextRequest, NextResponse } from "next/server";

const ISSUER = process.env.KEYCLOAK_URL ?? "http://127.0.0.1:8080/realms/chatdocs";
const CLIENT_ID = process.env.KEYCLOAK_CLIENT_ID ?? "docmind-web";
const CLIENT_SECRET = process.env.KEYCLOAK_CLIENT_SECRET ?? "";

export const REFRESH_COOKIE = "dm_rt";
const REMEMBER_COOKIE = "dm_rm";
const COOKIE_PATH = "/api/auth";

export interface TokenSet {
  access_token: string;
  expires_in: number;
  refresh_token: string;
  refresh_expires_in: number;
}

export async function keycloak(
  path: "token" | "logout",
  params: Record<string, string>,
): Promise<{ ok: boolean; status: number; data: Record<string, unknown> }> {
  let res: Response;
  try {
    res = await fetch(`${ISSUER}/protocol/openid-connect/${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ client_id: CLIENT_ID, client_secret: CLIENT_SECRET, ...params }),
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });
  } catch {
    return { ok: false, status: 503, data: { error: "unavailable" } };
  }
  const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  return { ok: res.ok, status: res.status, data };
}

/**
 * Cross-site request guard. A form on another site cannot send application/json without a
 * CORS preflight we never allow, and the Origin header must match the host the browser used.
 */
export function isSameOrigin(req: NextRequest): boolean {
  if (!req.headers.get("content-type")?.includes("application/json")) return false;
  const origin = req.headers.get("origin");
  if (!origin) return false;
  const host = req.headers.get("x-forwarded-host") ?? req.headers.get("host");
  try {
    return new URL(origin).host === host;
  } catch {
    return false;
  }
}

function isHttps(req: NextRequest): boolean {
  return (req.headers.get("x-forwarded-proto") ?? req.nextUrl.protocol.replace(":", "")) === "https";
}

/** Body the page gets: the access token only. The refresh token goes into the cookie. */
export function sessionResponse(req: NextRequest, tokens: TokenSet, remember: boolean): NextResponse {
  const res = NextResponse.json(
    { access_token: tokens.access_token, expires_in: tokens.expires_in },
    { headers: { "Cache-Control": "no-store" } },
  );
  const base = { httpOnly: true, sameSite: "strict" as const, secure: isHttps(req), path: COOKIE_PATH };
  // "Remember me": cookie survives a browser restart (until the IdP session ends).
  // Otherwise it is a session cookie, gone when the browser closes.
  const maxAge = remember ? tokens.refresh_expires_in || undefined : undefined;
  res.cookies.set(REFRESH_COOKIE, tokens.refresh_token, { ...base, maxAge });
  res.cookies.set(REMEMBER_COOKIE, remember ? "1" : "0", { ...base, maxAge });
  return res;
}

export function remembered(req: NextRequest): boolean {
  return req.cookies.get(REMEMBER_COOKIE)?.value === "1";
}

export function clearSession(req: NextRequest, res: NextResponse): NextResponse {
  const base = { httpOnly: true, sameSite: "strict" as const, secure: isHttps(req), path: COOKIE_PATH, maxAge: 0 };
  res.cookies.set(REFRESH_COOKIE, "", base);
  res.cookies.set(REMEMBER_COOKIE, "", base);
  return res;
}

export function jsonError(status: number, error: string): NextResponse {
  return NextResponse.json({ error }, { status, headers: { "Cache-Control": "no-store" } });
}
