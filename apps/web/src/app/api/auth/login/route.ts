import type { NextRequest } from "next/server";

import { isSameOrigin, jsonError, keycloak, sessionResponse, type TokenSet } from "@/lib/server/session";

export const dynamic = "force-dynamic";

/** Email/username + password -> session. Keycloak enforces lockout after repeated failures. */
export async function POST(req: NextRequest) {
  if (!isSameOrigin(req)) return jsonError(403, "Request blocked.");

  const body = (await req.json().catch(() => null)) as { username?: unknown; password?: unknown; remember?: unknown } | null;
  const username = typeof body?.username === "string" ? body.username.trim() : "";
  const password = typeof body?.password === "string" ? body.password : "";
  if (!username || !password || username.length > 254 || password.length > 1024) {
    return jsonError(400, "Enter your email address and password.");
  }

  const r = await keycloak("token", { grant_type: "password", username, password, scope: "openid" });
  if (r.ok) return sessionResponse(req, r.data as unknown as TokenSet, body?.remember === true);

  const desc = String(r.data.error_description ?? "");
  if (r.data.error === "invalid_grant") {
    // Same message for unknown user, wrong password and a locked account: no account probing.
    if (/disabled/i.test(desc)) return jsonError(403, "This account is disabled. Contact your administrator.");
    if (/not fully set up/i.test(desc)) return jsonError(403, "This account isn't fully set up yet. Contact your administrator.");
    return jsonError(401, "Invalid email or password.");
  }
  if (r.status === 503) return jsonError(503, "Sign-in is unavailable right now. Try again in a moment.");
  console.error("login failed", r.status, r.data.error); // never log credentials or tokens
  return jsonError(502, "Sign-in is unavailable right now. Try again in a moment.");
}
