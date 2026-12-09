import type { NextRequest } from "next/server";

import {
  clearSession,
  isSameOrigin,
  jsonError,
  keycloak,
  REFRESH_COOKIE,
  remembered,
  sessionResponse,
  type TokenSet,
} from "@/lib/server/session";

export const dynamic = "force-dynamic";

/** Cookie -> fresh access token (and a rotated refresh token). Called on page load and before expiry. */
export async function POST(req: NextRequest) {
  if (!isSameOrigin(req)) return jsonError(403, "Request blocked.");
  const refreshToken = req.cookies.get(REFRESH_COOKIE)?.value;
  if (!refreshToken) return jsonError(401, "Not signed in.");

  const r = await keycloak("token", { grant_type: "refresh_token", refresh_token: refreshToken });
  if (r.ok) return sessionResponse(req, r.data as unknown as TokenSet, remembered(req));
  if (r.status === 503) return jsonError(503, "Sign-in is unavailable right now.");
  // Session expired, revoked or the user was disabled: drop the cookie.
  return clearSession(req, jsonError(401, "Your session has ended. Sign in again."));
}
