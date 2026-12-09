import { type NextRequest, NextResponse } from "next/server";

import { clearSession, isSameOrigin, jsonError, keycloak, REFRESH_COOKIE } from "@/lib/server/session";

export const dynamic = "force-dynamic";

/** Ends the Keycloak session (revoking its tokens) and clears the cookie. */
export async function POST(req: NextRequest) {
  if (!isSameOrigin(req)) return jsonError(403, "Request blocked.");
  const refreshToken = req.cookies.get(REFRESH_COOKIE)?.value;
  if (refreshToken) await keycloak("logout", { refresh_token: refreshToken });
  return clearSession(req, new NextResponse(null, { status: 204 }));
}
