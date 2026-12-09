import type { NextRequest } from "next/server";

import { allow, createAccount, ProvisionError } from "@/lib/server/provision";
import { isSameOrigin, jsonError, keycloak, sessionResponse, type TokenSet } from "@/lib/server/session";

export const dynamic = "force-dynamic";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

/** Name + email + password -> new workspace and owner account, then signed in. */
export async function POST(req: NextRequest) {
  if (!isSameOrigin(req)) return jsonError(403, "Request blocked.");

  // Last hop added by our own proxy; a client can prepend values but not change this one.
  const ip = (req.headers.get("x-forwarded-for") ?? "local").split(",").pop()!.trim();
  if (!allow(`register:${ip}`, 5, 60 * 60 * 1000)) {
    return jsonError(429, "Too many sign-ups from this network. Try again later.");
  }

  const body = (await req.json().catch(() => null)) as Record<string, unknown> | null;
  const name = typeof body?.name === "string" ? body.name.trim().replace(/\s+/g, " ") : "";
  const email = typeof body?.email === "string" ? body.email.trim().toLowerCase() : "";
  const password = typeof body?.password === "string" ? body.password : "";

  if (!name || name.length > 100) return jsonError(400, "Enter your full name.");
  if (!EMAIL.test(email) || email.length > 254) return jsonError(400, "Enter a valid email address.");
  if (password.length < 8) return jsonError(400, "Use at least 8 characters for your password.");
  if (password.length > 128) return jsonError(400, "That password is too long.");

  try {
    await createAccount({ name, email, password });
  } catch (e) {
    if (e instanceof ProvisionError && (e.status === 409 || e.status === 400)) return jsonError(e.status, e.message);
    console.error("sign-up failed", e instanceof Error ? e.message : e); // never log the password
    return jsonError(502, "We couldn't create your account right now. Try again in a moment.");
  }

  // Sign the new user straight in.
  const r = await keycloak("token", { grant_type: "password", username: email, password, scope: "openid" });
  // Created, but the automatic sign-in failed: not an error, the user just signs in.
  if (!r.ok) return Response.json({ created: true, signed_in: false }, { status: 201 });
  return sessionResponse(req, r.data as unknown as TokenSet, false);
}
