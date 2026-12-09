/**
 * Self-service sign-up, server side only.
 *
 * Every new account gets its OWN workspace: a new top-level Keycloak group (which becomes the
 * tenant_id in tokens) with the user as its owner. Self-sign-up can therefore never join an
 * existing company's workspace and read its documents; joining a team is by invitation.
 *
 * Uses a separate confidential client ("docmind-provisioner") whose service account may manage
 * users and groups only. Its secret never leaves this server.
 */
import { randomBytes } from "node:crypto";

const ISSUER = process.env.KEYCLOAK_URL ?? "http://127.0.0.1:8080/realms/chatdocs";
const ADMIN = ISSUER.replace("/realms/", "/admin/realms/");
const CLIENT_ID = process.env.KEYCLOAK_PROVISIONER_ID ?? "docmind-provisioner";
const CLIENT_SECRET = process.env.KEYCLOAK_PROVISIONER_SECRET ?? "";
const OWNER_ROLE = "owner";

let cached: { token: string; until: number } | null = null;

async function adminToken(): Promise<string> {
  if (cached && Date.now() < cached.until) return cached.token;
  const res = await fetch(`${ISSUER}/protocol/openid-connect/token`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "client_credentials", client_id: CLIENT_ID, client_secret: CLIENT_SECRET }),
    cache: "no-store",
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) throw new ProvisionError(503, "provisioner token rejected");
  const data = (await res.json()) as { access_token: string; expires_in: number };
  cached = { token: data.access_token, until: Date.now() + (data.expires_in - 30) * 1000 };
  return data.access_token;
}

async function admin(method: string, path: string, body?: unknown): Promise<Response> {
  return fetch(`${ADMIN}${path}`, {
    method,
    headers: { Authorization: `Bearer ${await adminToken()}`, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
    signal: AbortSignal.timeout(10_000),
  });
}

export class ProvisionError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const idFromLocation = (res: Response) => res.headers.get("location")?.split("/").pop() ?? "";

/** Creates the workspace + owner account. Rolls back whatever it created if a later step fails. */
export async function createAccount(input: { name: string; email: string; password: string }): Promise<void> {
  const [firstName, ...rest] = input.name.split(/\s+/);
  const workspace = `ws-${randomBytes(5).toString("hex")}`; // tenant id: unguessable, never reused
  let groupId = "";
  let userId = "";
  try {
    const g = await admin("POST", "/groups", {
      name: workspace,
      attributes: { displayName: [`${firstName}'s workspace`] },
    });
    if (!g.ok) throw new ProvisionError(502, `create group: ${g.status}`);
    groupId = idFromLocation(g);

    const u = await admin("POST", "/users", {
      username: input.email,
      email: input.email,
      firstName,
      lastName: rest.join(" "),
      enabled: true,
      emailVerified: false,
      groups: [`/${workspace}`],
      credentials: [{ type: "password", value: input.password, temporary: false }],
    });
    if (u.status === 409) throw new ProvisionError(409, "An account with this email already exists. Sign in instead.");
    if (u.status === 400) {
      const err = (await u.json().catch(() => ({}))) as { errorMessage?: string; error_description?: string };
      throw new ProvisionError(400, passwordMessage(err.errorMessage ?? err.error_description ?? ""));
    }
    if (!u.ok) throw new ProvisionError(502, `create user: ${u.status}`);
    userId = idFromLocation(u);

    const role = await admin("GET", `/roles/${OWNER_ROLE}`);
    if (!role.ok) throw new ProvisionError(502, `read role: ${role.status}`);
    const m = await admin("POST", `/users/${userId}/role-mappings/realm`, [await role.json()]);
    if (!m.ok) throw new ProvisionError(502, `map role: ${m.status}`);
  } catch (e) {
    if (userId) await admin("DELETE", `/users/${userId}`).catch(() => undefined);
    if (groupId) await admin("DELETE", `/groups/${groupId}`).catch(() => undefined);
    throw e;
  }
}

function passwordMessage(raw: string): string {
  if (/length|minimum/i.test(raw)) return "Use at least 8 characters for your password.";
  if (/username|email/i.test(raw)) return "Your password can't be your email address.";
  if (/maxLength|maximum/i.test(raw)) return "That password is too long.";
  return "That password isn't allowed. Try a different one.";
}

// ----------------------------------------------------------------- simple per-IP limiter
// Defence in depth for local runs; nginx limits /api/auth/* per IP in Docker, and a real
// deployment would add a CAPTCHA or WAF rule here.
const hits = new Map<string, number[]>();

export function allow(key: string, limit: number, windowMs: number): boolean {
  const now = Date.now();
  const recent = (hits.get(key) ?? []).filter((t) => now - t < windowMs);
  if (recent.length >= limit) {
    hits.set(key, recent);
    return false;
  }
  recent.push(now);
  hits.set(key, recent);
  if (hits.size > 10_000) hits.clear(); // bounded memory
  return true;
}
