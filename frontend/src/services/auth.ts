// Supabase Auth over its REST API. Tokens live only in memory (see state/auth.tsx): no localStorage.
// Only the public anon key is used here.
import { ApiError } from "./api";

const URL_BASE = (import.meta.env.VITE_SUPABASE_URL ?? "").replace(/\/+$/, "");
const ANON_KEY = import.meta.env.VITE_SUPABASE_ANON_KEY ?? "";

export const accountsEnabled = Boolean(URL_BASE && ANON_KEY);

export interface Session {
  accessToken: string;
  refreshToken: string;
  expiresAt: number; // ms since epoch
}

interface AuthBody {
  access_token?: string;
  refresh_token?: string;
  expires_in?: number;
  error_code?: string;
  msg?: string;
}

const KNOWN = new Set(["invalid_credentials", "user_already_exists", "weak_password", "email_not_confirmed"]);

async function call(path: string, body: unknown, token?: string): Promise<AuthBody> {
  let res: Response;
  try {
    res = await fetch(`${URL_BASE}${path}`, {
      method: "POST",
      headers: { apikey: ANON_KEY, "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("network_error", "Could not reach the server.", 0);
  }
  const data = (res.status === 204 ? {} : await res.json().catch(() => ({}))) as AuthBody;
  if (!res.ok) {
    const code = data.error_code && KNOWN.has(data.error_code) ? data.error_code : "auth_failed";
    throw new ApiError(code, "", res.status);
  }
  return data;
}

function toSession(b: AuthBody): Session | null {
  if (!b.access_token || !b.refresh_token) return null;
  return { accessToken: b.access_token, refreshToken: b.refresh_token, expiresAt: Date.now() + (b.expires_in ?? 3600) * 1000 };
}

/** Returns null when the project requires the email address to be confirmed before the first log-in. */
export async function signUp(email: string, password: string, data: Record<string, string>): Promise<Session | null> {
  return toSession(await call("/auth/v1/signup", { email, password, data }));
}

export async function signIn(email: string, password: string): Promise<Session> {
  const s = toSession(await call("/auth/v1/token?grant_type=password", { email, password }));
  if (!s) throw new ApiError("auth_failed", "", 400);
  return s;
}

export async function refresh(session: Session): Promise<Session> {
  const s = toSession(await call("/auth/v1/token?grant_type=refresh_token", { refresh_token: session.refreshToken }));
  if (!s) throw new ApiError("login_required", "", 401);
  return s;
}

export async function signOut(session: Session): Promise<void> {
  await call("/auth/v1/logout", {}, session.accessToken).catch(() => undefined);
}
