// Signed-in state, held in React memory only: reloading the page or closing the tab logs out.
import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError, request } from "../services/api";
import * as auth from "../services/auth";
import type { Me } from "../types/api";

interface AuthValue {
  enabled: boolean;
  me: Me | null;
  logIn: (email: string, password: string) => Promise<void>;
  /** false: the account was created but the email must be confirmed before logging in. */
  signUp: (email: string, password: string, data: Record<string, string>) => Promise<boolean>;
  logOut: () => Promise<void>;
  /** Backend call as the signed-in user. */
  authed: <T>(path: string, method?: string, body?: unknown) => Promise<T>;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const session = useRef<auth.Session | null>(null);
  const [me, setMe] = useState<Me | null>(null);

  const forget = useCallback(() => {
    session.current = null;
    setMe(null);
  }, []);

  const authed = useCallback(
    async <T,>(path: string, method = "GET", body?: unknown): Promise<T> => {
      if (!session.current) throw new ApiError("login_required", "", 401);
      try {
        if (session.current.expiresAt - Date.now() < 60_000) session.current = await auth.refresh(session.current);
        return await request<T>(path, {
          method,
          headers: {
            Authorization: `Bearer ${session.current!.accessToken}`,
            ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
          },
          body: body !== undefined ? JSON.stringify(body) : undefined,
        });
      } catch (e) {
        if (e instanceof ApiError && e.errorCode === "login_required") forget();
        throw e;
      }
    },
    [forget],
  );

  const start = useCallback(
    async (s: auth.Session) => {
      session.current = s;
      try {
        setMe(await authed<Me>("/api/me"));
      } catch (e) {
        forget();
        throw e;
      }
    },
    [authed, forget],
  );

  const logIn = useCallback(async (email: string, password: string) => start(await auth.signIn(email, password)), [start]);

  const signUp = useCallback(
    async (email: string, password: string, data: Record<string, string>) => {
      const s = await auth.signUp(email, password, data);
      if (!s) return false;
      await start(s);
      return true;
    },
    [start],
  );

  const logOut = useCallback(async () => {
    const s = session.current;
    forget();
    if (s) await auth.signOut(s);
  }, [forget]);

  const value = useMemo(
    () => ({ enabled: auth.accountsEnabled, me, logIn, signUp, logOut, authed }),
    [me, logIn, signUp, logOut, authed],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
