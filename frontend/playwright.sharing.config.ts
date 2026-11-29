// Browser tests for accounts and sharing: `npm run e2e:sharing`.
// Starts its own local Supabase stand-in (real PostgreSQL, see supabase/README.md), API and website on separate
// ports, so it never touches a running dev server or a real Supabase project.
import { defineConfig, devices } from "@playwright/test";
import { createHmac } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(__dirname, "..");
const python = path.join(repo, process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python");

export const SUPABASE_URL = "http://127.0.0.1:54399";
const API_URL = "http://localhost:8100";
const WEB_URL = "http://localhost:5273";

// Same development-only keys as supabase/local/local_supabase.py.
function localKey(role: string): string {
  const b64 = (v: object) => Buffer.from(JSON.stringify(v)).toString("base64url");
  const body = `${b64({ alg: "HS256", typ: "JWT" })}.${b64({ role, iss: "local" })}`;
  return `${body}.${createHmac("sha256", "local-development-only-jwt-secret-not-for-production").update(body).digest("base64url")}`;
}

export default defineConfig({
  testDir: "./e2e-sharing",
  timeout: 180_000,
  expect: { timeout: 15_000 },
  workers: 1,
  reporter: [["list"]],
  globalTeardown: "./e2e-sharing/teardown.ts",
  use: { baseURL: WEB_URL, trace: "retain-on-failure", screenshot: "only-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `"${python}" supabase/local/local_supabase.py --port 54399 --seed`,
      cwd: repo,
      url: `${SUPABASE_URL}/auth/v1/user`, // answers 401 once ready
      reuseExistingServer: false,
      timeout: 180_000,
    },
    {
      command: `"${python}" -m uvicorn backend.app.main:app --port 8100`,
      cwd: repo,
      url: `${API_URL}/api/health`,
      reuseExistingServer: false,
      timeout: 180_000,
      env: {
        SUPABASE_URL,
        SUPABASE_ANON_KEY: localKey("anon"),
        SUPABASE_SERVICE_ROLE_KEY: localKey("service_role"),
        ALLOWED_ORIGINS: WEB_URL,
      },
    },
    {
      command: "npx vite --port 5273 --strictPort",
      url: WEB_URL,
      reuseExistingServer: false,
      timeout: 180_000,
      env: { VITE_API_URL: API_URL, VITE_SUPABASE_URL: SUPABASE_URL, VITE_SUPABASE_ANON_KEY: localKey("anon") },
    },
  ],
});
