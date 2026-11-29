import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

/** True for a Supabase secret key (new "sb_secret_" form, or a legacy JWT with role service_role). */
function isSecretKey(value: string): boolean {
  if (value.startsWith("sb_secret_")) return true;
  const payload = value.split(".")[1];
  if (!payload) return false;
  try {
    return JSON.parse(Buffer.from(payload, "base64url").toString()).role === "service_role";
  } catch {
    return false;
  }
}

export default defineConfig(({ command, mode }) => {
  // Anything starting VITE_ is published to every visitor. Never let the service role key get there.
  const leaked = Object.entries(loadEnv(mode, process.cwd(), "VITE_")).filter(([, v]) => isSecretKey(v));
  if (leaked.length) {
    throw new Error(
      `${leaked.map(([k]) => k).join(", ")} holds a Supabase SERVICE ROLE key. It is secret and belongs only on the ` +
        "backend. Use the anon (publishable) key here, and rotate the exposed key if it was ever deployed.",
    );
  }
  if (command === "build" && mode === "production") {
    // The API URL is baked in at build time; refuse to ship a build that would call the wrong host.
    const url = loadEnv(mode, process.cwd(), "VITE_")["VITE_API_URL"] ?? "";
    if (!/^https:\/\/[^/]+[^/]$/.test(url)) {
      throw new Error(
        `VITE_API_URL must be an https URL with no trailing slash for production builds (got "${url}"). ` +
          "Set it in the Vercel project's Environment Variables.",
      );
    }
  }
  return {
    plugins: [react()],
    server: { port: 5173, strictPort: true },
  };
});
