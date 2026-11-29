// Ask the local Supabase stand-in to stop its database cleanly before Playwright kills the process.
export default async function teardown() {
  const base = "http://127.0.0.1:54399";
  await fetch(`${base}/__local/shutdown`, { method: "POST" }).catch(() => undefined);
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 500));
    if (!(await fetch(`${base}/auth/v1/user`).catch(() => null))) break;
  }
  await new Promise((r) => setTimeout(r, 4000)); // pg_ctl stop and temp-folder removal
}
