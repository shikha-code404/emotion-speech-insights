// The whole professional-support flow in a browser: directory, application, approval, consented sharing,
// note, revocation, deletion. Set SHOTS_DIR to save screenshots.
import { expect, test, type Page } from "@playwright/test";
import path from "node:path";

const LOCAL = "http://127.0.0.1:54399";
const PASSWORD = "test-password-1";
const DOCTOR = "Dr. Sample Account, not a real doctor";
const SPEECH_AND_CLINICAL_BANNED = /diagnosed|disorder|patient|risk score/i;

async function shot(page: Page, name: string) {
  const dir = process.env.SHOTS_DIR;
  if (!dir) return;
  await page.evaluate(() => {
    (document.activeElement as HTMLElement | null)?.blur();
    window.scrollTo(0, 0); // keeps the sticky navbar at the top of full-page captures
  });
  await page.waitForTimeout(700); // let fade-ins finish
  await page.screenshot({ path: path.join(dir, `${name}.png`), fullPage: true });
}

async function createAccount(page: Page, email: string) {
  await page.getByRole("button", { name: "Create account" }).click();
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.getByRole("button", { name: "Create my account" }).click();
}

async function logIn(page: Page, email: string) {
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(PASSWORD);
  await page.locator("form").getByRole("button", { name: "Log in" }).click();
}

test("directory, approval, consented sharing, note, revocation and deletion", async ({ browser }) => {
  const person = async () => (await browser.newContext()).newPage();
  const admin = await person();
  const doctor = await person();
  const user = await person();

  // --- Find Professional Help: no login, helplines first, verified rows only ---
  await user.goto("/help");
  await expect(user.getByTestId("helplines")).toContainText("14416");
  await expect(user.getByTestId("helplines")).toContainText("1-800-891-4416");
  const list = user.getByTestId("professional-list").getByRole("listitem");
  await expect(list).toHaveCount(3);
  for (const item of await list.all()) await expect(item).toContainText("Sample profile, not a real doctor");
  await expect(user.getByText("UNVERIFIED")).toHaveCount(0);
  await shot(user, "help");

  // --- A professional applies and has to wait ---
  await doctor.goto("/doctor");
  await doctor.getByRole("button", { name: "Apply as a professional" }).click();
  await doctor.getByLabel("Full name").fill(DOCTOR);
  await doctor.getByRole("combobox", { name: /^Profession/ }).selectOption("Psychiatrist");
  await doctor.getByLabel("Registration body").selectOption("NMC");
  await doctor.getByLabel("Registration number").fill("SAMPLE-9999");
  await doctor.getByLabel("City").fill("Sample City");
  await doctor.getByLabel("Email").fill("sample.professional@example.com");
  await doctor.getByLabel("Password").fill(PASSWORD);
  await doctor.getByRole("button", { name: "Send application" }).click();
  await expect(doctor.getByTestId("doctor-waiting")).toContainText("Waiting for approval");
  await expect(doctor.getByTestId("shared-result")).toHaveCount(0);

  // --- An administrator checks the registry and approves ---
  await admin.goto("/admin");
  await createAccount(admin, "admin@example.com");
  await expect(admin.getByText("This page is for administrators.")).toBeVisible();
  await admin.request.post(`${LOCAL}/__local/make-admin`, { data: { email: "admin@example.com" } });
  await admin.getByRole("button", { name: "Log out" }).click();
  await logIn(admin, "admin@example.com");
  const application = admin.getByTestId("application");
  await expect(application).toContainText("SAMPLE-9999");
  await expect(application.getByRole("link", { name: /NMC Indian Medical Register/ })).toHaveAttribute("href", /nmc\.org\.in/);
  const approve = application.getByRole("button", { name: /Approve/ });
  await expect(approve).toBeDisabled(); // must confirm the manual check first
  await application.getByLabel(/I checked this name and number/).check();
  await shot(admin, "admin-approval");
  await approve.click();
  await expect(admin.getByText("No pending applications.")).toBeVisible();
  await expect(admin.getByTestId("approval-log")).toContainText("approved");

  // --- A user takes the questionnaire and gets the "Talk to a professional" button ---
  await user.goto("/questionnaire");
  await user.getByLabel(/I agree to send my answers/).check();
  for (let n = 1; n <= 21; n++) {
    await user.locator(`#q${n}-${[2, 4, 7, 9, 15, 19, 20].includes(n) ? 3 : 1}`).check();
    if (n % 3 === 0 && n < 21) await user.getByRole("button", { name: "Next" }).click();
  }
  await user.getByRole("button", { name: "See my result" }).click();
  await user.getByRole("link", { name: "View results" }).click();
  const card = user.getByTestId("survey-card");
  await expect(card).toContainText("Extremely Severe");
  const [helpTab] = await Promise.all([
    user.context().waitForEvent("page"),
    card.getByRole("link", { name: "Talk to a professional" }).click(),
  ]);
  await expect(helpTab.getByTestId("helplines")).toBeVisible();
  await helpTab.close();
  await expect(card).toBeVisible(); // the result stayed on screen

  // --- Consented sharing, logging in without leaving the results page ---
  const panel = user.getByTestId("share-panel");
  await panel.getByRole("button", { name: "Choose a professional" }).click();
  await createAccount(user, "sample.user@example.com");
  await panel.getByLabel(new RegExp(DOCTOR.replace(".", "\\."))).check();
  await panel.getByRole("button", { name: "Continue" }).click();
  const consent = user.getByTestId("share-consent");
  await expect(consent).toContainText("Self-report screening result, not a diagnosis");
  await expect(consent).toContainText("your answers to the 21 statements");
  await expect(consent).toContainText("any voice check result or recording");
  const send = consent.getByRole("button", { name: "Share this result" });
  await expect(send).toBeDisabled();
  await shot(user, "share-consent");
  await consent.getByRole("checkbox").check();
  await send.click();
  await expect(panel).toContainText("Result shared");

  // --- The professional sees exactly that, and writes a note ---
  await doctor.getByRole("button", { name: "Log out" }).click();
  await logIn(doctor, "sample.professional@example.com");
  const shared = doctor.getByTestId("shared-result");
  await expect(shared).toHaveCount(1);
  await expect(shared).toContainText("Self-report screening result, not a diagnosis");
  await expect(shared).toContainText("Extremely Severe");
  expect(await doctor.locator("main").innerText()).not.toContain("sample.user@example.com");
  await shared.getByLabel(/Add a short note/).fill("Thank you for sharing. Please contact the clinic if you would like to talk.");
  await shared.getByRole("button", { name: "Add note" }).click();
  await expect(shared).toContainText("Note from Dr. Sample Account, not a real doctor");
  expect(await doctor.locator("main").innerText()).not.toMatch(SPEECH_AND_CLINICAL_BANNED);
  await shot(doctor, "doctor-dashboard");

  // --- The user reads the note and revokes (in-app navigation keeps the in-memory login) ---
  await user.getByRole("link", { name: "My account" }).first().click();
  const mine = user.getByTestId("my-share");
  await expect(mine).toContainText("Note from Dr. Sample Account, not a real doctor");
  await shot(user, "my-account");
  await mine.getByRole("button", { name: "Revoke access" }).click();
  await mine.getByRole("button", { name: "Yes, revoke access" }).click();
  await expect(mine).toContainText("Revoked");
  await doctor.getByRole("button", { name: "Refresh" }).click();
  await expect(doctor.getByTestId("shared-result")).toHaveCount(0);
  await expect(doctor.getByText("No results are shared with you right now.")).toBeVisible();

  // --- Nothing in browser storage; reload logs out ---
  for (const p of [user, doctor, admin]) {
    expect(await p.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
  }

  // --- Delete my account and data ---
  await user.getByRole("button", { name: "Delete my account and data" }).click();
  const confirm = user.getByRole("button", { name: "Permanently delete" });
  await expect(confirm).toBeDisabled();
  await user.getByLabel("Type DELETE to confirm").fill("DELETE");
  await confirm.click();
  await expect(user.getByText("Your account and data have been deleted.")).toBeVisible();
  await logIn(user, "sample.user@example.com");
  await expect(user.getByRole("alert")).toContainText("Email or password not recognised");

  // --- Phone width ---
  await user.setViewportSize({ width: 375, height: 800 });
  for (const p of ["/help", "/account", "/doctor", "/admin", "/privacy"]) {
    await user.goto(p);
    await user.waitForLoadState("networkidle");
    const overflow = await user.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, p).toBeLessThanOrEqual(1);
  }
});

test("a voice result never offers sharing or professional help", async ({ page }) => {
  await page.route("**/api/analyze", (route) =>
    route.fulfill({
      json: {
        prediction_type: "vocal_emotion", predicted_emotion: "sadness", confidence: 0.9,
        scores: [{ emotion: "sadness", score: 0.9 }, { emotion: "neutral", score: 0.1 }],
        uncertainty: "low", model_version: "test", audio_duration_seconds: 6, notice: "Vocal emotion estimate only.",
      },
    }),
  );
  await page.goto("/voice");
  await page.getByLabel(/I agree to send this clip/).check();
  await page.getByRole("button", { name: "Upload an audio file" }).click();
  const wav = Buffer.alloc(44 + 32000);
  wav.write("RIFF", 0); wav.writeUInt32LE(36 + 32000, 4); wav.write("WAVEfmt ", 8); wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(32000, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write("data", 36); wav.writeUInt32LE(32000, 40);
  await page.getByLabel(/Choose an audio file/).setInputFiles({ name: "a.wav", mimeType: "audio/wav", buffer: wav });
  await page.getByRole("button", { name: "Analyse this clip" }).click();
  await page.getByRole("link", { name: "View results" }).click();
  await expect(page.getByTestId("voice-card")).toBeVisible();
  await expect(page.getByTestId("share-panel")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Talk to a professional" })).toHaveCount(0);
});
