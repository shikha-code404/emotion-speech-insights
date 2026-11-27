// Checks for the dark/light redesign: theme toggle, true numbers, wording, new pages at phone width.
import { expect, test } from "@playwright/test";

const BANNED_ANYWHERE = /depression detection|anxiety monitoring|ai therapy|real-time|encrypt|fda|hospital|diagnosed|risk score/i;

test("theme toggle switches dark/light in memory only", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.getByRole("button", { name: "Switch to light theme" }).click();
  await expect(page.locator("html")).toHaveClass(/light/);
  await page.getByRole("link", { name: "Research" }).first().click();
  await expect(page.locator("html")).toHaveClass(/light/); // kept while navigating
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
  await page.reload();
  await expect(page.locator("html")).toHaveClass(/dark/); // not persisted
});

test("home stats and emotion list come from /api/model-info", async ({ page, request }) => {
  const info = await (await request.get("http://localhost:8000/api/model-info")).json();
  await page.goto("/");
  const stats = page.getByTestId("hero-stats");
  await expect(stats).toContainText(String(info.labels.length));
  await expect(stats).toContainText(Number(info.training.clips).toLocaleString());
  const list = page.getByRole("list", { name: "Emotions the model recognises" });
  await expect(list.getByRole("listitem")).toHaveCount(info.labels.length);
});

test("no disallowed wording on any page; new pages fit a phone screen", async ({ page }) => {
  for (const p of ["/", "/about", "/research", "/team", "/voice", "/questionnaire", "/privacy"]) {
    await page.goto(p);
    await page.waitForLoadState("networkidle");
    expect(await page.locator("body").innerText(), p).not.toMatch(BANNED_ANYWHERE);
  }
  await page.setViewportSize({ width: 375, height: 800 });
  for (const p of ["/research", "/team"]) {
    await page.goto(p);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow, p).toBeLessThanOrEqual(1);
  }
  await page.getByRole("button", { name: "Open menu" }).click();
  await expect(page.getByRole("link", { name: "Try it" })).toBeVisible();
});
