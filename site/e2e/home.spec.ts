import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home page loads with no console errors and no failed requests", async ({ page }) => {
  const errors: string[] = [];
  const failed: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("requestfailed", (r) => failed.push(r.url()));
  page.on("response", (r) => {
    if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`);
  });
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with GraphDiet", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^GraphDiet/);
});

test("the budget control responds to input", async ({ page }) => {
  await page.goto("/");
  const out = page.getByTestId("token-count");
  await expect(out).toHaveText("256 tokens");
  await page.locator("#budget").fill("4");
  await expect(out).toHaveText("1,024 tokens");
});

test("axe finds no serious or critical violations", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help}`)).toEqual([]);
});

test("reduced motion turns animation off", async ({ browser }) => {
  const context = await browser.newContext({ reducedMotion: "reduce" });
  const page = await context.newPage();
  await page.goto("http://localhost:4321/");
  await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  await context.close();
});
