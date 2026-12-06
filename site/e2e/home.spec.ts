import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

async function ready(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.getByTestId("figure-status")).toContainText("selected");
}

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
  await ready(page);
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with GraphDiet", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^GraphDiet/);
});

test("selecting a question lights its subgraph", async ({ page }) => {
  await ready(page);
  const status = page.getByTestId("figure-status");
  const yaml = page.getByTestId("yaml");
  const before = await yaml.textContent();
  await page.getByTestId("question").selectOption({ index: 6 });
  await expect(yaml).not.toHaveText(before ?? "");
  expect(Number(await status.getAttribute("data-selected"))).toBeGreaterThan(0);
  await expect(page.getByTestId("gold").locator("li").first()).toContainText(/[✓✗]/);
});

test("the budget slider changes the token count", async ({ page }) => {
  await ready(page);
  const out = page.getByTestId("token-count");
  await page.getByTestId("budget").fill("0");
  await expect(out).toContainText("/ 64 tokens");
  const small = Number(await out.getAttribute("data-used"));
  await page.getByTestId("budget").fill("5");
  await expect(out).toContainText("/ 2,048 tokens");
  const large = Number(await out.getAttribute("data-used"));
  expect(small).toBeLessThanOrEqual(64);
  expect(large).toBeGreaterThan(small);
});

test("the YAML shown matches the token count computed by the Python serialiser", async ({ page }) => {
  await ready(page);
  for (const method of ["knapsack", "pcst", "topk", "ppr_threshold"]) {
    await page.locator(`input[name=method][value=${method}]`).check();
    for (const pos of ["0", "2", "5"]) {
      await page.getByTestId("budget").fill(pos);
      const shown = await page.getByTestId("yaml").getAttribute("data-tokens");
      const used = await page.getByTestId("token-count").getAttribute("data-used");
      expect(shown).toBe(used);
    }
  }
});

test("an unanswerable question shows what is not found", async ({ page }) => {
  await ready(page);
  const select = page.getByTestId("question");
  const options = await select.locator("option").allTextContents();
  const index = options.findIndex((o) => o.startsWith("unanswerable"));
  expect(index).toBeGreaterThanOrEqual(0);
  await select.selectOption({ index });
  await expect(page.getByTestId("yaml")).toContainText("not_found: [");
});

test("a contradicted fact shows both claims in the disputed block", async ({ page }) => {
  await ready(page);
  await page.getByTestId("question").selectOption({ index: 0 });
  await page.locator("input[name=method][value=knapsack]").check();
  await page.getByTestId("budget").fill("2");
  await expect(page.getByTestId("yaml")).toContainText("disputed:");
  await expect(page.getByTestId("yaml")).toContainText("{value: ");
});

test("results chart is drawn from mbb.json", async ({ page }) => {
  await ready(page);
  await expect(
    page.locator("#results-body svg polyline[data-method='graphdiet:knapsack']").first(),
  ).toBeVisible();
  await expect(page.locator("#results-body table").first()).toContainText("knapsack + blocks (ours)");
});

test("axe finds no serious or critical violations", async ({ page }) => {
  await ready(page);
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help} (${v.nodes.map((n) => n.target).join(", ")})`)).toEqual([]);
});

test("reduced motion turns animation off", async ({ browser }) => {
  const context = await browser.newContext({ reducedMotion: "reduce" });
  const page = await context.newPage();
  await page.goto("http://localhost:4321/");
  await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  await context.close();
});

test("the page fits a 360px-wide screen", async ({ browser }) => {
  const context = await browser.newContext({ viewport: { width: 360, height: 740 } });
  const page = await context.newPage();
  await page.goto("http://localhost:4321/");
  await expect(page.getByTestId("figure-status")).toContainText("selected");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await context.close();
});
