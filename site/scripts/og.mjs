// Render public/og.png (1200x630) from the committed results. Run: node scripts/og.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const font = (p) => readFileSync(join(root, "node_modules", p)).toString("base64");
const serif = font("@fontsource/newsreader/files/newsreader-latin-600-normal.woff2");
const mono = font("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2");
const mbb = JSON.parse(readFileSync(join(root, "public/data/mbb.json"), "utf8"));
const at = (method, budget) =>
  mbb.runs
    .find((r) => r.method === method)
    .points.find((p) => p.budget === budget)
    .quality.toFixed(2);
const dots = Array.from({ length: 70 }, (_, i) => {
  const x = 760 + ((i * 97) % 380);
  const y = 70 + ((i * 53) % 470);
  const lit = i % 9 === 0 || i % 13 === 0;
  return `<circle cx="${x}" cy="${y}" r="${lit ? 7 : 4}" fill="${lit ? "#2F7D5B" : "#C9C4B8"}"/>`;
}).join("");
const html = `<!doctype html><html><head><style>
@font-face{font-family:N;src:url(data:font/woff2;base64,${serif})}
@font-face{font-family:M;src:url(data:font/woff2;base64,${mono})}
body{margin:0;width:1200px;height:630px;background:#FBFAF6;color:#1F2328;font-family:N}
.k{font:20px M;color:#2F7D5B;letter-spacing:.05em;position:absolute;left:72px;top:72px}
h1{position:absolute;left:72px;top:110px;width:640px;font-size:68px;line-height:1.08;margin:0}
p{position:absolute;left:72px;top:420px;width:640px;font:22px/1.5 M;color:#4A4F55;margin:0}
svg{position:absolute;left:0;top:0}
</style></head><body>
<svg width="1200" height="630">${dots}<line x1="0" y1="600" x2="1200" y2="600" stroke="#E6E2D8"/></svg>
<div class="k">MEANING BUDGET LAB · GRAPHDIET</div>
<h1>Feed the model the subgraph, not the library.</h1>
<p>${at("graphdiet:knapsack", 128)} answer-support recall at 128 tokens; the documents that name the entities hold a median of ${mbb.reference.full_documents_tokens_median} tokens.</p>
</body></html>`;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: join(root, "public/og.png") });
await browser.close();
console.log("wrote public/og.png");
