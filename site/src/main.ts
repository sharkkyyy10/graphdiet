import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";
import { legend, paretoChart, resultsTable, styleOf } from "./chart";
import { type DemoData, loadJson, type Mbb, type MbbTask } from "./data";
import { mountFigure } from "./figure";

const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
const applyMotion = (): void => {
  document.documentElement.dataset.motion = reduce.matches ? "off" : "on";
};
applyMotion();
reduce.addEventListener("change", applyMotion);
const motionOn = (): boolean => document.documentElement.dataset.motion !== "off";

const fmt = (x: number): string => x.toFixed(3);

function quality(task: MbbTask, method: string, budget: number): number | undefined {
  return task.runs.find((r) => r.method === method)?.points.find((p) => p.budget === budget)?.quality;
}

function renderTask(host: HTMLElement, task: MbbTask, title: string, yLabel: string, note: string): void {
  const fig = document.createElement("figure");
  fig.className = "chart";
  fig.append(paretoChart(task, title, yLabel), legend(task));
  const cap = document.createElement("figcaption");
  cap.textContent = note;
  fig.append(cap);
  host.append(fig, resultsTable(task, `${title}: mean per budget (hover a cell for its 95% CI and n).`));
}

function renderResults(mbb: Mbb): void {
  const host = document.querySelector<HTMLElement>("#results-body");
  if (!host) return;
  host.replaceChildren();
  const n = mbb.questions?.answerable ?? mbb.runs[0]?.points[0]?.n ?? 0;
  const source = `Source: results/mbb.json, ${mbb.generated_by}; seed ${mbb.environment.seed}; bootstrap 95% CIs over 1,000 resamples.`;
  const summary = document.createElement("p");
  summary.dataset.testid = "results-summary";
  const ours = "graphdiet:knapsack";
  const parts = [64, 256].map((b) => {
    const cells = mbb.runs.map(
      (r) => `${styleOf(r.method).label} ${fmt(quality(mbb, r.method, b) ?? Number.NaN)}`,
    );
    return `At ${b} tokens: ${cells.join(", ")}.`;
  });
  const ref = mbb.reference?.full_documents_tokens_median;
  summary.textContent = `Answer-support recall over ${n} answerable questions. ${parts.join(" ")}${
    ref
      ? ` For reference, the documents that name the question's entities hold a median of ${ref} tokens.`
      : ""
  }`;
  host.append(summary);
  renderTask(
    host,
    mbb,
    "Answer-support recall against token budget",
    "Answer-support recall",
    `${source} Recall is the share of gold support facts in the selected context; ${ours} is GraphDiet's selector.`,
  );
  for (const task of mbb.tasks ?? []) {
    const h = document.createElement("h3");
    h.textContent = String(task.title ?? task.task);
    const p = document.createElement("p");
    p.textContent = String(task.description ?? "");
    host.append(h, p);
    renderTask(
      host,
      task,
      String(task.title ?? task.task),
      String(task.y_label ?? task.quality_metric),
      source,
    );
  }
  const ex = mbb.extraction;
  const exEl = document.querySelector<HTMLElement>("#extraction-numbers");
  if (ex && exEl) {
    exEl.textContent = `On the evaluation world the rule-based extractor reaches precision ${(
      ex.precision ?? 0
    ).toFixed(
      4,
    )} and recall ${(ex.recall ?? 0).toFixed(4)} (${ex.gold} statements); every method above works on this extracted graph, not on the ground truth.`;
  }
}

async function main(): Promise<void> {
  const status = document.querySelector<HTMLElement>("#figure-status");
  try {
    const [demo, mbb] = await Promise.all([
      loadJson<DemoData>("/data/demo-graph.json"),
      loadJson<Mbb>("/data/mbb.json"),
    ]);
    mountFigure(demo, motionOn);
    renderResults(mbb);
  } catch (err) {
    if (status) status.textContent = `Could not load the figure data (${String(err)}).`;
  }
}

void main();
