import type { MbbRun, MbbTask } from "./data";

const SVG = "http://www.w3.org/2000/svg";

export const RUN_STYLE: Record<string, { label: string; color: string; dash?: string }> = {
  "graphdiet:knapsack": { label: "knapsack + blocks (ours)", color: "#2F7D5B" },
  "baseline:pcst_gretriever": { label: "PCST (G-Retriever)", color: "#B5552B" },
  "baseline:topk": { label: "top-k", color: "#2F5F98" },
  "baseline:ppr_threshold": { label: "PPR threshold", color: "#6A6F76" },
  "ablation:knapsack_plain_walk": { label: "knapsack, plain walk (ablation)", color: "#2F7D5B", dash: "5 4" },
  "ablation:knapsack_without_blocks": {
    label: "knapsack, no blocks (ablation)",
    color: "#2F7D5B",
    dash: "1 3",
  },
  "graphdiet:knapsack+absence": { label: "knapsack + not_found (ours)", color: "#2F7D5B" },
  "baseline:implicit_absence": { label: "implicit absence", color: "#6A6F76" },
  "graphdiet:knapsack+disputes": { label: "knapsack + disputed (ours)", color: "#2F7D5B" },
  "baseline:implicit_conflict": { label: "implicit conflict", color: "#6A6F76" },
};

export function styleOf(method: string): { label: string; color: string; dash?: string } {
  return RUN_STYLE[method] ?? { label: method.replace(/^[a-z]+:/, ""), color: "#1F2328" };
}

function node<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  text?: string,
): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Quality vs budget, log2 x axis, 95% CI bands. Returns the SVG element. */
export function paretoChart(task: MbbTask, title: string, yLabel: string): SVGSVGElement {
  const W = 640;
  const H = 360;
  const m = { l: 56, r: 16, t: 16, b: 48 };
  const budgets = task.runs[0]?.points.map((p) => p.budget) ?? [];
  const lows = task.runs.flatMap((r) => r.points.map((p) => p.ci_low));
  const yMin = Math.max(0, Math.floor((Math.min(...lows) - 0.02) * 10) / 10);
  const x = (b: number): number => {
    const lo = Math.log2(budgets[0] ?? 1);
    const hi = Math.log2(budgets[budgets.length - 1] ?? 2);
    return m.l + ((Math.log2(b) - lo) / Math.max(1e-9, hi - lo)) * (W - m.l - m.r);
  };
  const y = (q: number): number => m.t + (1 - (q - yMin) / (1 - yMin)) * (H - m.t - m.b);
  const svg = node("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-labelledby": "chart-title" });
  svg.append(node("title", { id: "chart-title" }, title));
  for (let t = yMin; t <= 1.0001; t += 0.1) {
    svg.append(node("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" }));
    svg.append(node("text", { x: m.l - 8, y: y(t) + 4, class: "tick", "text-anchor": "end" }, t.toFixed(1)));
  }
  for (const b of budgets) {
    svg.append(node("text", { x: x(b), y: H - m.b + 18, class: "tick", "text-anchor": "middle" }, String(b)));
  }
  svg.append(
    node(
      "text",
      { x: (m.l + W - m.r) / 2, y: H - 8, class: "axis", "text-anchor": "middle" },
      "Token budget (tokens, log scale)",
    ),
  );
  svg.append(
    node(
      "text",
      {
        x: 14,
        y: (m.t + H - m.b) / 2,
        class: "axis",
        transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`,
        "text-anchor": "middle",
      },
      yLabel,
    ),
  );
  const draw = (run: MbbRun): void => {
    const s = styleOf(run.method);
    const band = [
      ...run.points.map((p) => `${x(p.budget)},${y(p.ci_high)}`),
      ...run.points
        .slice()
        .reverse()
        .map((p) => `${x(p.budget)},${y(p.ci_low)}`),
    ].join(" ");
    svg.append(node("polygon", { points: band, fill: s.color, opacity: 0.12 }));
    const line = run.points.map((p) => `${x(p.budget)},${y(p.quality)}`).join(" ");
    svg.append(
      node("polyline", {
        points: line,
        fill: "none",
        stroke: s.color,
        "stroke-width": 2,
        ...(s.dash ? { "stroke-dasharray": s.dash } : {}),
        "data-method": run.method,
      }),
    );
    for (const p of run.points)
      svg.append(node("circle", { cx: x(p.budget), cy: y(p.quality), r: 3, fill: s.color }));
  };
  task.runs.forEach(draw);
  return svg;
}

export function legend(task: MbbTask): HTMLUListElement {
  const ul = document.createElement("ul");
  ul.className = "legend";
  for (const run of task.runs) {
    const s = styleOf(run.method);
    const li = document.createElement("li");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.backgroundColor = s.color;
    if (s.dash) sw.classList.add("dashed");
    li.append(sw, s.label);
    ul.append(li);
  }
  return ul;
}

export function resultsTable(task: MbbTask, caption: string, digits = 3): HTMLTableElement {
  const table = document.createElement("table");
  const cap = document.createElement("caption");
  cap.textContent = caption;
  table.append(cap);
  const budgets = task.runs[0]?.points.map((p) => p.budget) ?? [];
  const head = document.createElement("tr");
  for (const h of ["Method", ...budgets.map((b) => `${b}`)]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    head.append(th);
  }
  const thead = document.createElement("thead");
  thead.append(head);
  const tbody = document.createElement("tbody");
  for (const run of task.runs) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = styleOf(run.method).label;
    tr.append(th);
    for (const p of run.points) {
      const td = document.createElement("td");
      td.textContent = p.quality.toFixed(digits);
      td.title = `95% CI ${p.ci_low.toFixed(digits)} to ${p.ci_high.toFixed(digits)}, n = ${p.n}`;
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.append(thead, tbody);
  return table;
}
