import type { DemoData } from "./data";

export const COLORS = {
  paper: "#FBFAF6",
  ink: "#1F2328",
  grid: "#E6E2D8",
  muted: "#C9C4B8",
  accent: "#2F7D5B",
  gold: "#B5552B",
};

export interface Highlight {
  selected: Set<number>;
  gold: Set<number>;
  seeds: Set<string>;
}

/** Draws the demo graph on a canvas: everything grey, the selected subgraph in the accent colour. */
export class GraphView {
  private readonly ctx: CanvasRenderingContext2D;
  private highlight: Highlight = { selected: new Set(), gold: new Set(), seeds: new Set() };
  private fade = 1;
  private frame = 0;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly data: DemoData,
    private readonly motion: () => boolean,
  ) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("canvas 2d context unavailable");
    this.ctx = ctx;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  show(h: Highlight): void {
    this.highlight = h;
    cancelAnimationFrame(this.frame);
    if (!this.motion()) {
      this.fade = 1;
      this.draw();
      return;
    }
    const start = performance.now();
    const step = (now: number): void => {
      this.fade = Math.min(1, (now - start) / 240);
      this.draw();
      if (this.fade < 1) this.frame = requestAnimationFrame(step);
    };
    this.frame = requestAnimationFrame(step);
  }

  private draw(): void {
    const { canvas, ctx, data } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COLORS.paper;
    ctx.fillRect(0, 0, w, h);
    const pad = 16;
    const px = (x: number): number => pad + x * (w - 2 * pad);
    const py = (y: number): number => pad + y * (h - 2 * pad);
    const { selected, gold, seeds } = this.highlight;
    ctx.lineWidth = 1;
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    for (const e of data.edges) {
      if (selected.has(e.f)) continue;
      const a = data.nodes[e.s];
      const b = data.nodes[e.t];
      if (!a || !b) continue;
      ctx.moveTo(px(a.x), py(a.y));
      ctx.lineTo(px(b.x), py(b.y));
    }
    ctx.stroke();
    const lit = new Set<number>();
    ctx.globalAlpha = this.fade;
    for (const e of data.edges) {
      if (!selected.has(e.f)) continue;
      const a = data.nodes[e.s];
      const b = data.nodes[e.t];
      if (!a || !b) continue;
      lit.add(e.s);
      lit.add(e.t);
      ctx.strokeStyle = gold.has(e.f) ? COLORS.gold : COLORS.accent;
      ctx.lineWidth = gold.has(e.f) ? 3 : 2;
      ctx.beginPath();
      ctx.moveTo(px(a.x), py(a.y));
      ctx.lineTo(px(b.x), py(b.y));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    data.nodes.forEach((n, i) => {
      const on = lit.has(i);
      const seed = seeds.has(n.id);
      ctx.fillStyle = seed ? COLORS.ink : on ? COLORS.accent : COLORS.muted;
      ctx.beginPath();
      ctx.arc(px(n.x), py(n.y), seed ? 6 : on ? 4 : 2.5, 0, Math.PI * 2);
      ctx.fill();
      if (seed) {
        ctx.font = "13px 'IBM Plex Mono', monospace";
        ctx.fillStyle = COLORS.ink;
        ctx.fillText(n.id, px(n.x) + 9, py(n.y) - 8);
      }
    });
  }
}
