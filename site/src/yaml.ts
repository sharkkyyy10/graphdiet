import type { DemoFact } from "./data";

/** The token estimator used everywhere in GraphDiet: characters / 4, rounded up. */
export function tokens(text: string): number {
  return Math.ceil(text.length / 4);
}

const cmp = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/** Mirror of graphdiet.serialize.render_facts: group by entity, then by key, stable order. */
export function renderFacts(facts: DemoFact[]): string {
  const byAnchor = new Map<string, DemoFact[]>();
  for (const f of facts) {
    const list = byAnchor.get(f.anchor) ?? [];
    list.push(f);
    byAnchor.set(f.anchor, list);
  }
  const lines: string[] = [];
  for (const anchor of [...byAnchor.keys()].sort(cmp)) {
    lines.push(`${anchor}:`);
    const byKey = new Map<string, DemoFact[]>();
    for (const f of byAnchor.get(anchor) ?? []) {
      const list = byKey.get(f.key) ?? [];
      list.push(f);
      byKey.set(f.key, list);
    }
    for (const key of [...byKey.keys()].sort(cmp)) {
      const items = (byKey.get(key) ?? []).slice().sort((a, b) => cmp(a.body, b.body));
      const [only] = items;
      if (items.length === 1 && only) lines.push(`  ${key}: ${only.body}`);
      else {
        lines.push(`  ${key}:`);
        for (const f of items) lines.push(`  - ${f.body}`);
      }
    }
  }
  return lines.length ? `${lines.join("\n")}\n` : "";
}

export function renderAbsence(slots: string[]): string {
  return slots.length ? `not_found: [${slots.join(", ")}]\n` : "";
}

export function renderDisputes(disputed: Record<string, Array<Record<string, string | number>>>): string {
  const keys = Object.keys(disputed).sort(cmp);
  if (!keys.length) return "";
  const lines = ["disputed:"];
  for (const k of keys) {
    const claims = (disputed[k] ?? [])
      .map(
        (c) =>
          `{${Object.entries(c)
            .map(([a, v]) => `${a}: ${v}`)
            .join(", ")}}`,
      )
      .join(", ");
    lines.push(`  ${k}: [${claims}]`);
  }
  return `${lines.join("\n")}\n`;
}
