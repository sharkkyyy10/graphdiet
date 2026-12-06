import type { DemoData, DemoFact } from "./data";
import { GraphView } from "./graph";
import { renderAbsence, renderDisputes, renderFacts, tokens } from "./yaml";

const METHOD_LABEL: Record<string, string> = {
  knapsack: "knapsack (ours)",
  pcst: "pcst (G-Retriever)",
  topk: "top-k",
  ppr_threshold: "PPR threshold",
};

function el<T extends HTMLElement>(sel: string): T {
  const found = document.querySelector<T>(sel);
  if (!found) throw new Error(`missing ${sel}`);
  return found;
}

export function mountFigure(data: DemoData, motion: () => boolean): void {
  const select = el<HTMLSelectElement>("#question");
  const methods = el<HTMLDivElement>("#methods");
  const slider = el<HTMLInputElement>("#budget");
  const out = el<HTMLOutputElement>("#budget-out");
  const yaml = el<HTMLPreElement>("#yaml");
  const goldList = el<HTMLUListElement>("#gold");
  const status = el<HTMLParagraphElement>("#figure-status");
  const view = new GraphView(el<HTMLCanvasElement>("#graph"), data, motion);

  slider.max = String(data.budgets.length - 1);
  select.replaceChildren(
    ...data.questions.map((q, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = `${q.kind}: ${q.text}`;
      return o;
    }),
  );
  let method = "knapsack";
  methods.replaceChildren(
    ...data.methods.map((m) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "method";
      input.value = m;
      input.checked = m === method;
      input.addEventListener("change", () => {
        method = m;
        update();
      });
      label.append(input, ` ${METHOD_LABEL[m] ?? m}`);
      return label;
    }),
  );

  const fact = (id: number): DemoFact => {
    const f = data.facts[String(id)];
    if (!f) throw new Error(`fact ${id} missing`);
    return f;
  };

  function update(): void {
    const q = data.questions[Number(select.value)];
    const budget = data.budgets[Number(slider.value)];
    if (!q || budget === undefined) return;
    const sel = q.selections[method]?.[String(budget)];
    if (!sel) return;
    const text =
      renderFacts(sel.facts.map(fact)) + renderAbsence(sel.absent ?? []) + renderDisputes(sel.disputed ?? {});
    yaml.textContent = text || "# nothing fits this budget";
    yaml.dataset.tokens = String(tokens(text));
    out.value = `${sel.tokens.toLocaleString("en-GB")} / ${budget.toLocaleString("en-GB")} tokens`;
    out.dataset.used = String(sel.tokens);
    // facts stated as fact lines, plus facts the disputed block spells out in full
    const chosen = new Set([...sel.facts, ...(sel.covered ?? [])]);
    goldList.replaceChildren(
      ...q.gold.map((g) => {
        const li = document.createElement("li");
        const f = fact(g);
        const hit = chosen.has(g);
        li.className = hit ? "hit" : "miss";
        li.textContent = `${hit ? "✓" : "✗"} ${f.anchor} · ${f.key}: ${f.body}`;
        return li;
      }),
    );
    if (q.gold_missing > 0) {
      const li = document.createElement("li");
      li.className = "miss";
      li.textContent = `✗ ${q.gold_missing} gold fact(s) never extracted from the text`;
      goldList.append(li);
    }
    if (!q.gold.length && !q.gold_missing) {
      const li = document.createElement("li");
      li.textContent = "Unanswerable: no fact holds the answer.";
      goldList.append(li);
    }
    const found = q.gold.filter((g) => chosen.has(g)).length;
    status.textContent = `${METHOD_LABEL[method] ?? method} selected ${chosen.size} facts; ${found} of ${
      q.gold.length + q.gold_missing
    } gold facts are in the context.`;
    status.dataset.selected = String(chosen.size);
    view.show({ selected: chosen, gold: new Set(q.gold), seeds: new Set(q.entities) });
  }

  select.addEventListener("change", update);
  slider.addEventListener("input", update);
  update();
}
