export interface DemoNode {
  id: string;
  kind: "person" | "company" | "city" | "product";
  x: number;
  y: number;
}
export interface DemoEdge {
  f: number;
  s: number;
  t: number;
}
export interface DemoFact {
  s: string;
  o: string;
  rel: string;
  anchor: string;
  key: string;
  body: string;
  tokens: number;
  d?: number | null;
}
export interface Selection {
  facts: number[];
  covered?: number[];
  tokens: number;
  absent: string[];
  disputed: Record<string, Array<Record<string, string | number>>>;
}
export interface DemoQuestion {
  id: string;
  kind: string;
  text: string;
  answer: string;
  entities: string[];
  gold: number[];
  gold_missing: number;
  absent: string[];
  selections: Record<string, Record<string, Selection>>;
}
export interface DemoData {
  version: number;
  seed: number;
  budgets: number[];
  methods: string[];
  nodes: DemoNode[];
  edges: DemoEdge[];
  facts: Record<string, DemoFact>;
  questions: DemoQuestion[];
}
export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
  [extra: string]: number;
}
export interface MbbRun {
  method: string;
  points: MbbPoint[];
}
export interface MbbTask {
  task: string;
  quality_metric: string;
  budget_unit: string;
  runs: MbbRun[];
  [extra: string]: unknown;
}
export interface Mbb extends MbbTask {
  mbb_version: number;
  protocol: string;
  protocol_version: string;
  generated_by: string;
  environment: { python: string; platform: string; seed: number };
  questions?: { answerable: number; total: number };
  extraction?: Record<string, number>;
  reference?: Record<string, number>;
  tasks?: MbbTask[];
}

export async function loadJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
