export const BUDGETS = [64, 128, 256, 512, 1024, 2048] as const;
export type Budget = (typeof BUDGETS)[number];

export function budgetAt(index: number): Budget {
  const i = Math.min(BUDGETS.length - 1, Math.max(0, Math.round(index)));
  return BUDGETS[i] as Budget;
}

export function formatTokens(n: number): string {
  return `${n.toLocaleString("en-GB")} token${n === 1 ? "" : "s"}`;
}
