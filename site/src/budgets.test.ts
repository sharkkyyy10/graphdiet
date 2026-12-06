import { describe, expect, it } from "vitest";
import { BUDGETS, budgetAt, formatTokens } from "./budgets";

describe("budgets", () => {
  it("clamps slider positions to the budget grid", () => {
    expect(budgetAt(-3)).toBe(64);
    expect(budgetAt(2)).toBe(256);
    expect(budgetAt(99)).toBe(2048);
    expect(BUDGETS).toHaveLength(6);
  });
  it("formats token counts", () => {
    expect(formatTokens(1)).toBe("1 token");
    expect(formatTokens(2048)).toBe("2,048 tokens");
  });
});
