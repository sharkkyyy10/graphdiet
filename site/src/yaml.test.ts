import { describe, expect, it } from "vitest";
import type { DemoFact } from "./data";
import { renderAbsence, renderDisputes, renderFacts, tokens } from "./yaml";

const fact = (anchor: string, key: string, body: string): DemoFact => ({
  s: "",
  o: "",
  rel: key,
  anchor,
  key,
  body,
  tokens: 0,
});

describe("yaml mirror", () => {
  it("groups by entity and key in a stable order", () => {
    const text = renderFacts([
      fact("Brightline Labs", "supplies", "{to: Zeta Works, src: d2.s1}"),
      fact("Acme Corp", "founded", "{by: Ada Lin, year: 2011, src: d17.s3}"),
      fact("Brightline Labs", "supplies", "{to: Corvex Group, src: d2.s4}"),
    ]);
    expect(text).toBe(
      "Acme Corp:\n  founded: {by: Ada Lin, year: 2011, src: d17.s3}\n" +
        "Brightline Labs:\n  supplies:\n  - {to: Corvex Group, src: d2.s4}\n  - {to: Zeta Works, src: d2.s1}\n",
    );
  });
  it("renders the absence and dispute blocks", () => {
    expect(renderAbsence(["Acme Corp.founded_by"])).toBe("not_found: [Acme Corp.founded_by]\n");
    expect(renderAbsence([])).toBe("");
    expect(renderDisputes({ "X.born_in": [{ value: "A", src: "d1.s1", date: 2019 }] })).toBe(
      "disputed:\n  X.born_in: [{value: A, src: d1.s1, date: 2019}]\n",
    );
  });
  it("estimates tokens as characters over four", () => {
    expect(tokens("")).toBe(0);
    expect(tokens("abcde")).toBe(2);
  });
});
