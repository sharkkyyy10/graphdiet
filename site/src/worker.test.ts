import { describe, expect, it } from "vitest";
import worker from "../../worker/index.js";

const assets = {
  async fetch(request: Request): Promise<Response> {
    const path = new URL(request.url).pathname;
    if (path === "/index.html") return new Response("<title>GraphDiet</title>", { status: 200 });
    if (path === "/data/mbb.json") return new Response("{}", { status: 200 });
    return new Response("missing", { status: 404 });
  },
};

const get = (path: string, accept = "*/*"): Promise<Response> =>
  worker.fetch(new Request(`https://example.test${path}`, { headers: { accept } }), { ASSETS: assets });

describe("edge worker", () => {
  it("answers the health check", async () => {
    const res = await get("/healthz");
    expect(await res.text()).toBe("ok");
  });
  it("forbids framing on every response", async () => {
    for (const path of ["/healthz", "/data/mbb.json", "/some/route"]) {
      const res = await get(path, "text/html");
      expect(res.headers.get("x-frame-options")).toBe("DENY");
      expect(res.headers.get("content-security-policy")).toBe("frame-ancestors 'none'");
    }
  });
  it("falls back to index.html for HTML routes only", async () => {
    expect(await (await get("/some/route", "text/html")).text()).toContain("<title>GraphDiet");
    expect((await get("/missing.png")).status).toBe(404);
  });
});
