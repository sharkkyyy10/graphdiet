# GraphDiet

> Feed the model the subgraph, not the library.

GraphDiet turns documents into a knowledge graph once, offline. At question time it does not take the top-k
chunks: it solves for the evidence subgraph that best supports the question under a strict token budget, cites
the source sentence of every fact, and lists what it searched for but could not find.

**Status:** under construction, phase by phase, following [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).
No results are published yet; every number will come from a committed result file.

## Development

```bash
bash scripts/setup.sh   # once: Python venv, site dependencies, Chromium
bash scripts/check.sh   # the quality gate, run before every commit
```

## License

MIT, see [LICENSE](LICENSE).
