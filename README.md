# GraphDiet

> Feed the model the subgraph, not the library.

GraphDiet turns documents into a knowledge graph once, offline. At question time it does not take the top-k
chunks: it chooses the evidence subgraph that collects the most relevance under a strict token budget, cites the
source sentence of every fact, and appends what it searched for but could not find, and which sources disagree.

**Live:** <https://graphdiet.shantpaulchanditala.workers.dev> · part of the Meaning Budget programme

![The interactive figure: a question, a selector and a budget light up the chosen subgraph](docs/screenshot.png)

## Quickstart

Requires Python 3.11 or newer (Node 22 only for the site).

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/graphdiet world --seed 1 --out data/world/            # synthetic documents + ground truth
.venv/bin/graphdiet build data/world/docs/ --out data/graph.pkl  # extract the graph from the text
.venv/bin/graphdiet ask data/graph.pkl "Which was founded earlier, Miontium Works or Cearkora Partners?" \
  --budget 128
```

prints the context a model would receive (this is the real output for seed 1):

```yaml
Cearkora Partners:
  founded:
  - {by: Nadia Zamora, year: 1991, src: d1858.s10}
  - {by: Samir Okafor, year: 1991, src: d1859.s1}
Enzo Demir:
  works_at: {org: Cearkora Partners, since: 1991, src: d1023.s1}
Helix P9:
  made_by: {by: Miontium Works, src: d2347.s11}
Marco Szabo:
  works_at: {org: Cearkora Partners, since: 2002, src: d1071.s4}
disputed:
  Cearkora.founded_by: [{value: Samir Okafor, src: d1859.s1, date: 2020}, {value: Nadia Zamora, src: d1858.s10, date: 2022}]
# 120/128 tokens, 5 facts, method knapsack
```

Two sources disagree about who founded Cearkora Partners, so both claims appear with their dates. The budget
also shows its teeth: Miontium Works' founding fact is in the graph but did not fit in 128 tokens; at
`--budget 256` it does.

Every fact carries `src` (document and sentence) for citation. `not_found` lists each (entity, relation) slot the
question implies for which the graph holds no fact; `disputed` lists conflicting claims with their sources and
dates, oldest first.

## How it works

1. **World.** A seeded generator writes a fictional universe of 3,000 people, companies, cities and products
   with about 11,600 typed relations into documents (40 sentence templates, pronouns, distractor sentences and
   dated contradictions), plus 2,000 questions with exact gold support facts. A quarter of them are
   unanswerable.
2. **Extract.** A deterministic rule-based extractor: a verb lexicon per relation (active, passive, fronted and
   apposition forms), an alias table built from first mentions, and pronouns resolved to the document's topic
   when it agrees in type and gender, otherwise by recency. Its precision and recall are measured, because it is part of the system under test.
3. **Graph.** Each statement is a fact node in a `networkx.MultiDiGraph` with relation, date, source document and
   sentence, and a token cost: its YAML line length divided by four, the one estimator used everywhere.
4. **Score.** A fact's prize is personalised PageRank from the question's entities (teleport 0.15), times the
   affinity between the question's cue words and the fact's relation, times recency for questions about a year.
   The walk is relation-biased: from an entity it steps into a fact in proportion to that affinity.
5. **Select.** Four selectors spend the budget: `topk`, `ppr_threshold`, `knapsack` (greedy by prize per token
   with a connectivity bonus, improved by swaps, never below top-k on total prize) and `pcst`, a
   Goemans–Williamson prize-collecting Steiner tree pruned to the budget. None ever exceeds the budget; the
   `not_found` and `disputed` blocks are reserved out of it first.

Hyperparameters were tuned on a separate world (seed 2). Results below are on seed 1 only.

## Results

<!-- results:start -->
Measured on the seed-1 world by `graphdiet bench --full --out results/mbb.json` (3000 entities, 11598 facts). Budgets are in tokens (characters / 4); cells are means, 95% bootstrap intervals are in the file.

**Answer-support recall** (1500 answerable questions; share of gold support facts in the context):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| knapsack + blocks (ours) | 0.905 | 0.966 | 0.993 | 0.996 | 0.999 | 0.999 |
| PCST (G-Retriever) | 0.846 | 0.953 | 0.995 | 0.997 | 0.999 | 0.999 |
| top-k | 0.897 | 0.969 | 0.992 | 0.995 | 0.998 | 0.999 |
| PPR threshold | 0.870 | 0.939 | 0.962 | 0.991 | 0.997 | 0.999 |
| knapsack, plain walk (ablation) | 0.824 | 0.864 | 0.890 | 0.969 | 0.990 | 0.993 |
| knapsack, no blocks (ablation) | 0.905 | 0.970 | 0.993 | 0.996 | 0.999 | 0.999 |

**At 64 tokens, by question kind:**

| Method | 1hop | 2hop | 3hop | comparison | temporal |
|---|---:|---:|---:|---:|---:|
| knapsack + blocks (ours) | 0.989 | 0.907 | 0.647 | 0.916 | 0.982 |
| PCST (G-Retriever) | 0.992 | 0.929 | 0.631 | 0.493 | 0.983 |
| top-k | 0.987 | 0.885 | 0.633 | 0.916 | 0.982 |

**Negative context** (500 unanswerable questions; abstention support, false-absence rate on answerable questions in brackets):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| knapsack + not_found (ours) | 1.000 (0.001) | 1.000 (0.001) | 1.000 (0.001) | 1.000 (0.001) | 1.000 (0.001) | 1.000 (0.001) |
| implicit absence | 1.000 (0.203) | 1.000 (0.071) | 1.000 (0.021) | 1.000 (0.013) | 1.000 (0.003) | 1.000 (0.002) |

Median `not_found` block: 11 tokens. The one slot wrongly reported absent comes from a fact the extractor missed or attached to the wrong entity.

**Disputed context** (208 injected contradictions on a question's chain; coverage, dispute precision in brackets):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| knapsack + disputed (ours) | 0.000 (1.000) | 0.938 (0.995) | 0.995 (0.995) | 1.000 (0.995) | 1.000 (0.995) | 1.000 (0.995) |
| implicit conflict | 0.779 (0.994) | 0.947 (0.995) | 0.995 (0.996) | 0.995 (0.997) | 1.000 (0.998) | 1.000 (0.994) |

Median `disputed` block: 32 tokens.

Extraction against ground truth: precision 0.9997, recall 0.9997 (11598 statements). The documents that name a question's entities hold a median of 822 tokens; the whole corpus holds 216826.
<!-- results:end -->

What the numbers say, plainly:

- **The prize matters more than the selector.** The relation-biased walk is the largest single gain (compare the
  plain-walk ablation). With it, the knapsack and top-k are within each other's confidence intervals.
- **The blocks are nearly free.** `not_found` costs nothing measurable. The disputed block may use at most 35% of
  the budget and does not repeat facts it already states, so GraphDiet's full context matches the no-blocks
  ablation at 64 tokens and trails it by a fraction of a point at 128. The price: at 64 tokens a dispute does not
  fit in that share, so disputes are only shown from 128 tokens up.
- **PCST is a trade-off.** The tree constraint helps 2-hop questions and hurts comparisons, whose two entities sit
  far apart in the graph.
- **Negative context works.** `not_found` names the missing slot for every unanswerable question, and its
  false-absence rate on answerable questions stays well under the 2% target; the remaining case traces to an
  extraction error. Treating silence as absence misfires far more often at small budgets.
- **Disputes are mostly already in the context at larger budgets.** The plain selection then usually contains both
  conflicting claims; the block's value is labelling them as a conflict, with source dates.

## Prior art and what is different

Close prior art exists; GraphDiet builds on it, and what is new is the combination: budgeted subgraph selection
plus explicit negative and disputed context, measured on one shared benchmark format.

- [G-Retriever](https://arxiv.org/abs/2402.07630) (NeurIPS 2024) formulates graph retrieval as a prize-collecting
  Steiner tree. **The PCST selector here is G-Retriever's idea**, re-implemented with a strict token budget and
  reported as a baseline, not as ours.
- [Microsoft GraphRAG](https://arxiv.org/abs/2404.16130), [LLMLingua](https://arxiv.org/abs/2310.05736) and
  ["Sufficient context"](https://arxiv.org/abs/2411.06037) analyses of RAG.
- Cache-aware context ordering: [RAGCache](https://arxiv.org/abs/2404.12457),
  [RAGCache++](https://tantansir.github.io/assets/RAGCACHE++.pdf), [CacheWeaver](https://arxiv.org/abs/2606.19667),
  [RAGBoost](https://arxiv.org/abs/2511.03475) and
  [Prefix Sharing Is a Sorting Problem](https://arxiv.org/abs/2609.13692).
- Conflict-aware retrieval: [Knowledge Conflicts for LLMs: A Survey](https://aclanthology.org/2024.emnlp-main.486/),
  [the CONFLICTS benchmark](https://arxiv.org/abs/2506.08500) and [MAGIC](https://arxiv.org/abs/2507.21544).

**What is ours:** negative context ("known unknowns") and its evaluation on unanswerable questions; the disputed
block (behind the `MOONSHOT` flag, on by default; `MOONSHOT=0` turns it off).

## Honest limits

- The evaluation world is synthetic and written by the same project as the extractor, so extraction is easier
  than on real text. The numbers measure selection, not open-domain reading.
- Recall of gold support facts is a proxy: no language model answers the questions, so there is no claim about
  end-to-end answer accuracy.
- The `not_found` block relies on cue-to-slot rules that match the benchmark's question templates; free-form
  questions outside those rules get no block.
- Contradictions are injected (an older source claims a different value); the disputed block does not decide
  which claim is right.

## Privacy

The site is static: no cookies, no third-party requests, nothing sent back. GraphDiet runs locally on your own
documents.

## Development

```bash
bash scripts/setup.sh                                  # once: Python venv, site dependencies, Chromium
bash scripts/check.sh                                  # the quality gate, run before every commit
.venv/bin/graphdiet bench --full --out results/mbb.json  # about five minutes; then copy to site/public/data/
.venv/bin/graphdiet demo                               # the site's figure data (about four minutes)
.venv/bin/graphdiet report                             # refresh the results block above from results/mbb.json
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CITATION.cff](CITATION.cff). The build
plan is in [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md).

## License

MIT, see [LICENSE](LICENSE).
