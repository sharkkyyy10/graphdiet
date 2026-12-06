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
   apposition forms), an alias table built from first mentions, and pronouns resolved by recency with gender
   agreement. Its precision and recall are measured, because it is part of the system under test.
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
| knapsack + blocks (ours) | 0.801 | 0.911 | 0.942 | 0.948 | 0.953 | 0.955 |
| PCST (G-Retriever) | 0.801 | 0.905 | 0.945 | 0.949 | 0.953 | 0.955 |
| top-k | 0.850 | 0.921 | 0.943 | 0.947 | 0.952 | 0.955 |
| PPR threshold | 0.823 | 0.893 | 0.916 | 0.941 | 0.948 | 0.951 |
| knapsack, plain walk (ablation) | 0.784 | 0.826 | 0.849 | 0.922 | 0.943 | 0.947 |
| knapsack, no blocks (ablation) | 0.857 | 0.923 | 0.944 | 0.948 | 0.953 | 0.955 |

**At 64 tokens, by question kind:**

| Method | 1hop | 2hop | 3hop | comparison | temporal |
|---|---:|---:|---:|---:|---:|
| knapsack + blocks (ours) | 0.883 | 0.773 | 0.524 | 0.782 | 0.953 |
| PCST (G-Retriever) | 0.933 | 0.857 | 0.591 | 0.491 | 0.955 |
| top-k | 0.928 | 0.817 | 0.604 | 0.880 | 0.953 |

**Negative context** (500 unanswerable questions; abstention support, false-absence rate on answerable questions in brackets):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| knapsack + not_found (ours) | 0.978 (0.054) | 0.978 (0.054) | 0.978 (0.054) | 0.978 (0.054) | 0.978 (0.054) | 0.978 (0.054) |
| implicit absence | 0.988 (0.256) | 0.988 (0.129) | 0.988 (0.084) | 0.988 (0.077) | 0.988 (0.067) | 0.988 (0.066) |

Median `not_found` block: 11 tokens. Every one of the 57 slots wrongly reported absent comes from a fact the extractor missed or attached to the wrong entity.

**Disputed context** (208 injected contradictions on a question's chain; coverage, dispute precision in brackets):

| Method | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|---:|---:|
| knapsack + disputed (ours) | 0.909 (0.758) | 0.971 (0.757) | 0.981 (0.758) | 0.981 (0.758) | 0.981 (0.758) | 0.981 (0.758) |
| implicit conflict | 0.750 (0.766) | 0.928 (0.767) | 0.976 (0.762) | 0.981 (0.756) | 0.986 (0.750) | 0.986 (0.753) |

Median `disputed` block: 32 tokens.

Extraction against ground truth: precision 0.963, recall 0.963 (11598 statements). The documents that name a question's entities hold a median of 822 tokens; the whole corpus holds 216826.
<!-- results:end -->

What the numbers say, plainly:

- **The prize matters more than the selector.** The relation-biased walk is the largest single gain (compare the
  plain-walk ablation). With it, the knapsack and top-k are within each other's confidence intervals.
- **The blocks cost budget.** With `not_found` and `disputed` reserved out of the budget, GraphDiet's default
  context recovers fewer gold facts than top-k at the smallest budgets; the no-blocks ablation shows the selector
  alone. The blocks are the price of telling the model what is missing or contested.
- **PCST is a trade-off.** The tree constraint helps 2-hop questions and hurts comparisons, whose two entities sit
  far apart in the graph.
- **Negative context works when extraction does.** `not_found` names the missing slot for nearly every
  unanswerable question, but its false-absence rate on answerable questions misses the 2% target: every false
  absence traces to an extraction error. Treating silence as absence misfires far more often.
- **Disputes are mostly already in the context.** At larger budgets the plain selection usually contains both
  conflicting claims; the block's value is labelling them as a conflict, with dates, and surfacing them at small
  budgets.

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
