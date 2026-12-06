"""Four ways to choose facts under a token budget. None of them ever exceeds the budget.

* ``topk``           highest prize first (baseline)
* ``ppr_threshold``  PageRank mass above a threshold, highest first (baseline)
* ``knapsack``       greedy by prize per token with a connectivity bonus, then 2-opt style swaps
* ``pcst``           approximate prize-collecting Steiner tree, Goemans-Williamson style, pruned to budget
                     (the formulation of G-Retriever, NeurIPS 2024, re-implemented with a strict budget)

The budget is checked on per-fact costs, which upper-bound the grouped YAML (see ``serialize``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from graphdiet.graph import KnowledgeGraph
from graphdiet.score import Problem

POOL = 400
PCST_POOL = 120
#: knapsack: prize bonus for facts that touch the question entities or the facts already chosen
CONNECTIVITY_BONUS = 0.5
#: ppr_threshold keeps facts whose PageRank is at least this share of the best fact's
PPR_THRESHOLD = 0.005
#: pcst: tokens one unit of (max-normalised) prize is worth, per token of budget
PCST_LAMBDA = 0.25
#: pcst: prize of a question entity, in units of the best fact's prize
PCST_SEED_WEIGHT = 1.0
#: pcst: join two question entities' trees only if the joining path costs at most this share of the budget
PCST_JOIN_SHARE = 0.5

METHODS = ("topk", "ppr_threshold", "knapsack", "pcst")


def total_cost(p: Problem, ids: Sequence[int]) -> int:
    return int(sum(int(p.cost[i]) for i in ids))


def total_prize(p: Problem, ids: Sequence[int]) -> float:
    return float(sum(float(p.prize[i]) for i in ids))


def _fill(order: Sequence[int], p: Problem, budget: int, chosen: list[int] | None = None) -> list[int]:
    out = list(chosen or [])
    taken = set(out)
    used = total_cost(p, out)
    for i in order:
        c = int(p.cost[i])
        if i not in taken and used + c <= budget:
            out.append(i)
            taken.add(i)
            used += c
    return out


# ------------------------------------------------------------------------------------------ baselines


def topk(p: Problem, kg: KnowledgeGraph, budget: int) -> list[int]:
    return _fill(p.pool(POOL), p, budget)


def ppr_threshold(p: Problem, kg: KnowledgeGraph, budget: int) -> list[int]:
    if p.ppr.size == 0 or float(np.max(p.ppr)) <= 0:
        return []
    keep = np.flatnonzero(p.ppr >= PPR_THRESHOLD * float(np.max(p.ppr)))
    order = keep[np.lexsort((keep, -p.ppr[keep]))]
    return _fill([int(i) for i in order], p, budget)


# ------------------------------------------------------------------------------------------ knapsack


def _swap_improve(p: Problem, pool: Sequence[int], chosen: list[int], budget: int) -> list[int]:
    """2-opt style: replace one chosen fact by one outside fact when that raises total prize."""
    sel = list(chosen)
    for _ in range(3):
        improved = False
        used = total_cost(p, sel)
        chosen_set = set(sel)
        outside = [i for i in pool if i not in chosen_set]  # pool is sorted by prize, best first
        for a in sorted(sel, key=lambda i: (float(p.prize[i]) / int(p.cost[i]), i)):
            for b in outside:
                if float(p.prize[b]) <= float(p.prize[a]) + 1e-12:
                    break
                if used - int(p.cost[a]) + int(p.cost[b]) <= budget:
                    sel[sel.index(a)] = b
                    used += int(p.cost[b]) - int(p.cost[a])
                    outside.remove(b)
                    improved = True
                    break
        sel = _fill(pool, p, budget, sel)
        if not improved:
            break
    return sel


def _greedy_connected(p: Problem, kg: KnowledgeGraph, pool: Sequence[int], budget: int) -> list[int]:
    if not pool:
        return []
    ids = np.asarray(pool, dtype=np.int64)
    prize = p.prize[ids].astype(np.float64)
    cost = p.cost[ids].astype(np.float64)
    ends = [(kg.facts[i].subj, kg.facts[i].obj) for i in pool]
    touched = set(p.seeds)
    near = np.asarray([a in touched or b in touched for a, b in ends])
    by_entity: dict[str, list[int]] = defaultdict(list)
    for k, (a, b) in enumerate(ends):
        by_entity[a].append(k)
        by_entity[b].append(k)
    free = np.ones(len(pool), dtype=bool)
    used = 0.0
    out: list[int] = []
    while True:
        fits = free & (cost <= budget - used)
        if not fits.any():
            break
        ratio = np.where(fits, prize * (1.0 + CONNECTIVITY_BONUS * near) / cost, -1.0)
        k = int(np.argmax(ratio))
        if ratio[k] <= 0:
            break
        free[k] = False
        used += cost[k]
        out.append(int(ids[k]))
        for ent in ends[k]:
            if ent not in touched:
                touched.add(ent)
                near[by_entity[ent]] = True
    return out


def knapsack(p: Problem, kg: KnowledgeGraph, budget: int) -> list[int]:
    """Best of (connectivity-aware greedy) and (top-k), each improved by swaps; never below top-k."""
    pool = p.pool(POOL)
    greedy = _swap_improve(p, pool, _greedy_connected(p, kg, pool, budget), budget)
    base = _swap_improve(p, pool, topk(p, kg, budget), budget)
    return greedy if total_prize(p, greedy) >= total_prize(p, base) - 1e-12 else base


# ------------------------------------------------------------------------------------------ PCST


def _gw_forest(prize: list[float], edges: list[tuple[int, int, float]]) -> list[int]:
    """Goemans-Williamson moat growing. Returns the indices of edges that went tight (the forest).

    Every cluster with prize left grows a moat at unit rate; an edge goes tight when the moats around its
    two ends add up to its cost, merging their clusters. A cluster stops growing once its moats have used
    up its prize.
    """
    n, m = len(prize), len(edges)
    if m == 0:
        return []
    eu = np.fromiter((e[0] for e in edges), dtype=np.int64, count=m)
    ev = np.fromiter((e[1] for e in edges), dtype=np.int64, count=m)
    ec = np.fromiter((e[2] for e in edges), dtype=np.float64, count=m)
    comp = np.arange(n)
    active = np.zeros(2 * n, dtype=bool)
    remaining = np.zeros(2 * n)
    remaining[:n] = prize
    active[:n] = remaining[:n] > 0
    load = np.zeros(n)
    forest: list[int] = []
    next_id = n
    inf = np.inf
    while True:
        cu, cv = comp[eu], comp[ev]
        rate = active[cu].astype(np.float64) + active[cv]
        ok = (cu != cv) & (rate > 0)
        t = np.full(m, inf)
        t[ok] = (ec[ok] - load[eu[ok]] - load[ev[ok]]) / rate[ok]
        e_best = int(np.argmin(t))
        t_edge = float(t[e_best])
        live = np.flatnonzero(active[:next_id])
        t_cluster, c_best = inf, -1
        if live.size:
            k = int(np.argmin(remaining[live]))
            t_cluster, c_best = float(remaining[live[k]]), int(live[k])
        if t_edge == inf and t_cluster == inf:
            break
        dt = max(min(t_edge, t_cluster), 0.0)
        if dt > 0:
            remaining[live] -= dt
            load += dt * active[comp]
        if t_cluster < t_edge:
            active[c_best] = False
            continue
        a, b = int(cu[e_best]), int(cv[e_best])
        forest.append(e_best)
        comp[(comp == a) | (comp == b)] = next_id
        remaining[next_id] = remaining[a] + remaining[b]
        active[next_id] = remaining[next_id] > 0
        active[a] = active[b] = False
        next_id += 1
        if next_id >= 2 * n:  # every node merged into one cluster
            break
    return forest


def _strong_prune(root: int, adj: dict[int, list[tuple[int, float]]], prize: list[float]) -> set[int]:
    """Keep the subtrees of ``root`` whose prize outweighs the cost of the edge reaching them."""
    order: list[int] = []
    parent: dict[int, tuple[int, float]] = {root: (-1, 0.0)}
    stack = [root]
    while stack:
        v = stack.pop()
        order.append(v)
        for w, c in adj.get(v, []):
            if w not in parent:
                parent[w] = (v, c)
                stack.append(w)
    worth = {v: prize[v] for v in order}
    keep_child: dict[int, bool] = {}
    for v in reversed(order):
        par, c = parent[v]
        if par < 0:
            continue
        gain = worth[v] - c
        keep_child[v] = gain > 0
        if gain > 0:
            worth[par] += gain
    kept = {root}
    for v in order:
        par, _ = parent[v]
        if par >= 0 and par in kept and keep_child[v]:
            kept.add(v)
    return kept


def _ends(kg: KnowledgeGraph, i: int) -> tuple[str, ...]:
    f = kg.facts[i]
    return (f.subj,) if f.subj == f.obj else (f.subj, f.obj)


def components(kg: KnowledgeGraph, ids: Sequence[int]) -> list[list[int]]:
    """Groups of chosen facts that are linked through shared entities."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in ids:
        a, *rest = _ends(kg, i)
        for b in rest:
            parent[find(a)] = find(b)
    groups: dict[str, list[int]] = defaultdict(list)
    for i in ids:
        groups[find(_ends(kg, i)[0])].append(i)
    return list(groups.values())


def is_connected(kg: KnowledgeGraph, ids: Sequence[int]) -> bool:
    """True when the chosen facts form one connected piece (facts link through shared entities)."""
    return len(components(kg, ids)) <= 1


def _cheapest_path(kg: KnowledgeGraph, p: Problem, a: str, b: str, limit: int) -> list[int] | None:
    """Facts on the cheapest (in tokens) path from entity ``a`` to entity ``b``, if it costs <= ``limit``."""
    import heapq

    dist = {a: 0}
    back: dict[str, tuple[str, int]] = {}
    heap = [(0, a)]
    while heap:
        d, e = heapq.heappop(heap)
        if e == b:
            path = []
            while e != a:
                e, fid = back[e]
                path.append(fid)
            return path
        if d > dist.get(e, limit + 1):
            continue
        for fid in kg.by_entity.get(e, []):
            nd = d + int(p.cost[fid])
            if nd > limit:
                continue
            for nxt in _ends(kg, fid):
                if nd < dist.get(nxt, limit + 1):
                    dist[nxt] = nd
                    back[nxt] = (e, fid)
                    heapq.heappush(heap, (nd, nxt))
    return None


def _best_component(kg: KnowledgeGraph, p: Problem, ids: Sequence[int]) -> list[int]:
    comps = components(kg, ids)
    if len(comps) <= 1:
        return list(ids)
    return max(comps, key=lambda c: (total_prize(p, c), -min(c)))


def _prune_to_budget(
    kg: KnowledgeGraph, p: Problem, ids: Sequence[int], budget: int, seeds: set[str], protected: set[int]
) -> list[int]:
    """Drop pendant facts with the lowest prize per token until the selection fits the budget.

    A pendant fact hangs off an entity nothing else uses (and that is not a question entity), so removing it
    never splits what is left.
    """
    sel = set(ids)
    degree: dict[str, int] = defaultdict(int)
    for i in sel:
        for e in _ends(kg, i):
            degree[e] += 1

    def ratio(i: int) -> tuple[float, int]:
        return (float(p.prize[i]) / int(p.cost[i]), i)

    while sel and total_cost(p, sorted(sel)) > budget:
        pendant = [
            i
            for i in sel
            if i not in protected and any(degree[e] == 1 and e not in seeds for e in _ends(kg, i))
        ]
        cut = min(pendant or [i for i in sel if i not in protected] or list(sel), key=ratio)
        sel.discard(cut)
        for e in _ends(kg, cut):
            degree[e] -= 1
        if not pendant:
            sel = set(_best_component(kg, p, sorted(sel)))
            degree = defaultdict(int)
            for i in sel:
                for e in _ends(kg, i):
                    degree[e] += 1
    return sorted(sel)


def pcst(p: Problem, kg: KnowledgeGraph, budget: int, lam: float | None = None) -> list[int]:
    lam = PCST_LAMBDA * budget if lam is None else lam
    pool = p.pool(PCST_POOL)
    if not pool:
        return []
    # nodes: entities first, then facts; each fact joins its entities with edges of half its cost
    ent_ids: dict[str, int] = {}
    for i in pool:
        for e in _ends(kg, i):
            ent_ids.setdefault(e, len(ent_ids))
    n_e = len(ent_ids)
    node_prize = [lam * PCST_SEED_WEIGHT if e in p.seeds else 0.0 for e in ent_ids]
    node_prize += [lam * float(p.prize[i]) for i in pool]
    edges: list[tuple[int, int, float]] = []
    for k, i in enumerate(pool):
        half = int(p.cost[i]) / 2.0
        for e in _ends(kg, i):
            edges.append((ent_ids[e], n_e + k, half))
    forest = _gw_forest(node_prize, edges)
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for idx in forest:
        u, v, c = edges[idx]
        adj[u].append((v, c))
        adj[v].append((u, c))
    seeds_here = [ent_ids[s] for s in p.seeds if s in ent_ids]
    kept: set[int] = set()
    for root in seeds_here or [n_e]:  # one tree per question entity, joined below when possible
        if root not in kept:
            kept |= _strong_prune(root, adj, node_prize)
    chosen = [pool[v - n_e] for v in sorted(kept) if v >= n_e]
    seeds = set(p.seeds)
    protected: set[int] = set()
    linked = len(p.seeds) >= 2 and kg.connected(p.seeds[0], p.seeds[1])
    if linked and len(components(kg, chosen)) > 1:
        path = _cheapest_path(kg, p, p.seeds[0], p.seeds[1], int(PCST_JOIN_SHARE * budget))
        if path is None:
            chosen = _best_component(kg, p, chosen)
        else:
            protected = set(path)
            chosen = sorted(set(chosen) | protected)
    chosen = _prune_to_budget(kg, p, chosen, budget, seeds, protected)
    if linked or len(p.seeds) < 2:
        chosen = _best_component(kg, p, chosen)
    return _fill_connected(chosen, p, kg, budget)


def _fill_connected(chosen: list[int], p: Problem, kg: KnowledgeGraph, budget: int) -> list[int]:
    """Spend leftover budget on the best facts that touch the selection, keeping it in one piece.

    Greedy by prize per token over a lazy max-heap: a fact that does not fit now never fits later.
    """
    import heapq

    out = list(chosen)
    used = total_cost(p, out)
    taken = set(out)
    seen_entities: set[str] = set()
    heap: list[tuple[float, int]] = []

    def expand(entities: set[str]) -> None:
        for e in entities - seen_entities:
            seen_entities.add(e)
            for j in kg.by_entity.get(e, []):
                if j not in taken and p.prize[j] > 0:
                    heapq.heappush(heap, (-float(p.prize[j]) / int(p.cost[j]), j))

    expand({e for i in out for e in _ends(kg, i)} or set(p.seeds[:1]))
    while heap:
        _, j = heapq.heappop(heap)
        if j in taken or used + int(p.cost[j]) > budget:
            continue
        out.append(j)
        taken.add(j)
        used += int(p.cost[j])
        expand(set(_ends(kg, j)))
    return out


SELECTORS: dict[str, Callable[[Problem, KnowledgeGraph, int], list[int]]] = {
    "topk": topk,
    "ppr_threshold": ppr_threshold,
    "knapsack": knapsack,
    "pcst": pcst,
}


def select(method: str, p: Problem, kg: KnowledgeGraph, budget: int) -> list[int]:
    if method not in SELECTORS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    if budget <= 0:
        return []
    ids = SELECTORS[method](p, kg, budget)
    assert total_cost(p, ids) <= budget, (method, budget)
    return ids
