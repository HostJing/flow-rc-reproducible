# -*- coding: utf-8 -*-
"""Synthetic city generator: large connected low-altitude network.

Motivation (E3 lesson): OSM island graphs either fully connect (no CVaR
regime) or massively disconnect (degenerate CVaR). A synthetic grid-city
with controlled redundancy provides the MISSING 'partially servable'
regime: failures create capacity-limited (not structural) unserved demand.

Structure: hex-like grid of cells (nodes) + candidate corridors along
grid edges + free-flight edges on the same segments (shared airspace).
Demand: gravity model over cell weights (concentrated CBD + scattered).
"""
from __future__ import annotations
import random
import math

import networkx as nx

from two_stage_model import Network, Scenario


def make_synthetic_city(n_side: int = 24, seed: int = 5,
                        ff_cap: float = 1.0, corridor_cap: float = 30.0,
                        n_od: int = 80):
    """n_side x n_side grid -> n_side^2 nodes (24 -> 576 nodes)."""
    rng = random.Random(seed)
    nodes = []
    pos = {}
    for i in range(n_side):
        for j in range(n_side):
            name = f"cell_{i}_{j}"
            nodes.append(name)
            pos[name] = (i, j)
    edges = []
    for i in range(n_side):
        for j in range(n_side):
            if i + 1 < n_side:
                edges.append((f"cell_{i}_{j}", f"cell_{i+1}_{j}"))
                edges.append((f"cell_{i+1}_{j}", f"cell_{i}_{j}"))
            if j + 1 < n_side:
                edges.append((f"cell_{i}_{j}", f"cell_{i}_{j+1}"))
                edges.append((f"cell_{i}_{j+1}", f"cell_{i}_{j}"))
    # P0-5 FIX: grid is now BIDIRECTIONALLY connected (all OD pairs reachable)

    # demand: gravity model, CBD at centre + 3 sub-centres
    centre = (n_side // 2, n_side // 2)
    subcentres = [(n_side // 4, n_side // 4), (3 * n_side // 4, n_side // 4),
                  (n_side // 2, 3 * n_side // 4)]
    weights = {}
    for n in nodes:
        i, j = pos[n]
        w = 0.0
        for (ci, cj) in [centre] + subcentres:
            dist = math.hypot(i - ci, j - cj)
            w += math.exp(-dist / (n_side / 3))
        weights[n] = w
    # sample OD pairs among top-weight nodes
    top = sorted(nodes, key=lambda n: -weights[n])[: n_side * 2]
    od = []
    seen = set()
    tries = 0
    while len(od) < n_od and tries < n_od * 20:
        tries += 1
        o, d = rng.sample(top, 2)
        if (o, d) in seen or o == d:
            continue
        seen.add((o, d))
        q = round(weights[o] * weights[d] / max(weights.values()) * 8 + 1, 1)
        od.append((o, d, q))

    # corridor candidates: edges with high weight product (trunk-like)
    def edge_score(e):
        (u, v) = e
        return weights[u] * weights[v]
    ranked = sorted(edges, key=lambda e: -edge_score(e))
    corridor_set = set(ranked[: max(60, len(od))])

    net = Network(
        nodes=nodes,
        edges=[e for e in edges if e in corridor_set or (e[1], e[0]) in corridor_set],
        free_edges=list(edges),          # shared airspace: FF = full grid
        od=od,
        corridor_cost={e: 1.0 for e in edges if e in corridor_set or (e[1], e[0]) in corridor_set},
        reserve_cost={e: 0.4 for e in edges if e in corridor_set or (e[1], e[0]) in corridor_set},
        capacity={e: corridor_cap for e in edges if e in corridor_set or (e[1], e[0]) in corridor_set},
        free_capacity={e: ff_cap for e in edges},
    )
    net.budget = min(60.0, len(net.edges) * 0.35)
    net.pos = pos
    return net, od


def make_failure_scenarios(net, n_scen: int = 5, failure_rate: float = 0.10,
                           derate_hi: float = 0.5, seed: int = 11):
    """Independent-failure scenarios (baseline for spatial-correlation study)."""
    rng = random.Random(seed)
    all_e = list(net.free_edges)
    scen = [Scenario("nominal", frozenset(), demand_scale=3.0)]
    for i in range(n_scen - 1):
        failed = frozenset(rng.sample(all_e, int(len(all_e) * failure_rate)))
        derate = {e: rng.uniform(0.05, derate_hi) for e in all_e if e not in failed}
        scen.append(Scenario(f"ind{i}", failed, derate, demand_scale=3.0))
    return scen


def make_spatial_failure_scenarios(net, n_scen: int = 5, n_cells: int = 4,
                                   cell_radius: float = 3.0, seed: int = 11,
                                   demand_scale: float = 3.0):
    """Spatially-CORRELATED failures: weather cells hit contiguous regions.

    Each scenario samples n_cells epicentres; all edges whose midpoint
    falls within cell_radius of an epicentre fail together (contiguous
    region, not scattered edges). This is the E4-5 full model.
    """
    import math
    rng = random.Random(seed)
    pos = getattr(net, "pos", None)
    all_e = list(net.free_edges)
    scen = [Scenario("nominal", frozenset(), demand_scale=demand_scale)]
    for i in range(n_scen - 1):
        epicentres = rng.sample(list(pos.keys()) if pos else all_e[:50], n_cells)
        failed = set()
        for e in all_e:
            if pos:
                (ui, uj), (vi, vj) = pos[e[0]], pos[e[1]]
                mid = ((ui + vi) / 2, (uj + vj) / 2)
            else:
                mid = (0, 0)
            for ep in epicentres:
                if pos:
                    d = math.hypot(mid[0] - pos[ep][0], mid[1] - pos[ep][1])
                else:
                    d = 0
                if d <= cell_radius:
                    failed.add(e)
                    break
        derate = {e: rng.uniform(0.1, 0.5) for e in all_e if e not in failed}
        scen.append(Scenario(f"spat{i}", frozenset(failed), derate,
                             demand_scale=demand_scale))
    return scen
