# -*- coding: utf-8 -*-
"""P0 cross-validation: brute-force true optimum on 10 small instances.

Uses the corrected scenario_lp_v2.solve_scenario_v2 (CVaR epigraph INSIDE
the LP, shared-airspace capacity model, exact loss-cut duals). For each
instance, enumerate all 2^|E| corridor sets and compute the full
risk-aware objective in closed form. Record the true optimum.
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, math, itertools
import numpy as np

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(PROJECT_ROOT)))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from scenario_lp_v2 import solve_scenario_v2, _shares

ETA = 5.0
ALPHA = 0.9

def make_toy(seed, n_scen=3):
    import random
    rng = random.Random(seed)
    edges = [("A","B"),("B","C"),("A","C"),("C","D"),("B","D"),("A","D")]
    net = type("N", (), {})()
    net.nodes = ["A","B","C","D"]
    net.edges = edges
    net.free_edges = edges
    net.od = [("A","D",8.0),("B","D",6.0),("A","C",5.0)]
    net.corridor_cost = {e: float(1+rng.randint(1,3)) for e in edges}
    net.reserve_cost = {e: 0.4 for e in edges}
    net.capacity = {e: float(5+rng.randint(1,10)) for e in edges}
    net.free_capacity = {e: 1.5 for e in edges}
    net.budget = 8.0
    scen = []
    for i in range(n_scen):
        failed = frozenset(rng.sample(edges, rng.randint(0,2)))
        derate = {e: rng.uniform(0.05,0.4) for e in edges if e not in failed}
        scen.append(type("S", (), {"name": f"s{i}", "failed_edges": failed,
                                    "derate": derate, "demand_scale": 1.0})())
    return net, scen

def _get_paths(net, od_list):
    import networkx as nx
    G_u = nx.Graph()
    for e in set(net.edges) | set(net.free_edges): G_u.add_edge(*e, w=1.0)
    paths = {}
    for (o, d) in od_list:
        try:
            raw = list(itertools.islice(nx.shortest_simple_paths(G_u, o, d), 6))
            oriented = []
            for path in raw:
                or_ = []
                for j in range(len(path)-1):
                    e = (path[j], path[j+1])
                    if e in set(net.edges) | set(net.free_edges): or_.append(e)
                    else: or_.append((e[1], e[0]))
                oriented.append(or_)
            paths[(o, d)] = oriented
        except nx.NetworkXNoPath:
            paths[(o, d)] = []
    return paths

def risk_obj_brute(net, od_2t, scen_list, y, r, paths):
    """Closed-form risk-aware objective for a fixed corridor set."""
    cost1 = sum(net.corridor_cost[e]*v for e, v in y.items()) + \
            sum(net.reserve_cost[e]*v for e, v in r.items())
    losses = []; costs = []
    for sc in scen_list:
        out = solve_scenario_v2(net, {"od_list": od_2t, "demand": {}},
                                y, r, 0.0, sc, ETA, ALPHA, paths_pre=paths)
        if out["status"] != "optimal": return math.inf
        costs.append(out["cost_excl_cvar"])
        losses.append(out["unserved_share"])
    expected = sum(costs) / len(costs)
    srt = sorted(losses, reverse=True)
    k = max(1, int((1 - ALPHA) * len(srt)) + 1)
    tail = sum(srt[:k]) / k
    return cost1 + expected + ETA * tail

if __name__ == "__main__":
    import pathlib
    out_dir = pathlib.Path("../results")
    out_dir.mkdir(exist_ok=True)
    cases = []
    for seed in range(10):
        net, scen = make_toy(seed)
        od_2t = [(o, d) for (o, d, q) in net.od]
        paths = _get_paths(net, od_2t)
        edges = list(net.edges)
        best, best_y = math.inf, None
        for bits in itertools.product([0,1], repeat=len(edges)):
            y = {e: b for e, b in zip(edges, bits)}
            r = {e: 0.0 for e in edges}
            c1 = sum(net.corridor_cost[e]*v for e, v in y.items())
            if c1 > net.budget: continue
            obj = risk_obj_brute(net, od_2t, scen, y, r, paths)
            if obj < best: best, best_y = obj, dict(y)
        cases.append({"seed": seed, "true_opt": round(best, 2)})
        print(f"  seed {seed}: true risk-aware opt = {best:.2f}", flush=True)
    json.dump(cases, open(str(out_dir / "bplus_cross_validation.json"), "w"), indent=1)
    print(f"\n10 cases: true optima archived to results/bplus_cross_validation.json")
