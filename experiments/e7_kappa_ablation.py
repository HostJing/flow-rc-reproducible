# -*- coding: utf-8 -*-
"""P0-05: E7 ablation with kappa_MCF-based greedy scoring.

Scoring per variant:
  eta=0:  score = mean_served (pure expectation)
  eta=5:  score = mean_served + 5 * min(1, kappa_MCF) (risk-aware)
  eta=20: score = mean_served + 20 * min(1, kappa_MCF) (strong risk)

kappa_MCF measures the free-flight fallback margin: lambda < 1 means
FF cannot absorb displaced demand. Corridors that increase kappa_MCF
are more valuable under risk-aware objectives.
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, math, random, time
BB = PROJECT_ROOT
sys.path.insert(0, BB)
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from synthetic_city import make_synthetic_city, make_failure_scenarios
from two_stage_model import Scenario, scenario_subproblem
from kappa_mcf_v3 import kappa_mcf_v3
import networkx as nx, itertools

net, od = make_synthetic_city(n_side=24, ff_cap=0.9)
od_3t = od
od_2t = [(o, d) for (o, d, q) in od]
all_e = set(net.edges) | set(net.free_edges)
r0 = {e: 0.0 for e in net.edges}

# paths (once)
G_u = nx.Graph()
for e in all_e: G_u.add_edge(*e, w=1.0)
paths = {}
for (o, d) in [(o, d) for (o, d, q) in od]:
    try:
        raw = list(itertools.islice(nx.shortest_simple_paths(G_u, o, d), 4))
        oriented = []
        for path in raw:
            or_ = []; valid = True
            for j in range(len(path)-1):
                e = (path[j], path[j+1]); rev = (e[1], e[0])
                if e in all_e: or_.append(e)
                elif rev in all_e: or_.append(rev)
                else: valid = False; break
            if valid and or_: oriented.append(or_)
    except nx.NetworkXNoPath: pass
    paths[(o, d)] = oriented

# scenarios
rng = random.Random(11)
scen = [Scenario("nominal", frozenset(), {}, demand_scale=0.5)]
for i in range(3):
    failed = frozenset(rng.sample(list(all_e), int(len(all_e) * 0.10)))
    derate = {e: rng.uniform(0.05, 0.3) for e in all_e if e not in failed}
    scen.append(Scenario(f"sc{i}", failed, derate, demand_scale=0.5))

def mean_served(y, r, sc_list):
    total = 0
    for sc in sc_list:
        sc2 = Scenario(sc.name, sc.failed_edges, sc.derate, sc.demand_scale)
        out = scenario_subproblem(net, y, r, sc2, od_3t)
        total += out.get("served_share", 0)
    return total / len(sc_list)

def worst_unserved(y, r, sc_list):
    worst = 0
    for sc in sc_list:
        sc2 = Scenario(sc.name, sc.failed_edges, sc.derate, sc.demand_scale)
        out = scenario_subproblem(net, y, r, sc2, od_3t)
        worst = max(worst, out.get("unserved_share", 1))
    return worst

def min_kappa(y, r, sc_list):
    """Minimum kappa_MCF across scenarios (lower = more vulnerable)."""
    ff_caps = {}
    for e in all_e:
        if e in net.edges:
            # corridor active: FF shares the edge but corridor capacity dominates
            ff_caps[e] = max(0.9 - 30.0 * y.get(e, 0), 0.0)
        else:
            ff_caps[e] = 0.9
    lambdas = []
    for sc in sc_list:
        if sc.name == "nominal":
            continue
        r = kappa_mcf_v3(net, od_3t, sc.failed_edges, ff_caps,
                         demand_scale=sc.demand_scale)
        lambdas.append(r["lambda"])
    return min(lambdas) if lambdas else 1.0

def risk_score(y, r, sc_list, eta):
    """Risk-adjusted score: mean_served + eta * min(1, kappa_MCF)."""
    ms = mean_served(y, r, sc_list)
    mk = min_kappa(y, r, sc_list)
    return ms + eta * min(1.0, mk)

print("=== E7: kappa_MCF-based greedy ablation ===", flush=True)
y0 = {e: 0 for e in net.edges}
s0 = mean_served(y0, r0, scen)
k0 = min_kappa(y0, r0, scen)
print(f"  no corridors: served={s0:.4f} | min_kappa={k0:.4f}", flush=True)

results = []
for name, eta in (("A1 eta=0 (expectation)", 0.0),
                  ("A5 eta=5 (risk-aware)", 5.0),
                  ("A9b eta=20 (strong risk)", 20.0)):
    y = {e: 0 for e in net.edges}
    budget = 0.0
    t0 = time.time()
    for step in range(10):
        best_score, best_e = -float("inf"), None
        cands = [e for e in net.edges if not y[e]]
        sample = rng.sample(cands, min(15, len(cands)))
        for e in sample:
            y[e] = 1
            s = risk_score(y, r0, scen, eta)
            y[e] = 0
            if s > best_score: best_score, best_e = s, e
        if best_e is None: break
        y[best_e] = 1
        budget += net.corridor_cost[best_e]
        if budget >= 30.0: break
    ms = mean_served(y, r0, scen)
    mk = min_kappa(y, r0, scen)
    wu = worst_unserved(y, r0, scen)
    n_c = sum(y.values())
    wall = time.time() - t0
    results.append({"variant": name, "eta": eta, "mean_served": round(ms, 4),
                    "min_kappa": round(mk, 4), "worst_unserved": round(wu, 4),
                    "n_corr": n_c, "wall_s": round(wall, 1)})
    print(f"  {name}: served={ms:.4f} kappa={mk:.4f} worst={wu:.4f} | {n_c} corr | {wall:.0f}s", flush=True)

# comparison
print("\n=== 变体对比 ===")
for r in results:
    print(f"  {r['variant']}: served={r['mean_served']} kappa={r['min_kappa']} worst={r['worst_unserved']} corr={r['n_corr']}")

json.dump(results, open("../results/e7_kappa_ablation.json", "w"), indent=1)
print("saved results/e7_kappa_ablation.json")
