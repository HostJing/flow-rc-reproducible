# -*- coding: utf-8 -*-
"""E7 core ablation on synthetic city (576 nodes, FF 0.9, demand 0.5x).
Three variants: A1 (eta=0), A5 (eta=5), A9 (eta=5 + warm start).
Uses greedy forward selection (fast, no MILP master needed for ablation)."""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, math, random, time
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from synthetic_city import make_synthetic_city, make_failure_scenarios, make_spatial_failure_scenarios
from two_stage_model import Scenario, scenario_subproblem
import networkx as nx, itertools

net, od = make_synthetic_city(n_side=24, ff_cap=0.9)
od_3t = od
od_2t = [(o, d) for (o, d, q) in od]
all_e = set(net.edges) | set(net.free_edges)

# path enumeration (once)
G_u = nx.Graph()
for e in all_e: G_u.add_edge(*e, w=1.0)
paths = {}
for (o, d, q) in od:
    try:
        raw = list(itertools.islice(nx.shortest_simple_paths(G_u, o, d), 6))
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

sp_demand = {(o, d): q for (o, d, q) in od}
sp_data = {"od_list": od_2t, "demand": sp_demand, "paths": paths, "all_e": all_e}
r0 = {e: 0.0 for e in net.edges}

# scenarios: 5 independent failures
rng = random.Random(11)
all_e_list = list(all_e)
scen = [Scenario("nominal", frozenset(), {}, demand_scale=0.5)]
for i in range(4):
    failed = frozenset(rng.sample(all_e_list, int(len(all_e_list) * 0.10)))
    derate = {e: rng.uniform(0.05, 0.3) for e in all_e_list if e not in failed}
    scen.append(Scenario(f"sc{i}", failed, derate, demand_scale=0.5))

def served_share(y, r, sc_list):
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

print("=== E7 core ablation on synthetic city ===", flush=True)
print(f"no corridors: served={served_share(y0:= {e:0 for e in net.edges}, r0, scen):.4f}", flush=True)

# greedy forward selection with different eta weights
results = []
for name, eta in (("A1 eta=0 (expectation only)", 0.0),
                  ("A5 CVaR eta=5", 5.0),
                  ("A9b CVaR eta=20", 20.0)):
    y = {e: 0 for e in net.edges}
    r = {e: 0.0 for e in net.edges}
    budget_used = 0.0
    selected = []
    for step in range(15):
        best_s, best_e = -float("inf"), None
        worst_unserved_total = 0
        for e in list(net.edges)[:60]:
            if y[e]: continue
            y[e] = 1
            s = served_share(y, r, scen)
            # P0-05: risk-adjusted scoring with eta * worst_unserved penalty
            w = 0
            for sc_w in scen:
                sc2 = Scenario(sc_w.name, sc_w.failed_edges, sc_w.derate, sc_w.demand_scale)
                out_w = scenario_subproblem(net, y, r, sc2, od_3t)
                w = max(w, out_w.get("unserved_share", 1))
            score = s - eta * w * 0.1  # scaled penalty
            y[e] = 0
            if score > best_s: best_s, best_e = score, e
        if best_e is None: break
        y[best_e] = 1
        budget_used += net.corridor_cost[best_e]
        selected.append(best_e)
        if budget_used >= 30.0: break
    s_final = served_share(y, r, scen)
    results.append({"variant": name, "eta": eta, "served": round(s_final, 4),
                    "n_corr": sum(y.values()), "budget_used": round(budget_used, 1)})
    print(f"  {name}: served={s_final:.4f} | {sum(y.values())} corridors | budget={budget_used:.1f}", flush=True)

json.dump({"no_corridors": round(served_share({e:0 for e in net.edges}, r0, scen), 4),
           "results": results}, open("../results/e7_core_ablation.json", "w"), indent=1)
print("saved results/e7_core_ablation.json")
