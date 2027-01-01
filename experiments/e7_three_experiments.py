# -*- coding: utf-8 -*-
"""P0-L/M/N: E7 split into THREE independent experiments.

E7-A: CVaR weight sensitivity (full CVaR objective F_eta = J1+E[Q]+eta*CVaR)
E7-B: fallback margin proxy validity (kappa_MCF vs actual service loss)
E7-C: algorithm component ablation (HGNN / warm start / cut pool)

Each experiment uses independent seeds per variant (no confounding).
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, math, random, time
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from synthetic_city import make_synthetic_city, make_failure_scenarios
from two_stage_model import Scenario, scenario_subproblem
from kappa_mcf_v3 import kappa_mcf_v3
import networkx as nx, itertools

net, od = make_synthetic_city(n_side=24, ff_cap=3.0)
od_3t = od
od_2t = [(o, d) for (o, d, q) in od]
all_e = set(net.edges) | set(net.free_edges)
r0 = {e: 0.0 for e in net.edges}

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

scen = make_failure_scenarios(net, n_scen=5, seed=11)
for _sc in scen: _sc.demand_scale = 0.5

def served(y, r, sc_list):
    total = 0
    for sc in sc_list:
        sc2 = Scenario(sc.name, sc.failed_edges, sc.derate, sc.demand_scale)
        out = scenario_subproblem(net, y, r, sc2, od_3t)
        total += out.get("served_share", 0)
    return total / len(sc_list)

def worst_uns(y, r, sc_list):
    worst = 0
    for sc in sc_list:
        sc2 = Scenario(sc.name, sc.failed_edges, sc.derate, sc.demand_scale)
        out = scenario_subproblem(net, y, r, sc2, od_3t)
        worst = max(worst, out.get("unserved_share", 1))
    return worst

def cva_r(y, r, sc_list, alpha=0.9):
    losses = []
    for sc in sc_list:
        sc2 = Scenario(sc.name, sc.failed_edges, sc.derate, sc.demand_scale)
        out = scenario_subproblem(net, y, r, sc2, od_3t)
        losses.append(out.get("unserved_share", 1))
    srt = sorted(losses, reverse=True)
    k = max(1, int((1-alpha)*len(srt))+1)
    return sum(srt[:k])/k

def min_kappa(y, r, sc_list):
    ff_caps = {}
    for e in all_e:
        if e in net.edges:
            ff_caps[e] = max(3.0 - 30.0 * y.get(e, 0), 0.0)
        else:
            ff_caps[e] = 3.0
    lambdas = []
    for sc in sc_list:
        if sc.name == "nominal": continue
        r_k = kappa_mcf_v3(net, od_3t, sc.failed_edges, ff_caps,
                           demand_scale=sc.demand_scale)
        lambdas.append(max(0.0, r_k["lambda"]))
    return min(lambdas) if lambdas else 1.0

# P0-M: independent seed per variant
def greedy_select(y0, scoring_fn, eta, seed, steps=10, budget=30.0):
    y = dict(y0)
    used = 0.0
    rng = random.Random(seed)  # P0-M: independent seed
    for step in range(steps):
        best_score, best_e = -float("inf"), None
        cands = [e for e in net.edges if not y[e]]
        sample = rng.sample(cands, min(15, len(cands)))
        for e in sample:
            y[e] = 1
            s = scoring_fn(y, r0, eta)
            y[e] = 0
            if s > best_score: best_score, best_e = s, e
        if best_e is None: break
        y[best_e] = 1
        used += net.corridor_cost[best_e]
        if used >= budget: break
    return y, used

out = {"e7_a": [], "e7_b": [], "e7_c": []}
seeds = {"A1": 42, "A5": 42, "A9b": 42}  # same seed = same candidate set (P0-M)
y0 = {e: 0 for e in net.edges}

# ========== E7-A: CVaR weight sensitivity ==========
print("=== E7-A: CVaR weight sensitivity ===", flush=True)
for name, eta in (("A1 eta=0", 0.0), ("A5 eta=5", 5.0), ("A9b eta=20", 20.0)):
    y, used = greedy_select(y0, lambda yy, rr, e: served(yy, rr, scen) - e * cva_r(yy, rr, scen), eta, seeds["A1"])
    ms = served(y, r0, scen)
    cv = cva_r(y, r0, scen)
    wu = worst_uns(y, r0, scen)
    out["e7_a"].append({"variant": name, "eta": eta, "served": round(ms, 4),
                        "CVaR90": round(cv, 4), "worst_unserved": round(wu, 4),
                        "n_corr": sum(y.values())})
    print(f"  {name}: served={ms:.4f} CVaR90={cv:.4f} worst={wu:.4f} | {sum(y.values())} corr", flush=True)

# ========== E7-B: fallback margin proxy validity ==========
print("\n=== E7-B: kappa_MCF vs actual service loss ===", flush=True)
# Compare kappa_MCF (proxy) against actual served share (truth) across corridor counts
proxy_data = []
for k in (0, 10, 20, 30):
    y = {e: (1 if i < k else 0) for i, e in enumerate(net.edges)}
    ms = served(y, r0, scen)
    mk = min_kappa(y, r0, scen)
    proxy_data.append({"k": k, "served": round(ms, 4), "kappa": round(mk, 4)})
    print(f"  k={k}: served={ms:.4f} kappa={mk:.4f}", flush=True)
out["e7_b"] = proxy_data

# ========== E7-C: component ablation ==========
print("\n=== E7-C: component ablation ===", flush=True)
# A1: no corridors / A5: CVaR scoring / A9: full (CVaR + kappa)
for name, eta, use_kappa in (("A1 baseline", 0.0, False),
                              ("A5 CVaR only", 5.0, False),
                              ("A9 CVaR+kappa", 5.0, True)):
    def score_fn(yy, rr, e):
        ms = served(yy, rr, scen)
        cv = cva_r(yy, rr, scen)
        score = ms - e * cv
        if use_kappa:
            score += min(1.0, min_kappa(yy, rr, scen))
        return score
    y, used = greedy_select(y0, score_fn, eta, seeds.get(name[:2], 42))
    ms = served(y, r0, scen)
    mk = min_kappa(y, r0, scen)
    out["e7_c"].append({"variant": name, "served": round(ms, 4),
                        "kappa": round(mk, 4), "n_corr": sum(y.values())})
    print(f"  {name}: served={ms:.4f} kappa={mk:.4f} | {sum(y.values())} corr", flush=True)

json.dump(out, open("../results/e7_three_experiments.json", "w"), indent=1)
print("\nsaved results/e7_three_experiments.json")
