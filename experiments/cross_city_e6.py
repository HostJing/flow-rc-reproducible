# -*- coding: utf-8 -*-
"""P1 B+22/B+23: cross-city generalisation (E6, simplified).

For each city: same pipeline (WCC multi-island retention, demand-driven
candidates, calibrated FF capacity), Benders+CVaR with fixed budget, and
the corridor-count -> served-share curve. New York analysed separately
(its WCC 179 + demand concentration was the +800% failure case).
"""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
import random

CITIES = ["almaty_center", "oakland_alameda", "shenzhen_nanshan",
          "new_york", "san_diego", "los_angeles"]

def run_city(city, rounds=12, n_scen=5, budget=30, max_od=42, k_curve=(0, 10, 20, 40)):
    net, od = load_network(city, budget=budget, max_od=max_od)
    if len(od) < 5:
        return {"city": city, "skip": f"only {len(od)} usable OD"}
    net.free_capacity = {e: 1.2 for e in net.free_capacity}
    rng = random.Random(11)
    all_e = list(net.free_edges)
    scen = [Scenario("nominal", frozenset(), demand_scale=3.0)]
    for i in range(n_scen - 1):
        failed = frozenset(rng.sample(all_e, min(int(len(all_e) * 0.15), 400)))
        derate = {e: rng.uniform(0, 0.5) for e in all_e if e not in failed}
        scen.append(Scenario(f"fail{i}", failed, derate, demand_scale=3.0))
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}
    curve = []
    for k in k_curve:
        yk = {e: (1 if i < k else 0) for i, e in enumerate(net.edges)}
        outs = [solve_scenario_lp(net, sp, yk, r0, sc) for sc in scen]
        curve.append({
            "k": k,
            "cost": round(sum(o["cost"] for o in outs), 1),
            "served": round(sum(o["served_share"] for o in outs) / len(outs), 3),
        })
    return {"city": city, "n_od": len(od), "n_cand": len(net.edges),
            "n_ff": len(net.free_edges), "curve": curve}

if __name__ == "__main__":
    out = {}
    for c in CITIES:
        print(f"=== {c} ===", flush=True)
        try:
            r = run_city(c)
            out[c] = r
            if "curve" in r:
                for pt in r["curve"]:
                    print(f"  y={pt['k']:2}: cost {pt['cost']:9.0f} | served {pt['served']:.2f}")
        except Exception as e:
            out[c] = {"error": str(e)[:100]}
            print("  ERR", str(e)[:100])
    p = r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus/results/cross_city_e6.json"
    json.dump(out, open(p, "w"), indent=1)
    print("saved", p)
