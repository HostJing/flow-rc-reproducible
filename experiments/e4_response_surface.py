# -*- coding: utf-8 -*-
"""P1 E4: resilience failure-mechanism response surface (R3 final answer).

Grid: FF capacity multiplier {inf, 2.0, 1.2, 0.8, 0.5} x corridor count
{0, 10, 20, 40}. Measures served share under 5 disruption scenarios at
3x demand. Expected: with unlimited FF the curve is flat (Proposition 1);
as FF tightens the curve steepens (Propositions 2-3).
"""
import sys, json
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
import random

net, od = load_network("almaty_center", budget=30, max_od=42)
scen = [Scenario("nominal", frozenset(), demand_scale=3.0)]
rng = random.Random(11)
all_e = list(net.free_edges)
for i in range(4):
    failed = frozenset(rng.sample(all_e, 50))
    derate = {e: rng.uniform(0, 0.5) for e in all_e if e not in failed}
    scen.append(Scenario(f"fail{i}", failed, derate, demand_scale=3.0))
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}

FF_MULTS = [("inf", None), ("2.0x", 2.0), ("1.2x", 1.2), ("0.8x", 0.8), ("0.5x", 0.5)]
KS = [0, 10, 20, 40]
grid = {}
for name, mult in FF_MULTS:
    if mult is not None:
        net.free_capacity = {e: 6.0 * mult for e in net.free_capacity}
    else:
        net.free_capacity = {e: 10**6 for e in net.free_capacity}
    sp = build_subproblem(net, od)      # rebuild: base_caps freeze FF capacity
    row = []
    for k in KS:
        yk = {e: (1 if i < k else 0) for i, e in enumerate(net.edges)}
        outs = [solve_scenario_lp(net, sp, yk, r0, sc) for sc in scen]
        served = sum(o["served_share"] for o in outs) / len(outs)
        cost = sum(o["cost"] for o in outs)
        row.append({"k": k, "served": round(served, 3), "cost": round(cost, 1)})
    grid[name] = row
    print(f"FF={name:5}: " + " | ".join(f"y={r['k']}:{r['served']:.2f}" for r in row), flush=True)

out = {"city": "almaty_center", "demand_scale": 3.0, "n_scen": 5, "grid": grid}
json.dump(out, open("results/e4_response_surface.json", "w"), indent=1)
print("saved results/e4_response_surface.json")
