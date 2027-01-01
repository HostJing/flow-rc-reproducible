# -*- coding: utf-8 -*-
"""A1: synthetic-city E-matrix. E4 response surface + CVaR ablation
on the 576-node synthetic city (the 'partially servable' regime)."""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from synthetic_city import make_synthetic_city, make_failure_scenarios
from two_stage_model import Scenario
import random

net, od = make_synthetic_city(n_side=24, ff_cap=3.0)
train_ind = make_failure_scenarios(net, n_scen=5, seed=11)
for _sc in train_ind: _sc.demand_scale = 0.5
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}
print(f"合成城市: {len(net.nodes)} 节点 | {len(net.edges)} 候选 | {len(od)} OD")

# ---- E4 surface: FF mult x corridors (served share) ----
FF_MULTS = [("inf", None), ("1.0x", 1.0), ("0.6x", 0.6), ("0.3x", 0.3)]
KS = [0, 10, 20, 40]
grid = {}
for name, mult in FF_MULTS:
    if mult is None:
        net.free_capacity = {e: 10**6 for e in net.free_edges}
        # infinite-FF regime: corridors UPGRADE capacity (structured > FF),
        # otherwise activating them only consumes the (infinite) FF layer
        # and served share would drop with y -- the opposite of physics
        for e in net.capacity:
            net.capacity[e] = 60.0
    else:
        net.free_capacity = {e: 3.0 * mult for e in net.free_edges}
    sp = build_subproblem(net, od)
    row = []
    for k in KS:
        yk = {e: (1 if i < k else 0) for i, e in enumerate(net.edges)}
        outs = [solve_scenario_lp(net, sp, yk, r0, sc) for sc in train_ind]
        served = sum(o["served_share"] for o in outs) / len(outs)
        row.append({"k": k, "served": round(served, 3)})
    grid[name] = row
    print(f"FF={name:5}: " + " | ".join(f"y={r['k']}:{r['served']:.2f}" for r in row), flush=True)
json.dump({"grid": grid}, open("results/a1_synthetic_e4.json", "w"), indent=1)
print("saved results/a1_synthetic_e4.json")
