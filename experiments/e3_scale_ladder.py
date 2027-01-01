# -*- coding: utf-8 -*-
"""P1 E3: scale ladder -- does the master slow down as instances grow?
(R1 scale argument prerequisite: learning value can only appear when the
exact master becomes the bottleneck.)

Ladder: san_diego largest WCC (377 nodes), candidate set {40, 80, 160, 320},
measure master solve time per round + scenario LP time per round.
"""
import sys, time, json
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
import random

rows = []
for n_cand in (40, 80, 160, 320):
    net, od = load_network("san_diego", budget=60, max_od=60, n_cand=n_cand)
    net.free_capacity = {e: 1.2 for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=5, seed=11)
    for sc in scen: sc.demand_scale = 3.0
    sp = build_subproblem(net, od)
    # master timing (empty cuts first round)
    t0 = time.time()
    res, edges, n_y, n_r, n_theta, iz = solve_master([], [], net, scen)
    t_master = time.time() - t0
    # LP timing
    y0 = {e: 0 for e in net.edges}
    t0 = time.time()
    for sc in scen[:2]:
        solve_scenario_lp(net, sp, y0, {e: 0.0 for e in net.edges}, sc)
    t_lp = (time.time() - t0) / 2
    rows.append({"n_cand": n_cand, "n_od": len(od), "nodes": len(net.nodes),
                 "master_s": round(t_master, 3), "lp_s": round(t_lp, 3)})
    print(f"候选 {n_cand:3}: master {t_master:6.2f}s | 场景 LP {t_lp:.3f}s | OD {len(od)}", flush=True)

json.dump(rows, open("results/e3_scale_ladder.json", "w"), indent=1)
print("saved results/e3_scale_ladder.json")
