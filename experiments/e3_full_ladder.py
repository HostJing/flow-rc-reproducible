# -*- coding: utf-8 -*-
"""P1 E3 full ladder: candidates {160, 320, 640} on san_diego big island.

For each rung: (a) master-time growth over 20 Benders rounds (cold),
(b) warm vs cold incumbent at equal wall-clock (60s). The learning value
hypothesis: warm advantage grows with ladder rung.
"""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
from warm_start_gnn import train_edge_classifier, predict_warm_start
import resilient_milp_baseline as rmb
import random

CITY = "san_diego"
out = {}
for n_cand in (160, 320, 640):
    print(f"\n=== rung n_cand={n_cand} ===", flush=True)
    net, od = load_network(CITY, budget=60, max_od=60, n_cand=n_cand)
    if len(od) < 8:
        out[n_cand] = {"skip": f"only {len(od)} OD"}
        continue
    net.free_capacity = {e: 1.2 for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=5, seed=11)
    for sc in scen: sc.demand_scale = 3.0
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}

    # warm start (labels from greedy on this rung)
    rmb.net = net; rmb.scen_list = scen
    sets = []
    for lam in (0.0, 0.5, 1.0):
        y, loss, _ = rmb.greedy_resilient(net, od, scen, 12, lam)
        sets.append(y)
    meta = train_edge_classifier(net, od, scen, sets, epochs=25)
    warm, _ = predict_warm_start(net, od, meta, k=12)

    def benders_timed(warm_y, budget_s=45.0):
        cuts, loss_cuts = [], []
        t0 = time.time(); inc = float("inf"); hist = []
        last_uns = {}; master_times = []
        it = 0
        while time.time() - t0 < budget_s and it < 30:
            t_m = time.time()
            res, edges, n_y, n_r, n_theta, iz = solve_master(
                cuts, loss_cuts, net, scen, eta=5.0, alpha=0.9)
            master_times.append(round(time.time() - t_m, 3))
            if not res.success: break
            x = res.x
            y = {e: int(round(x[i])) for i, e in enumerate(edges)}
            r = {e: x[n_y + i] for i, e in enumerate(edges)}
            sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
            total = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
            if total < inc: inc = total
            hist.append({"t": round(time.time() - t0, 2), "inc": round(inc, 1)})
            order = sorted(range(len(scen)), key=lambda si: -last_uns.get(si, 0.0))
            for si in order:
                sc = scen[si]
                oo = solve_scenario_lp(net, sp, y, r, sc)
                last_uns[si] = oo.get("unserved_share", 0.0)
                if oo["success"] and oo.get("cut_const") is not None:
                    theta_cur = x[n_y + n_r + si]
                    cv = oo["cut_const"] + sum(v*y.get(ce,0) for ce,v in oo["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in oo["cut_slope_r"].items())
                    if cv > theta_cur + 1e-6:
                        cuts.append((si, oo["cut_const"], oo["cut_slope_y"], oo["cut_slope_r"]))
            it += 1
        return hist, master_times

    print("cold 45s ...", flush=True)
    cold, mt_cold = benders_timed(None, 45.0)
    print("warm 45s ...", flush=True)
    warmh, mt_warm = benders_timed(warm, 45.0)

    def at(hist, t):
        best = float("inf")
        for h in hist:
            if h["t"] <= t and h["inc"] < best: best = h["inc"]
        return best if best < float("inf") else None

    matrix = []
    for t in (5, 15, 30, 45):
        c, w = at(cold, t), at(warmh, t)
        matrix.append({"t": t, "cold": c, "warm": w})
        print(f"  t={t:2}s: cold {c} | warm {w}", flush=True)
    out[n_cand] = {"n_od": len(od), "matrix": matrix,
                   "master_growth_cold": {"first": mt_cold[0], "last": mt_cold[-1]},
                   "warm_wins": sum(1 for m in matrix if m["warm"] is not None and m["cold"] is not None and m["warm"] < m["cold"])}
json.dump(out, open("results/e3_full_ladder.json", "w"), indent=1)
print("\nsaved results/e3_full_ladder.json")
