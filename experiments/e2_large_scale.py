# -*- coding: utf-8 -*-
"""P1 E2-large: warm-start value on the LARGE island (san_diego WCC 377).

Hypothesis (R1 scale argument): as the master slows with accumulated cuts,
the GNN warm start shifts the incumbent curve left (better objective at
equal wall-clock).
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
net, od = load_network(CITY, budget=60, max_od=60, n_cand=160)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
scen = make_scenarios(net, n_scen=5, seed=11)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}
print(f"{CITY}: OD {len(od)} | 候选 {len(net.edges)} | FF {len(net.free_edges)}")

# warm start training (greedy labels on this city)
rmb.net = net; rmb.scen_list = scen
sets = []
for lam in (0.0, 0.25, 0.5, 1.0):
    y, loss, _ = rmb.greedy_resilient(net, od, scen, 15, lam)
    sets.append(y)
meta = train_edge_classifier(net, od, scen, sets, epochs=30)
warm, _ = predict_warm_start(net, od, meta, k=12)
print("warm start:", sum(warm.values()), "edges")

def benders_timed(warm_y, budget_s=60.0):
    cuts, loss_cuts = [], []
    t0 = time.time()
    inc = float("inf"); hist = []
    it = 0
    last_uns = {}
    while time.time() - t0 < budget_s and it < 40:
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=5.0, alpha=0.9)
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
            out = solve_scenario_lp(net, sp, y, r, sc)
            last_uns[si] = out.get("unserved_share", 0.0)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        it += 1
    return hist

print("cold 60s ...", flush=True)
cold = benders_timed(None, 60.0)
print("warm 60s ...", flush=True)
warmh = benders_timed(warm, 60.0)

def at(hist, t):
    best = float("inf")
    for h in hist:
        if h["t"] <= t and h["inc"] < best: best = h["inc"]
    return best if best < float("inf") else None

print("\n=== E2-large：等预算下 incumbent（越低越好）===")
rows = []
for t in (5, 15, 30, 60):
    c, w = at(cold, t), at(warmh, t)
    better = "warm wins" if (w is not None and c is not None and w < c) else ("cold" if c is not None else "")
    rows.append({"t": t, "cold": c, "warm": w})
    print(f"  t={t:2}s: cold {c if c is not None else '—'} | warm {w if w is not None else '—'}  {better}")
json.dump({"city": CITY, "cold": cold, "warm": warmh, "matrix": rows},
          open("results/e2_large_scale.json", "w"), indent=1)
print("saved results/e2_large_scale.json")
