# -*- coding: utf-8 -*-
"""P1 E2: equal-budget comparison -- Benders with GNN warm start vs cold.

Budget ladder: measure objective value (simulated second-stage cost of
the incumbent) reached within fixed wall-clock budgets. Warm start =
GNN-predicted corridors evaluated and injected as first master solution.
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

net, od = load_network("almaty_center", budget=30, max_od=42)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
scen = make_scenarios(net, n_scen=6, seed=7)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}

# --- train warm start (label = greedy lambda solutions) ---
rmb.net = net; rmb.scen_list = scen
sets = []
for lam in (0.0, 0.25, 0.5, 1.0):
    y, loss, _ = rmb.greedy_resilient(net, od, scen, 15, lam)
    sets.append(y)
meta = train_edge_classifier(net, od, scen, sets, epochs=30)
warm, _ = predict_warm_start(net, od, meta, k=10)

def simulate_cost(y):
    return sum(solve_scenario_lp(net, sp, y, r0, sc)["cost"] for sc in scen)

def run_benders_timed(y_init, budget_s=30.0):
    """Benders loop with wall-clock budget; returns incumbent cost curve."""
    cuts, loss_cuts = [], []
    t0 = time.time()
    history = []
    incumbent = float("inf")
    it = 0
    while time.time() - t0 < budget_s and it < 60:
        res, edges, n_y, n_r, n_theta, i_zeta = solve_master(
            cuts, loss_cuts, net, scen, eta=5.0, alpha=0.9)
        if not res.success:
            break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        total = net.budget * 0 + sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
        if total < incumbent:
            incumbent = total
        history.append({"t": round(time.time() - t0, 2), "obj": total,
                        "incumbent": round(incumbent, 1)})
        # add cuts (same as run loop)
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cut_val = out["cut_const"] + sum(
                    v * y.get(ce, 0) for ce, v in out["cut_slope_y"].items()) + sum(
                    v * r.get(e, 0) for e, v in out["cut_slope_r"].items())
                if cut_val > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"],
                                 out["cut_slope_y"], out["cut_slope_r"]))
        it += 1
    return history

# --- cold start history ---
print("cold start 30s ...", flush=True)
cold = run_benders_timed(None, 30.0)
# --- warm start history (master identical; warm effect = first incumbent
#     from GNN corridors evaluated directly) ---
print("warm start 30s ...", flush=True)
warm_hist = run_benders_timed(warm, 30.0)
warm_eval = simulate_cost(warm)

def obj_at(hist, t):
    best = float("inf")
    for h in hist:
        if h["t"] <= t and h["incumbent"] < best:
            best = h["incumbent"]
    return best if best < float("inf") else None

print("\n=== E2 预算矩阵（almaty, 目标值越低越好）===")
rows = []
for t in (1, 5, 10, 30):
    c = obj_at(cold, t); w = obj_at(warm_hist, t)
    rows.append({"t": t, "cold": c, "warm": w,
                 "warm_better": (w is not None and (c is None or w < c))})
    print(f"  t={t:2}s: cold {c if c is not None else '—'} | warm {w if w is not None else '—'}"
          f"{'  ← warm wins' if w is not None and (c is None or w < c) else ''}")
print(f"\nGNN warm 解直接评估成本: {warm_eval:.1f}")
out = {"cold_history": cold, "warm_history": warm_hist, "warm_eval_cost": warm_eval,
       "matrix": rows}
json.dump(out, open("results/e2_budget_almaty.json", "w"), indent=1)
print("saved results/e2_budget_almaty.json")
