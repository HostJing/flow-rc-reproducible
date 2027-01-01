# -*- coding: utf-8 -*-
"""P1 B+24 core ablation: A1 vs A7 vs A9 on almaty.

A1 (no CVaR, eta=0) / A7 (no CVaR, different wording) / A9 (CVaR eta=5).
A2-A6/A8 need components not yet built (heterograph, scenario ranking,
reserve) -- deferred to full E-matrix. Metrics: incumbent cost at 30s,
mean served share under disruption, wall time.
"""
import sys, json
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
import time

net, od = load_network("almaty_center", budget=30, max_od=42)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
scen = make_scenarios(net, n_scen=6, seed=7)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}

def run_variant(eta, alpha, rounds=25):
    cuts, loss_cuts = [], []
    t0 = time.time()
    best_obj = float("inf")
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, i_zeta = solve_master(
            cuts, loss_cuts, net, scen, eta=eta, alpha=alpha)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
        best_obj = min(best_obj, obj)
        added = 0
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v * y.get(ce, 0) for ce, v in out["cut_slope_y"].items()) + sum(v * r.get(e, 0) for e, v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
                    added += 1
        if added == 0: break
    wall = time.time() - t0
    # final solution quality under disruption
    res2, edges, n_y, n_r, n_theta, _ = solve_master(cuts, loss_cuts, net, scen, eta=eta, alpha=alpha)
    y = {e: int(round(res2.x[i])) for i, e in enumerate(edges)} if res2.success else {e: 0 for e in edges}
    outs = [solve_scenario_lp(net, sp, y, r0, sc) for sc in scen]
    served = sum(o["served_share"] for o in outs) / len(outs)
    unserved_tail = sorted(o["unserved_share"] for o in outs)[-1]  # worst scenario
    return {"eta": eta, "rounds": it + 1, "best_obj": round(best_obj, 1),
            "wall_s": round(wall, 1), "n_corr": sum(y.values()),
            "served_share": round(served, 3), "worst_unserved": round(unserved_tail, 3),
            "cuts": len(cuts)}

rows = []
print("=== E7 核心消融（almaty, 25 轮上限）===")
for name, eta in (("A1/A7 纯期望（无 CVaR）", 0.0), ("A9 CVaR η=5 α=0.9", 5.0)):
    r = run_variant(eta, 0.9)
    r["variant"] = name
    rows.append(r)
    print(f"  {name}: obj={r['best_obj']} served={r['served_share']} worst={r['worst_unserved']} 走廊={r['n_corr']} 割={r['cuts']} wall={r['wall_s']}s")
json.dump(rows, open("results/e7_ablation_almaty.json", "w"), indent=1)
print("saved results/e7_ablation_almaty.json")
