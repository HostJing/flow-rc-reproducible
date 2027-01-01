# -*- coding: utf-8 -*-
"""B2: reserve capacity r_e ablation -- same budget, 'buy corridors' vs
'buy redundancy'. A8: no r_e (all budget to corridors); A9: joint (y, r)."""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from synthetic_city import make_synthetic_city, make_failure_scenarios

net, od = make_synthetic_city(n_side=24, ff_cap=1.5)   # tight FF -> reserve matters
train = make_failure_scenarios(net, n_scen=5, seed=11)
for _sc in train: _sc.demand_scale = 1.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}


def run(allow_reserve: bool, eta=5.0, rounds=12):
    cuts, loss_cuts = [], []
    inc, best_y, best_r = float("inf"), None, None
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, train, eta=eta, alpha=0.9,
            loss_offset=len(train))
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: (x[n_y + i] if allow_reserve else 0.0) for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for i, sc in enumerate(train))
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc, best_y, best_r = obj, y, r
        for i, sc in enumerate(train):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
    outs = [solve_scenario_lp(net, sp, best_y, best_r or r0, sc) for sc in train]
    served = sum(o.get("served_share", 0) for o in outs)/len(outs)
    worst = max(o.get("unserved_share", 1.0) for o in outs)
    r_total = sum((best_r or {}).values())
    return {"allow_reserve": allow_reserve, "rounds": rounds,
            "obj": round(inc, 1), "n_corr": sum(best_y.values()),
            "reserve_total": round(r_total, 1),
            "served": round(served, 3), "worst_unserved": round(worst, 3)}


print("=== B2: r_e 备用容量消融（合成城市，FF 1.5 紧张）===")
rows = []
for name, allow in (("A8 无备用容量（全预算买走廊）", False),
                    ("A9 联合 (y, r) 设计", True)):
    r = run(allow)
    r["variant"] = name
    rows.append(r)
    print(f"  {name}: obj={r['obj']} 走廊={r['n_corr']} 备用容量={r['reserve_total']} | "
          f"served={r['served']} worst={r['worst_unserved']}", flush=True)
json.dump(rows, open("results/b2_reserve_ablation.json", "w"), indent=1)
print("saved results/b2_reserve_ablation.json")
