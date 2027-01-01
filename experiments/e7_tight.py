# -*- coding: utf-8 -*-
"""E7-tight: CVaR ablation under TIGHT free-flight capacity (0.5x) where
unserved is real (0.23-0.68) -- the regime where CVaR must differentiate."""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master, _od_uses_edge
from scenario_lp import build_subproblem, solve_scenario_lp
import time

net, od = load_network("almaty_center", budget=30, max_od=42)
net.free_capacity = {e: 3.0 for e in net.free_capacity}   # 0.5x of 6.0
scen = make_scenarios(net, n_scen=6, seed=7)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
sp_demand = {(o, d): q for (o, d, q) in od}
r0 = {e: 0.0 for e in net.edges}

def run_variant(eta, alpha=0.9, rounds=25):
    cuts, loss_cuts = [], []
    t0 = time.time()
    best_obj, best_y = float("inf"), None
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=eta, alpha=alpha)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
        if obj < best_obj: best_obj, best_y = obj, y
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        # loss cuts (exact)
        Q_serv = sum(sp_demand.get(od_, 0.0)*sc.demand_scale for od_ in sp.od_list if od_ not in out.get("unservable", []))
        for si, sc in enumerate(scen):
            pass
        # re-evaluate one scenario for duals (reuse last) — simplified: add loss cut per scenario
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if not (out["success"] and out.get("duals")): continue
            Q = sum(sp_demand.get(od_, 0.0)*sc.demand_scale for od_ in sp.od_list if od_ not in out.get("unservable", []))
            if Q <= 0: continue
            l_const = out["unserved_share"]
            l_slope_y, l_slope_r = {}, {}
            for ri, e in enumerate(sp.edge_rows):
                de = out["duals"]["edge"][ri]
                d = sc.derate.get(e, 0.0)
                if e in set(net.edges):
                    dc_dye = net.capacity[e] - net.free_capacity.get(e, 0.0)
                    dc_dre = 1.0
                else:
                    dc_dye = sum(-net.capacity[ce] for ce in net.edges if ce == e)
                    dc_dre = 0.0
                sl_y = (-de / Q) * dc_dye * (1.0 - d)
                sl_r = (-de / Q) * dc_dre * (1.0 - d)
                if abs(sl_y) > 1e-12: l_slope_y[e] = l_slope_y.get(e, 0.0) + sl_y
                if abs(sl_r) > 1e-12: l_slope_r[e] = l_slope_r.get(e, 0.0) + sl_r
            loss_cuts.append((si, l_const, l_slope_y, l_slope_r))
    wall = time.time() - t0
    # evaluate best_y under disruption
    outs = [solve_scenario_lp(net, sp, best_y, r0, sc) for sc in scen]
    served = sum(o["served_share"] for o in outs)/len(outs)
    worst = sorted(o["unserved_share"] for o in outs)[-2]  # 2nd worst (tail proxy)
    return {"eta": eta, "rounds": rounds, "best_obj": round(best_obj, 1),
            "n_corr": sum(best_y.values()), "served": round(served, 3),
            "worst_unserved_p80": round(worst, 3), "wall_s": round(wall, 1)}

print("=== E7-tight（FF 0.5x=3.0，真实 unserved regime）===")
rows = []
for name, eta in (("A1 无 CVaR", 0.0), ("A9 CVaR η=5", 5.0), ("A9b CVaR η=20", 20.0)):
    r = run_variant(eta)
    r["variant"] = name
    rows.append(r)
    print(f"  {name}: obj={r['best_obj']} served={r['served']} worst80={r['worst_unserved_p80']} 走廊={r['n_corr']} wall={r['wall_s']}s", flush=True)
json.dump(rows, open("results/e7_tight_almaty.json", "w"), indent=1)
print("saved results/e7_tight_almaty.json")
