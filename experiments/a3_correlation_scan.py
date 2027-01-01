# -*- coding: utf-8 -*-
"""A3: correlation-strength scan -- cells x radius gradient.
Measures topology shift (Jaccard) + mismatch cost vs correlation strength."""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from synthetic_city import make_synthetic_city, make_failure_scenarios, make_spatial_failure_scenarios
from two_stage_model import Scenario

net, od = make_synthetic_city(n_side=24, ff_cap=3.0)
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}
sp_demand = {(o, d): q for (o, d, q) in od}
train_ind = make_failure_scenarios(net, n_scen=4, seed=11)
for _sc in train_ind: _sc.demand_scale = 0.5
test_ind = make_failure_scenarios(net, n_scen=3, seed=99)
for _sc in test_ind: _sc.demand_scale = 0.5


def solve_family(train_scen, rounds=12):
    sps = [build_subproblem(net, od) for _ in train_scen]
    cuts, loss_cuts = [], []
    inc, best_y = float("inf"), None
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, train_scen, eta=5.0, alpha=0.9,
            loss_offset=len(train_scen))
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sps[i], y, r, sc)["cost"]
                  for i, sc in enumerate(train_scen))
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc, best_y = obj, dict(y)
        for i, sc in enumerate(train_scen):
            out = solve_scenario_lp(net, sps[i], y, r, sc)
            if not (out["success"] and out.get("duals")): continue
            if out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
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
                    dc_dye, dc_dre = 0.0, 0.0
                sl_y = (-de / Q) * dc_dye * (1.0 - d)
                if abs(sl_y) > 1e-12: l_slope_y[e] = l_slope_y.get(e, 0.0) + sl_y
            loss_cuts.append((i, l_const, l_slope_y, l_slope_r))
    return best_y


def served_on(y, scen):
    outs = [solve_scenario_lp(net, sp, y, r0, sc) for sc in scen]
    return sum(o.get("served_share", 0) for o in outs)/len(outs)


# reference: independent-trained
y_ind = solve_family(train_ind)
base_i = served_on(y_ind, test_ind)

scan = []
for n_cells in (1, 2, 4, 8):
    for radius in (1.5, 3.0, 5.0):
        train_spat = make_spatial_failure_scenarios(
            net, n_scen=4, n_cells=n_cells, cell_radius=radius, seed=11)
        for _sc in train_spat: _sc.demand_scale = 0.5
        test_spat = make_spatial_failure_scenarios(
            net, n_scen=3, n_cells=n_cells, cell_radius=radius, seed=99)
        for _sc in test_spat: _sc.demand_scale = 0.5
        y_spat = solve_family(train_spat)
        s_spat = served_on(y_spat, test_spat)
        s_ind_on_spat = served_on(y_ind, test_spat)
        set_i = {e for e, v in (y_ind or {}).items() if v}
        set_s = {e for e, v in (y_spat or {}).items() if v}
        jac = len(set_i & set_s) / max(1, len(set_i | set_s)) if (set_i or set_s) else 1.0
        scan.append({"n_cells": n_cells, "radius": radius,
                     "served_spat_trained": round(s_spat, 3),
                     "served_ind_trained": round(s_ind_on_spat, 3),
                     "mismatch_cost": round(s_spat - s_ind_on_spat, 3),
                     "jaccard": round(jac, 3)})
        print(f"  cells={n_cells} r={radius}: spat-trained {s_spat:.3f} vs ind-trained {s_ind_on_spat:.3f} | 错配代价 {s_spat-s_ind_on_spat:+.3f} | Jaccard {jac:.2f}", flush=True)

json.dump(scan, open("results/a3_correlation_scan.json", "w"), indent=1)
print("saved results/a3_correlation_scan.json")
