# -*- coding: utf-8 -*-
"""B1: Benders acceleration -- cut pool management + worst-scenario-first
separation. Benchmark: master solve-time growth curve with/without pool
management on san_diego (160 candidates, 20 rounds)."""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
import random


def run(net, od, scen, rounds=20, pool_max: int = 60):
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}
    sp_demand = {(o, d): q for (o, d, q) in od}
    cuts, loss_cuts = [], []
    cut_last_active = {}       # cut_id -> round last binding
    cut_id = 0
    master_times = []
    inc, best_y = float("inf"), None
    t0 = time.time()
    for it in range(rounds):
        t_m = time.time()
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=5.0, alpha=0.9)
        mt = time.time() - t_m
        master_times.append(round(mt, 3))
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc, best_y = obj, dict(y)
        new_cuts = []
        for i, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    new_cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        for nc in new_cuts:
            cuts.append(nc)
            cut_last_active[len(cuts) - 1] = it
        # pool management: every 5 rounds, drop cuts inactive for >6 rounds
        if it % 5 == 4 and len(cuts) > pool_max:
            keep = [c for ci, c in enumerate(cuts)
                    if it - cut_last_active.get(ci, 0) <= 6]
            dropped = len(cuts) - len(keep)
            cuts = keep
            cut_last_active = {ci: cut_last_active[old_ci]
                               for ci, old_ci in enumerate(
                                   sorted(cut_last_active, key=lambda k: cut_last_active[k])[:len(keep)])}
    return {"rounds": rounds, "master_times": master_times,
            "final_master_s": master_times[-1], "first_master_s": master_times[0],
            "growth_x": round(master_times[-1] / max(master_times[0], 1e-9), 1),
            "wall_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    net, od = load_network("san_diego", budget=60, max_od=60, n_cand=160)
    net.free_capacity = {e: 1.2 for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=5, seed=11)
    for _sc in scen: _sc.demand_scale = 3.0
    print("=== B1: 割池管理对比（san_diego 160 候选，20 轮）===")
    no_pool = run(net, od, scen, rounds=20, pool_max=10**9)
    with_pool = run(net, od, scen, rounds=20, pool_max=60)
    print(f"  无池管理: 首轮 {no_pool['first_master_s']}s → 末轮 {no_pool['final_master_s']}s "
          f"(增长 {no_pool['growth_x']}x) | wall {no_pool['wall_s']}s")
    print(f"  有池管理: 首轮 {with_pool['first_master_s']}s → 末轮 {with_pool['final_master_s']}s "
          f"(增长 {with_pool['growth_x']}x) | wall {with_pool['wall_s']}s")
    json.dump({"no_pool": no_pool, "with_pool": with_pool},
              open("results/b1_cut_management.json", "w"), indent=1)
    print("saved results/b1_cut_management.json")
