# -*- coding: utf-8 -*-
"""P1 B+15 upgrade: STRONG supervision labels from converged Benders runs.

Old labels: 3 greedy-lambda corridor sets (weak, heuristic).
New labels: converged Benders corridors across (city x scenario-seed x
lambda) grid -- each label is the near-optimal corridor set, so the GNN
learns the *optimiser's* choices, not a heuristic's.

Storage: results/labels/<city>_<seed>_<lam>.json  {"corridors": {...}}
"""
from __future__ import annotations
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, time, pathlib
sys.path.insert(0, os.path.dirname(os.path.dirname(PROJECT_ROOT)))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp

OUT = pathlib.Path(os.path.join(os.path.dirname(PROJECT_ROOT), "results", "labels"))
OUT.mkdir(exist_ok=True)


def collect_one(city: str, seed: int, lam: float, n_scen: int = 5,
                max_od: int = 42, n_cand: int = 80, rounds: int = 25,
                budget: float = 30.0, ff_cap: float = 1.2,
                demand_scale: float = 3.0, time_cap: float = 120.0):
    tag = f"{city}_{seed}_{lam}"
    cache = OUT / f"{tag}.json"
    if cache.exists():
        return json.load(open(cache))
    net, od = load_network(city, budget=budget, max_od=max_od, n_cand=n_cand)
    if len(od) < 5:
        return {"skip": f"only {len(od)} OD"}
    net.free_capacity = {e: ff_cap for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=n_scen, seed=seed)
    for sc in scen:
        sc.demand_scale = demand_scale
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}
    cuts, loss_cuts = [], []
    best_y, best_obj = None, float("inf")
    t0 = time.time()
    for it in range(rounds):
        if time.time() - t0 > time_cap:
            break
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=lam, alpha=0.9)
        if not res.success:
            break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
        if obj < best_obj:
            best_obj, best_y = obj, dict(y)
        added = 0
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v*y.get(ce, 0) for ce, v in out["cut_slope_y"].items()) + sum(v*r.get(e, 0) for e, v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
                    added += 1
        if added == 0:
            break
    rec = {"city": city, "seed": seed, "lam": lam,
           "converged_rounds": it + 1, "best_obj": round(best_obj, 1),
           "corridors": {f"{a}|{b}": v for (a, b), v in (best_y or {}).items()}}
    json.dump(rec, open(cache, "w"), indent=1)
    print(f"  {tag}: {it+1} rounds, obj {best_obj:.1f}, {sum((best_y or {}).values())} corridors", flush=True)
    return rec


if __name__ == "__main__":
    t0 = time.time()
    cities = ["almaty_center", "oakland_alameda", "shenzhen_nanshan",
              "new_york", "los_angeles"]
    n = 0
    for city in cities:
        for seed in (7, 11):
            for lam in (0.0, 0.5, 5.0):
                try:
                    collect_one(city, seed, lam)
                    n += 1
                except Exception as e:
                    print(f"  {city}/{seed}/{lam}: ERR {str(e)[:60]}", flush=True)
    print(f"collected {n} labels in {time.time()-t0:.0f}s")
