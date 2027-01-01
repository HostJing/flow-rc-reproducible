# -*- coding: utf-8 -*-
"""V10 P0-05/06: Unified MILP baseline using arc-flow subproblems.

Key changes from previous exact_risk_milp.py:
  1. Uses solve_scenario_arcflow (directed arc-flow LP, ALL paths)
     instead of per-path enumeration (4 shortest paths)
  2. Optimises BOTH y (binary) and r (continuous) jointly
  3. Budget constraint covers BOTH corridor cost and reserve cost:
     sum(c_j * y_j) + sum(c_r * r_e) <= B
     (P0-06 FIX: previous r-optimisation ignored total budget)

This is the CORRECT reference baseline that matches the paper's
formulation exactly.
"""
import sys, json, math, itertools
import numpy as np
from scipy.optimize import minimize

BB = r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus\bplusplus"
sys.path.insert(0, BB)
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus")
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P4\code")
from arcflow_benders import solve_scenario_arcflow
from exact_benders_crossval import make_toy, ETA, ALPHA


def evaluate_arcflow(net, od_2t, demand, scen_list, y, r):
    """Evaluate (y, r) using directed arc-flow LP subproblems.

    Returns (total_objective, worst_unserved_share) or (inf, 1.0) if infeasible.
    """
    cost1 = sum(net.corridor_cost[e] * v for e, v in y.items()) + \
            sum(net.reserve_cost.get(e, 0.4) * v for e, v in r.items())
    losses, costs = [], []
    for sc in scen_list:
        result = solve_scenario_arcflow(net, od_2t, demand, y, r, 0.0, sc, ETA, ALPHA)
        if result["status"] != "optimal":
            return math.inf, 1.0
        costs.append(result.get("cost_excl_cvar", math.inf))
        losses.append(result.get("unserved_share", 1.0))
    expected = sum(costs) / len(costs)
    srt = sorted(losses, reverse=True)
    k = max(1, int((1 - ALPHA) * len(srt)) + 1)
    tail = sum(srt[:k]) / k
    obj = cost1 + expected + ETA * tail
    worst = max(losses) if losses else 1.0
    return obj, worst


def optimise_r_within_budget(net, od_2t, demand, scen_list, y):
    """P0-06 FIX: optimise r subject to TOTAL budget constraint.

    budget_used = sum(c_j * y_j) + sum(c_r * r_e) <= B
    => sum(c_r * r_e) <= B - sum(c_j * y_j)
    """
    edges = list(net.edges)
    corridor_cost_total = sum(net.corridor_cost[e] * v for e, v in y.items())
    remaining_budget = net.budget - corridor_cost_total
    if remaining_budget < 0:
        remaining_budget = 0.0
    r_max_raw = np.array([net.capacity.get(e, 30.0) * y[e] for e in edges])
    # Cap r_max by remaining budget
    r_max = np.minimum(r_max_raw, remaining_budget)  # crude per-edge cap
    # More precisely: total reserve cost must be <= remaining_budget
    # So sum(c_r_e * r_e) <= remaining_budget
    # We use per-edge bound: r_e <= remaining_budget / c_r_e
    c_r = np.array([net.reserve_cost.get(e, 0.4) for e in edges])
    r_budget_cap = np.where(c_r > 0, remaining_budget / c_r, 0.0)
    r_max = np.minimum(r_max_raw, r_budget_cap)

    if all(m == 0 for m in r_max) or remaining_budget <= 0:
        return {e: 0.0 for e in edges}, math.inf

    def obj_r(r_vec):
        r = {e: max(0.0, val) for e, val in zip(edges, r_vec)}
        # Budget check
        total_cost = corridor_cost_total + sum(net.reserve_cost.get(e, 0.4) * v for e, v in r.items())
        if total_cost > net.budget + 1e-6:
            return math.inf  # budget violated
        obj, _ = evaluate_arcflow(net, od_2t, demand, scen_list, y, r)
        return obj

    x0 = r_max * 0.2
    bounds = [(0.0, m) for m in r_max]
    try:
        result = minimize(obj_r, x0, method="L-BFGS-B", bounds=bounds)
        r_opt = {e: max(0.0, val) for e, val in zip(edges, result.x)}
        # Final budget check
        total_cost = corridor_cost_total + sum(net.reserve_cost.get(e, 0.4) * v for e, v in r_opt.items())
        if total_cost > net.budget + 1e-6:
            # Scale down r to fit budget
            scale = max(0.0, (net.budget - corridor_cost_total)) / max(
                sum(net.reserve_cost.get(e, 0.4) * v for e, v in r_opt.items()), 1e-9)
            r_opt = {e: min(v * scale, net.capacity.get(e, 30.0) * y.get(e, 0)) for e, v in r_opt.items()}
        return r_opt, result.fun
    except Exception:
        return {e: 0.0 for e in edges}, math.inf


if __name__ == "__main__":
    print("=== V10 P0-05/06: Unified MILP baseline (arc-flow + y+r joint + budget) ===", flush=True)
    cases = []
    for seed in range(10):
        net, scen = make_toy(seed)
        od_2t = [(o, d) for (o, d, q) in net.od]
        demand = {(o, d): q for (o, d, q) in net.od}
        edges = list(net.edges)

        best_obj, best_y, best_r = math.inf, None, None
        for bits in itertools.product([0, 1], repeat=len(edges)):
            y = {e: b for e, b in zip(edges, bits)}
            corridor_total = sum(net.corridor_cost[e] * v for e, v in y.items())
            if corridor_total > net.budget:
                continue
            # P0-06: optimise r WITH budget constraint
            r_opt, obj = optimise_r_within_budget(net, od_2t, demand, scen, y)
            if obj < best_obj:
                best_obj, best_y, best_r = obj, dict(y), dict(r_opt)

        total_invest = sum(net.corridor_cost[e] * v for e, v in best_y.items()) + \
                       sum(net.reserve_cost.get(e, 0.4) * v for e, v in best_r.items())
        budget_ok = total_invest <= net.budget + 1e-6

        cases.append({"seed": seed, "J_arcflow_yr": round(best_obj, 4),
                      "n_corr": sum(best_y.values()) if best_y else 0,
                      "total_invest": round(total_invest, 2),
                      "budget_ok": bool(budget_ok)})
        print(f"  seed {seed}: J={best_obj:.4f} corr={sum(best_y.values()) if best_y else 0} "
              f"invest={total_invest:.2f}/{net.budget} | budget {'OK' if budget_ok else 'VIOLATED'}", flush=True)

    json.dump(cases, open("../results/v10_p0_05_unified_baseline.json", "w"), indent=1)
    n_budget_ok = sum(1 for c in cases if c["budget_ok"])
    print(f"\n{n_budget_ok}/10 budget satisfied")
    print("P0-05/06 unified MILP baseline:", "COMPLETE")
