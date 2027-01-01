# -*- coding: utf-8 -*-
"""V10 P0-07: E7 experiment with real CVaR objective and m_crit-calibrated capacity.

Key changes from previous e7_kappa_ablation.py:
  1. Uses arc-flow subproblems (solve_scenario_arcflow, ALL paths)
  2. True CVaR objective: min J1(y,r) + E[Q] + eta*CVaR_alpha(L)
     NOT the proxy score S(y) = served + eta * min(1, kappa)
  3. kappa_MCF used only as DIAGNOSTIC metric (not in scoring)
  4. Capacity calibrated around m_crit = 1/kappa(1)
  5. Reports served, CVaR_alpha(L), worst-case loss, and kappa_MCF separately

Variants:
  A1: eta=0 (risk neutral)
  A5: eta=5 (moderate risk)
  A9: eta=20 (strong risk)
All variants use the SAME greedy selection framework with the TRUE
objective for their respective eta value.
"""
import sys, json, math, random, time
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus\bplusplus")
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus")
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P4\code")
from synthetic_city import make_synthetic_city, make_failure_scenarios
from arcflow_benders import solve_scenario_arcflow
from kappa_mcf_v4 import kappa_mcf_v3 as kappa_directed

ETA = 5.0
ALPHA = 0.9
import networkx as nx, itertools, copy


def load_city(n_side=24, ff_cap=3.0, demand_scale=0.5):
    """Load bidirectional synthetic city with bidirectional edges."""
    net, od = make_synthetic_city(n_side=n_side, ff_cap=ff_cap)
    od_3t = od
    od_2t = [(o, d) for (o, d, q) in od]
    demand = {(o, d): q * demand_scale for (o, d, q) in od}
    scen = make_failure_scenarios(net, n_scen=5, seed=11)
    # P0-06 FIX: demand already scaled at load time; scenarios use scale=1.0
    # (previous code double-scaled: demand×0.5 then scenario×0.5 = ×0.25)
    return net, od_3t, od_2t, demand, scen


def compute_kappa(net, od_3t, scen, ff_cap_base, y):
    """Compute kappa_MCF using directed arc-flow (kappa_mcf_v4).
    Uses ALL OD demands (not shift demand) for diagnostic."""
    ff_caps = {}
    all_e = set(net.edges) | set(net.free_edges)
    for e in all_e:
        if e in set(net.edges):
            ff_caps[e] = max(0.0, ff_cap_base - ff_cap_base * y.get(e, 0))
        else:
            ff_caps[e] = ff_cap_base
    lambdas = []
    for sc in scen:
        if sc.name == "nominal":
            continue
        # P0-07 FIX: apply derate to surviving arcs in ff_caps
        ff_caps_sc = dict(ff_caps)
        for (u, v) in list(ff_caps_sc.keys()):
            if (u, v) not in sc.failed_edges:
                derate = sc.derate.get((u, v), 0.0)
                ff_caps_sc[(u, v)] = ff_caps_sc[(u, v)] * (1 - derate)
        r_k = kappa_directed(net, od_3t, sc.failed_edges, ff_caps_sc,
                             demand_scale=1.0)
        lambdas.append(max(0.0, r_k["lambda"]))
    return min(lambdas) if lambdas else 1.0


def evaluate_arcflow(net, od_2t, demand, scen_list, y, r, eta, alpha):
    """TRUE CVaR objective evaluation using arc-flow subproblems.

    Returns dict with total_objective, served_share, cvar, worst_loss,
    and per-scenario details.
    """
    cost1 = sum(net.corridor_cost[e] * v for e, v in y.items()) + \
            sum(net.reserve_cost.get(e, 0.4) * v for e, v in r.items())
    losses, costs = [], []
    per_scen = []
    total_demand = sum(demand.values())
    for sc in scen_list:
        result = solve_scenario_arcflow(net, od_2t, demand, y, r, 0.0, sc, eta, alpha)
        if result["status"] != "optimal":
            costs.append(math.inf)
            losses.append(1.0)
            per_scen.append({"name": sc.name, "served": 0, "unserved": 1})
            continue
        costs.append(result.get("cost_excl_cvar", math.inf))
        losses.append(result.get("unserved_share", 1.0))
        per_scen.append({"name": sc.name,
                         "served": round(result.get("served_share", 0), 4),
                         "unserved": round(result.get("unserved_share", 1), 4)})

    expected = sum(costs) / len(costs)
    srt = sorted(losses, reverse=True)
    k = max(1, int((1 - alpha) * len(srt)) + 1)
    tail = sum(srt[:k]) / k  # CVaR_alpha of loss
    obj = cost1 + expected + eta * tail
    mean_served = 1.0 - sum(losses) / len(losses)

    return {"objective": obj,
            "cost1": round(cost1, 2),
            "expected_cost": round(expected, 2),
            "cvar_loss": round(tail, 4),
            "mean_served": round(mean_served, 4),
            "worst_loss": round(max(losses), 4),
            "per_scenario": per_scen}


def greedy_select(net, od_2t, demand, scen_list, eta, budget, alpha,
                  seed=42, max_steps=10):
    """Greedy corridor selection minimising the TRUE CVaR objective."""
    r0 = {e: 0.0 for e in net.edges}
    y = {e: 0 for e in net.edges}
    used = 0.0
    rng = random.Random(seed)

    for step in range(max_steps):
        best_obj = math.inf
        best_e = None
        cands = [e for e in net.edges if not y[e]]
        sample = rng.sample(cands, min(10, len(cands)))
        for e in sample:
            y[e] = 1
            ev = evaluate_arcflow(net, od_2t, demand, scen_list, y, r0, eta, alpha)
            y[e] = 0
            if ev["objective"] < best_obj:
                best_obj = ev["objective"]
                best_e = e
        if best_e is None:
            break
        y[best_e] = 1
        used += net.corridor_cost[best_e]
        if used >= budget:
            break

    return y, used


if __name__ == "__main__":
    print("=== V10 P0-07: E7 with real CVaR objective ===", flush=True)
    net, od_3t, od_2t, demand, scen = load_city(n_side=24, ff_cap=3.0, demand_scale=0.5)
    r0 = {e: 0.0 for e in net.edges}
    budget = 30.0

    # Step 1: compute kappa(1) to calibrate m_crit
    print("\n--- kappa_MCF diagnostic ---", flush=True)
    y_zero = {e: 0 for e in net.edges}
    kappa_base = compute_kappa(net, od_3t, scen, ff_cap_base=3.0, y=y_zero)
    m_crit = 1.0 / kappa_base if kappa_base > 0 else float("inf")
    print(f"  kappa(1) = {kappa_base:.4f}")
    print(f"  m_crit = {m_crit:.2f}")
    print(f"  (free-flight capacity must be scaled by {m_crit:.1f}x for full recovery)")

    # Step 2: run three variants with TRUE CVaR objective
    results = {"m_crit": round(m_crit, 2), "kappa_base": round(kappa_base, 4),
               "variants": []}

    for name, eta in [("A1 (eta=0)", 0.0), ("A5 (eta=5)", 5.0), ("A9 (eta=20)", 20.0)]:
        print(f"\n  {name}:", flush=True)
        t0 = time.time()
        y_sel, used = greedy_select(net, od_2t, demand, scen, eta, budget,
                                    alpha=ALPHA, seed=42, max_steps=10)
        wall = time.time() - t0
        ev = evaluate_arcflow(net, od_2t, demand, scen, y_sel, r0, eta, ALPHA)
        kappa_sel = compute_kappa(net, od_3t, scen, ff_cap_base=3.0, y=y_sel)
        rec = {"variant": name, "eta": eta,
               "objective": round(ev["objective"], 2),
               "mean_served": ev["mean_served"],
               "cvar_loss": ev["cvar_loss"],
               "worst_loss": ev["worst_loss"],
               "kappa_mcf": round(kappa_sel, 4),
               "n_corr": sum(y_sel.values()),
               "budget_used": round(used, 1),
               "wall_s": round(wall, 0),
               "per_scenario": ev["per_scenario"]}
        results["variants"].append(rec)
        print(f"    objective={ev['objective']:.2f} mean_served={ev['mean_served']:.4f} "
              f"CVaR={ev['cvar_loss']:.4f} worst={ev['worst_loss']:.4f} "
              f"kappa={kappa_sel:.4f} corr={sum(y_sel.values())}", flush=True)

    json.dump(results, open("../results/v10_e7_real_cvar.json", "w"), indent=1)
    print("\nsaved results/v10_e7_real_cvar.json")
    print("P0-07 E7 real CVaR:", "COMPLETE")
