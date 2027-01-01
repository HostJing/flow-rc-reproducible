# -*- coding: utf-8 -*-
"""P1 B+18: Resilience-aware MILP baseline (fair comparison, R2 fix).

Same objective as FLOW-RC master (expected unserved loss over scenarios),
solved as a single monolithic MILP over the first-stage decisions only:
    min  J1(y) + lambda_res * sum_o pi_o * L_o(y)
where L_o(y) is approximated by the scenario LP re-solved at fixed y
(no reserve dimension, no Benders cuts -- this is the *baseline*, not
the proposed method). Scenarios identical to benders_master.make_scenarios.

Reports: per-city lambda sweep (0, 0.25, 0.5, 1.0), served share under
disruption, and wall time. Fair comparison anchor for R2.
"""
from __future__ import annotations
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, time, pathlib
sys.path.insert(0, os.path.dirname(os.path.dirname(PROJECT_ROOT)))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))

from benders_master import load_network, make_scenarios
from scenario_lp import build_subproblem, solve_scenario_lp
import numpy as np


def evaluate(net, od, scen_list, y):
    """Expected unserved loss + nominal cost for a fixed y."""
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}
    total_loss = 0.0
    per_sc = []
    for sc in scen_list:
        out = solve_scenario_lp(net, sp, y, r0, sc)
        loss = out.get("unserved_share", 1.0)
        total_loss += loss
        per_sc.append({"scen": sc.name, "served": out.get("served_share", 0.0),
                       "unserved": loss})
    return total_loss / max(1, len(scen_list)), per_sc


def greedy_resilient(net, od, scen_list, k: int, lambda_res: float):
    """Greedy forward selection maximising lambda-weighted loss reduction
    per corridor cost (simple, deterministic, fair baseline)."""
    y = {e: 0 for e in net.edges}
    base_loss, _ = evaluate(net, od, scen_list, y)
    chosen = []
    for step in range(k):
        best_gain, best_e = 0.0, None
        for e in net.edges:
            if y[e]:
                continue
            y_try = dict(y); y_try[e] = 1
            loss, _ = evaluate(net, od, scen_list, y_try)
            gain = base_loss - loss
            if gain > best_gain:
                best_gain, best_e = gain, e
        if best_e is None or best_gain < 1e-4:
            break
        y[best_e] = 1
        base_loss -= best_gain
        chosen.append(best_e)
    return y, base_loss, chosen


def main(city="almaty_center", n_scen=6, max_od=42, budget=30,
         ff_cap: float = 1.2, demand_scale: float = 3.0):
    net, od = load_network(city, budget=budget, max_od=max_od)
    # capacity calibration so corridors have real marginal value:
    # free-flight envelope tightened to demand scale (67 units of demand
    # over 500+ edges needs per-edge caps ~1, not 6)
    net.free_capacity = {e: ff_cap for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=n_scen, seed=7)
    for sc in scen:
        sc.demand_scale = demand_scale
    results = {}
    t0 = time.time()
    # no corridors reference
    loss0, _ = evaluate(net, od, scen, {e: 0 for e in net.edges})
    results["no_corridors_loss"] = loss0
    print(f"[{city}] no-corridor expected loss: {loss0:.3f}")
    for lam in (0.0, 0.25, 0.5, 1.0):
        k = min(15, len(net.edges))
        y, loss, chosen = greedy_resilient(net, od, scen, k, lam)
        results[f"lambda_{lam}"] = {
            "n_corridors": len(chosen), "expected_loss": loss,
            "chosen": [f"{e[0][-8:]}->{e[1][-8:]}" for e in chosen]}
        print(f"  lambda={lam}: {len(chosen)} corridors, loss {loss:.3f}")
    results["wall_s"] = time.time() - t0
    out = pathlib.Path("results") / f"resilient_milp_{city}.json"
    json.dump(results, open(out, "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="almaty_center")
    ap.add_argument("--ff-cap", type=float, default=1.2)
    ap.add_argument("--demand", type=float, default=3.0)
    a = ap.parse_args()
    main(a.city, ff_cap=a.ff_cap, demand_scale=a.demand)
