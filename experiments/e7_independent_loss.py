# -*- coding: utf-8 -*-
"""P1 CVaR collinearity fix: INDEPENDENT loss-scenario sampling.

Diagnosis (E7/E7-tight): loss cuts and cost cuts share the same dual
source AND the same scenario set, so theta_o (cost) and L_o (loss) move
together and CVaR adds no information -> all eta variants identical.

Fix: SPLIT the scenario pool.
  - COST scenarios (3): drive the expected-cost term E[Q] (operational
    disruption mixture, moderate severity)
  - LOSS scenarios (5, independently sampled, HIGH severity: 30% edge
    failure + strong derate): drive the CVaR tail term eta*CVaR_alpha(L)
The two families share NO scenarios, so their cuts are no longer collinear
and eta now trades off expected cost against tail loss -- the intended
CVaR behaviour.
"""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
import random

net, od = load_network("shenzhen_nanshan", budget=30, max_od=42, n_cand=120)  # steepest E6 curve host
net.free_capacity = {e: 1.0 for e in net.free_capacity}

# ---- scenario pool split ----
rng = random.Random(11)
all_e = list(net.free_edges) + list(net.edges)

# COST family: moderate severity (existing make_scenarios style)
cost_scen = make_scenarios(net, n_scen=3, seed=7)
for sc in cost_scen: sc.demand_scale = 3.0

# LOSS family: independent, CALIBRATED severity -- 30% failure created
# 39-72% structural disconnection (unservable regardless of corridors),
# making L_omega nearly constant and CVaR degenerate. 8% failure keeps
# ODs connected but stresses capacity: the servable-loss regime.
loss_scen = []
for i in range(5):
    failed = frozenset(rng.sample(all_e, int(len(all_e) * 0.10)))
    derate = {e: rng.uniform(0.05, 0.25) for e in all_e if e not in failed}
    loss_scen.append(Scenario(f"L{i}", failed, derate, demand_scale=3.0))

print(f"COST 场景 {len(cost_scen)} | LOSS 场景 {len(loss_scen)}（独立采样，0% 重叠保证）")

sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}


def run_variant(name, eta, alpha=0.9, rounds=20):
    """Master: cost cuts from cost_scen + loss cuts from loss_scen (CVaR epigraph)."""
    sp_cost = [build_subproblem(net, od) for _ in cost_scen]
    sp_loss = [build_subproblem(net, od) for _ in loss_scen]
    cuts, loss_cuts = [], []
    inc = float("inf"); best_y = None
    hist = []
    t0 = time.time()
    for it in range(rounds):
        # master needs BOTH cut families with theta indexed over union
        n_cost, n_loss = len(cost_scen), len(loss_scen)
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, cost_scen + loss_scen, eta=eta, alpha=alpha)
        if not res.success:
            break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec_cost = sum(solve_scenario_lp(net, sp_cost[i], y, r, sc)["cost"]
                       for i, sc in enumerate(cost_scen))
        # served share under the LOSS family (the CVaR quantity)
        losses = []
        for i, sc in enumerate(loss_scen):
            out = solve_scenario_lp(net, sp_loss[i], y, r, sc)
            losses.append(out.get("unserved_share", 1.0))
        mean_loss = sum(losses) / len(losses)
        srt = sorted(losses, reverse=True)
        tail = sum(srt[:max(1, int((1 - alpha) * len(srt)) + 1)]) / max(1, int((1 - alpha) * len(srt)) + 1)
        obj = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec_cost
        risk_obj = obj + eta * tail
        if risk_obj < inc:
            inc, best_y = risk_obj, dict(y)
        hist.append({"round": it + 1, "risk_obj": round(inc, 1),
                     "mean_loss": round(mean_loss, 3), "tail_loss": round(tail, 3)})
        # cost cuts (cost family)
        for i, sc in enumerate(cost_scen):
            out = solve_scenario_lp(net, sp_cost[i], y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce, 0) for ce, v in out["cut_slope_y"].items()) + sum(v*r.get(e, 0) for e, v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        # loss cuts (loss family, indexed after cost)
        for i, sc in enumerate(loss_scen):
            out = solve_scenario_lp(net, sp_loss[i], y, r, sc)
            if not (out["success"] and out.get("duals")):
                continue
            si_full = n_cost + i
            l_const = out["unserved_share"]
            l_slope_y, l_slope_r = {}, {}
            Q = sum(q for (_, _, q) in od) * sc.demand_scale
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
                if abs(sl_y) > 1e-12:
                    l_slope_y[e] = l_slope_y.get(e, 0.0) + sl_y
                if abs(sl_r) > 1e-12:
                    l_slope_r[e] = l_slope_r.get(e, 0.0) + sl_r
            loss_cuts.append((si_full, l_const, l_slope_y, l_slope_r))
    wall = time.time() - t0
    # evaluate best solution on both families
    if best_y:
        mean_l = sum(solve_scenario_lp(net, sp_loss[i], best_y, r0, sc).get("unserved_share", 1.0)
                     for i, sc in enumerate(loss_scen)) / len(loss_scen)
    else:
        mean_l = None
    return {"variant": name, "eta": eta, "rounds": rounds,
            "risk_obj": round(inc, 1) if inc < float("inf") else None,
            "mean_tail_loss": round(mean_l, 3) if mean_l is not None else None,
            "n_corr": sum((best_y or {}).values()), "wall_s": round(time.time() - t0, 1),
            "history": hist}


print("=== 独立 loss 场景采样下的 CVaR 消融 ===")
rows = []
for name, eta in (("A1 纯期望 η=0", 0.0), ("A9 CVaR η=5", 5.0), ("A9b CVaR η=20", 20.0)):
    r = run_variant(name, eta)
    rows.append(r)
    h = r["history"]
    print(f"  {name}: risk_obj={r['risk_obj']} | 走廊={r['n_corr']} | "
          f"末轮 mean_loss={h[-1]['mean_loss']} tail={h[-1]['tail_loss']} | wall={r['wall_s']}s", flush=True)
json.dump(rows, open("results/e7_independent_loss.json", "w"), indent=1)
print("saved results/e7_independent_loss.json")
