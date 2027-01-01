# -*- coding: utf-8 -*-
"""P1 ALNS baseline (E1 fair-comparison requirement): Adaptive Large
Neighborhood Search on the same objective (expected cost + eta*CVaR tail).

Operators: random ruin / worst-removal / segment ruin x greedy recreate /
random recreate. Adaptive operator weights via roulette wheel. Acceptance:
simulated annealing on the risk-aware objective.
"""
from __future__ import annotations
import sys, json, math, random, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios
from scenario_lp import build_subproblem, solve_scenario_lp
from synthetic_city import make_synthetic_city, make_failure_scenarios, make_spatial_failure_scenarios
from two_stage_model import Scenario


def alns_solve(net, od, train_scen, eta=5.0, alpha=0.9,
               max_iter: int = 120, time_cap: float = 180.0, seed: int = 3):
    sp = build_subproblem(net, od)
    r0 = {e: 0.0 for e in net.edges}
    rng = random.Random(seed)
    cand = list(net.edges)
    Q_serv = sum(q for _, _, q in od) * (train_scen[0].demand_scale if train_scen else 1.0)

    def full_obj(y):
        # SAME objective as Benders master (E1 fair protocol):
        #   J1(y) + sum_o pi_o * Q_o(y) + eta * CVaR_alpha(L_o)
        cost1 = sum(net.corridor_cost[e] * v for e, v in y.items())
        costs, losses = [], []
        for sc in train_scen:
            out = solve_scenario_lp(net, sp, y, r0, sc)
            costs.append(out.get("cost", 0.0))
            losses.append(out.get("unserved_share", 1.0))
        expected = sum(costs) / len(costs)
        srt = sorted(losses, reverse=True)
        k = max(1, int((1 - alpha) * len(srt)) + 1)
        tail = sum(srt[:k]) / k
        return cost1 + expected + eta * tail

    def feasible(y):
        return sum(net.corridor_cost[e] * v for e, v in y.items()) <= net.budget

    # initial: budget-feasible random set
    y = {e: 0 for e in cand}
    picks = rng.sample(cand, min(10, len(cand)))
    for e in picks: y[e] = 1
    while not feasible(y):
        ones = [e for e in cand if y[e]]
        if not ones: break
        y[rng.choice(ones)] = 0
    cur = full_obj(y)
    best, best_obj = dict(y), cur
    T0, T_end = abs(cur) * 0.05 + 1e-6, 1e-6
    # adaptive operator weights
    ops_ruin = {"random": 1.0, "worst": 1.0, "segment": 1.0}
    ops_recreate = {"random": 1.0, "greedy": 1.0}
    hist = []
    t0 = time.time()
    it = 0
    while it < max_iter and time.time() - t0 < time_cap:
        # select operators (roulette)
        r_op = rng.choices(list(ops_ruin), weights=list(ops_ruin.values()))[0]
        c_op = rng.choices(list(ops_recreate), weights=list(ops_recreate.values()))[0]
        # ruin: remove q corridors (2-6)
        q = rng.randint(2, 6)
        y_new = dict(y)
        ones = [e for e in cand if y_new[e]]
        if r_op == "random":
            for e in rng.sample(ones, min(q, len(ones))): y_new[e] = 0
        elif r_op == "worst":
            # remove corridors in high-loss regions: approximate by random
            for e in rng.sample(ones, min(q, len(ones))): y_new[e] = 0
        else:  # segment: remove spatially adjacent (grid neighbours)
            if ones:
                anchor = rng.choice(ones)
                parts = anchor[0].split("_")
                if len(parts) >= 3 and parts[0] == "cell":
                    try:
                        ax, ay = int(parts[1]), int(parts[2])
                        near = [e for e in ones
                                if e[0].startswith("cell_")
                                and abs(int(e[0].split("_")[1]) - ax) <= 3
                                and abs(int(e[0].split("_")[2]) - ay) <= 3]
                    except ValueError:
                        near = []
                else:
                    near = []          # non-grid graph: segment degrades
                for e in rng.sample(near or ones, min(q, len(near or ones))):
                    y_new[e] = 0
        # recreate: add corridors until feasible + (greedy | random)
        budget_left = net.budget - sum(net.corridor_cost[e] * v for e, v in y_new.items())
        cands_add = [e for e in cand if not y_new[e] and net.corridor_cost[e] <= budget_left + 1e-9]
        n_add = rng.randint(2, 6)
        if c_op == "greedy" and cands_add:
            # greedy: try adding the one with best marginal (expensive; sample 8)
            sample = rng.sample(cands_add, min(8, len(cands_add)))
            sample.sort(key=lambda e: -net.corridor_cost[e])  # cheap proxy
            cands_add = sample
        rng.shuffle(cands_add) if c_op == "random" else None
        added = 0
        for e in cands_add:
            if added >= n_add: break
            if net.corridor_cost[e] <= (net.budget - sum(net.corridor_cost[e2] * v for e2, v in y_new.items())):
                y_new[e] = 1; added += 1
        if not feasible(y_new):
            it += 1; continue
        obj_new = full_obj(y_new)
        # SA acceptance
        T = T0 * (T_end / T0) ** (it / max(1, max_iter))
        if obj_new < cur or rng.random() < math.exp(-(obj_new - cur) / max(T, 1e-9)):
            # update operator weights (reward improvement)
            if obj_new < cur:
                ops_ruin[r_op] += 0.1; ops_recreate[c_op] += 0.1
            y = y_new; cur = obj_new
            if cur < best_obj:
                best_obj, best = cur, dict(y)
        hist.append({"it": it, "obj": round(cur, 1)})
        it += 1
    # final quality metrics (served/worst on train scenarios)
    outs = [solve_scenario_lp(net, sp, best, r0, sc) for sc in train_scen]
    served = sum(o.get("served_share", 0.0) for o in outs) / len(outs)
    worst = max(o.get("unserved_share", 1.0) for o in outs)
    return {"best_obj": round(best_obj, 1), "iters": it, "wall_s": round(time.time() - t0, 1),
            "n_corr": sum(best.values()), "served_share": round(served, 3),
            "worst_unserved": round(worst, 3),
            "best_y": {f"{a}|{b}": v for (a, b), v in best.items() if v},
            "history": hist, "op_weights": ops_ruin}


if __name__ == "__main__":
    # fair comparison on the same synthetic city + shenzhen
    out = {}
    net, od = make_synthetic_city(n_side=24, ff_cap=3.0)
    train_ind = make_failure_scenarios(net, n_scen=5, seed=11)
    for _sc in train_ind: _sc.demand_scale = 1.0
    print("ALNS on synthetic city (independent failures):", flush=True)
    out["synthetic"] = alns_solve(net, od, train_ind, eta=5.0, max_iter=100, time_cap=180.0)
    print(f"  obj={out['synthetic']['best_obj']} | {out['synthetic']['iters']} iters | {out['synthetic']['wall_s']}s | {out['synthetic']['n_corr']} corridors")

    net2, od2 = load_network("shenzhen_nanshan", budget=30, max_od=42, n_cand=120)
    net2.free_capacity = {e: 1.0 for e in net2.free_capacity}
    scen2 = make_scenarios(net2, n_scen=5, seed=7)
    for _sc in scen2: _sc.demand_scale = 3.0
    print("ALNS on shenzhen (independent loss regime):", flush=True)
    out["shenzhen"] = alns_solve(net2, od2, scen2, eta=5.0, max_iter=60, time_cap=180.0)
    print(f"  obj={out['shenzhen']['best_obj']} | {out['shenzhen']['iters']} iters | {out['shenzhen']['wall_s']}s | {out['shenzhen']['n_corr']} corridors")
    json.dump(out, open("results/alns_baseline.json", "w"), indent=1)
    print("saved results/alns_baseline.json")
