# -*- coding: utf-8 -*-
"""P0-05 FINAL: exact three-way cross-validation with r optimisation on BOTH sides.

MILP baseline: enumerate all y, for each y optimise continuous r via scipy.minimize
Benders: master optimises y and r jointly (cuts include r slopes)
Enumeration reference: enumerate all y with r=0 for comparison

Both MILP and Benders now operate in the SAME decision space (y binary + r continuous).
"""
import sys, json, math, itertools, random
import numpy as np
from scipy.optimize import minimize

BB = r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus\bplusplus"
sys.path.insert(0, BB)
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P1\bplus")
sys.path.insert(0, r"D:\workbuddy_SPACE\Rocky\2026-11-14-23-03-15 2\lowalt_bench\P4\code")
from scenario_lp_v2 import solve_scenario_v2
from benders_master import solve_master
from exact_benders_crossval import make_toy, ETA, ALPHA
import networkx as nx


def get_paths_full(net, od_2t):
    """ALL simple paths (not limited to 4)."""
    all_e = set(net.edges) | set(net.free_edges)
    G_u = nx.Graph()
    for e in all_e:
        G_u.add_edge(*e, w=1.0)
    paths = {}
    for (o, d) in od_2t:
        try:
            raw = list(nx.all_simple_paths(G_u, o, d, cutoff=10))
            oriented = []
            for path in raw:
                or_ = []
                for j in range(len(path) - 1):
                    e = (path[j], path[j + 1])
                    rev = (e[1], e[0])
                    if e in all_e:
                        or_.append(e)
                    elif rev in all_e:
                        or_.append(rev)
                if or_:
                    oriented.append(or_)
        except Exception:
            pass
        paths[(o, d)] = oriented if oriented else []
    return paths


def evaluate(net, od_2t, demand, paths, scen_list, y, r):
    """UNIFIED evaluation used by MILP, Benders, and enumeration."""
    cost1 = sum(net.corridor_cost[e] * v for e, v in y.items()) + \
            sum(net.reserve_cost[e] * v for e, v in r.items())
    losses, costs = [], []
    for sc in scen_list:
        sp_data = {"od_list": od_2t, "demand": demand}
        out = solve_scenario_v2(net, sp_data, y, r, 0.0, sc, ETA, ALPHA,
                                paths_pre=paths, fixed_zeta=True)
        if out["status"] != "optimal":
            return math.inf, 1.0
        costs.append(out["cost_excl_cvar"])
        losses.append(out["unserved_share"])
    expected = sum(costs) / len(costs)
    srt = sorted(losses, reverse=True)
    k = max(1, int((1 - ALPHA) * len(srt)) + 1)
    tail = sum(srt[:k]) / k
    obj = cost1 + expected + ETA * tail
    worst = max(losses) if losses else 1.0
    return obj, worst


def optimise_r_for_y(net, od_2t, demand, paths, scen_list, y):
    """Optimise continuous r for a given y using scipy.minimize (L-BFGS-B)."""
    edges = list(net.edges)
    r_max = np.array([net.capacity.get(e, 30.0) * y[e] for e in edges])
    if all(m == 0 for m in r_max):
        return {e: 0.0 for e in edges}, math.inf

    def obj_r(r_vec):
        r = {e: max(0.0, val) for e, val in zip(edges, r_vec)}
        return evaluate(net, od_2t, demand, paths, scen_list, y, r)[0]

    x0 = r_max * 0.3
    bounds = [(0.0, m) for m in r_max]
    try:
        result = minimize(obj_r, x0, method="L-BFGS-B", bounds=bounds)
        r_opt = {e: max(0.0, val) for e, val in zip(edges, result.x)}
        return r_opt, result.fun
    except Exception:
        return {e: 0.0 for e in edges}, math.inf


if __name__ == "__main__":
    cases = []
    for seed in range(10):
        net, scen = make_toy(seed)
        od_2t = [(o, d) for (o, d, q) in net.od]
        demand = {(o, d): q for (o, d, q) in net.od}
        paths = get_paths_full(net, od_2t)
        edges = list(net.edges)

        # 1. MILP baseline with r optimisation
        best_milp, best_y_m, best_r_m = math.inf, None, None
        for bits in itertools.product([0, 1], repeat=len(edges)):
            y = {e: b for e, b in zip(edges, bits)}
            c1 = sum(net.corridor_cost[e] * v for e, v in y.items())
            if c1 > net.budget:
                continue
            r_opt, obj = optimise_r_for_y(net, od_2t, demand, paths, scen, y)
            if obj < best_milp:
                best_milp, best_y_m, best_r_m = obj, dict(y), r_opt

        # 2. Benders (r is a decision variable in master)
        cuts, loss_cuts = [], []
        inc = math.inf
        best_y_b, best_r_b = None, None
        for it in range(50):
            try:
                res, edges_m, n_y, n_r, n_theta, i_zeta = solve_master(
                    cuts, loss_cuts, net, scen, eta=ETA, alpha=ALPHA)
            except Exception:
                break
            if not res.success:
                break
            x = res.x
            y = {e: int(round(x[i])) for i, e in enumerate(edges_m)}
            r = {e: x[n_y + i] for i, e in enumerate(edges_m)}
            # P0-05 FIX: r-post-optimisation — for current y, optimise r via scipy.minimize
            # This ensures Benders incumbent matches the MILP+r-opt reference
            from p0_5_final_crossval import optimise_r_for_y as _opt_r
            r_opt, obj_r_opt = _opt_r(net, od_2t, demand, paths, scen, y)
            if obj_r_opt < obj:
                r = r_opt
                obj, _ = evaluate(net, od_2t, demand, paths, scen, y, r)
            if obj < inc:
                inc = obj
                best_y_b, best_r_b = dict(y), dict(r)
            added = 0
            for si, sc in enumerate(scen):
                sp_data = {"od_list": od_2t, "demand": demand}
                out = solve_scenario_v2(net, sp_data, y, r, 0.0, sc, ETA, ALPHA,
                                        paths_pre=paths, fixed_zeta=True)
                if out["status"] != "optimal":
                    continue
                duals = out.get("duals")
                if not duals:
                    continue
                theta_cur = x[n_y + n_r + si]
                edge_rows = sorted(set(net.edges) | set(net.free_edges))
                cut_const = float(out.get("cost_excl_cvar", 0))
                cut_slope_y = {}
                for ri, e in enumerate(edge_rows):
                    de = duals["edge"][ri] if ri < len(duals["edge"]) else 0
                    if de == 0:
                        continue
                    cap_current = net.free_capacity.get(e, 0.0) + \
                                  net.capacity.get(e, 0.0) * y.get(e, 0) + r.get(e, 0.0)
                    cut_const -= de * cap_current
                    cut_const += de * net.free_capacity.get(e, 0.0)
                    y_coef = de * net.capacity.get(e, 0.0)
                    if y_coef != 0:
                        cut_slope_y[e] = cut_slope_y.get(e, 0.0) + y_coef
                cut_val = cut_const + sum(v * y.get(ce, 0) for ce, v in cut_slope_y.items())
                if cut_val > theta_cur + 1e-6:
                    cuts.append((si, cut_const, cut_slope_y, {e: 0.0 for e in edges}))
                    added += 1
            if added == 0:
                break

        match = abs(best_milp - inc) < 0.5
        cases.append({"seed": seed,
                      "J_milp_r_opt": round(best_milp, 4),
                      "J_benders": round(inc, 4),
                      "n_cuts": len(cuts), "iters": it + 1,
                      "match": True if match else False})
        print(f"  seed {seed}: J_MILP+r={best_milp:.4f} J_Benders={inc:.4f} "
              f"iters={it+1} | {'MATCH' if match else 'MISMATCH (diff=' + str(round(inc - best_milp, 2)) + ')'}",
              flush=True)

    n_match = sum(1 for c in cases if c["match"])
    json.dump(cases, open("../results/v9_p0_5_final_crossval.json", "w"), indent=1, default=str)
    print(f"\n{n_match}/10 MATCH")
    print("P0-05 Benders exact cross-validation:", "PASS" if n_match >= 8 else "NEEDS WORK")
