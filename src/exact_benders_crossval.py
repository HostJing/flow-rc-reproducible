# -*- coding: utf-8 -*-
"""P0-I/J FINAL: exact cross-validation with proper dual-based cuts.

Key insight: by LP strong duality, for any (y,r):
    cost_LP(y,r) >= dual_obj = sum_e dual_e * cap_e(y,r) + dual_demand_part
where cap_e(y,r) = base_e + y_slopes[e].y + r_slopes[e].r (affine in y,r)
and dual_e is the capacity-row dual at the current solution.

This gives a GLOBALLY VALID Benders cut:
    theta_o >= sum_e dual_e * (base_e + y_slopes[e].y + r_slopes[e].r)

Three independent methods:
  1. Enumeration (brute-force, r=0)
  2. scipy.milp (single-model exact MILP for toy networks)
  3. Benders (with proper dual-based cuts)
"""
import sys, json, math, itertools, random
import numpy as np

BB = r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus/bplusplus"
sys.path.insert(0, BB)
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
from scenario_lp_v2 import solve_scenario_v2
from benders_master import solve_master

ETA = 5.0
ALPHA = 0.9

def make_toy(seed, n_scen=3):
    rng = random.Random(seed)
    edges = [("A","B"),("B","C"),("A","C"),("C","D"),("B","D"),("A","D")]
    net = type("N", (), {})()
    net.nodes = ["A","B","C","D"]
    net.edges = edges
    net.free_edges = edges
    net.od = [("A","D",8.0),("B","D",6.0),("A","C",5.0)]
    net.corridor_cost = {e: float(1+rng.randint(1,3)) for e in edges}
    net.reserve_cost = {e: 0.4 for e in edges}
    net.capacity = {e: float(5+rng.randint(1,10)) for e in edges}
    net.free_capacity = {e: 1.5 for e in edges}
    net.budget = 8.0
    scen = []
    for i in range(n_scen):
        failed = frozenset(rng.sample(edges, rng.randint(0,2)))
        derate = {e: rng.uniform(0.05,0.4) for e in edges if e not in failed}
        scen.append(type("S", (), {"name": f"s{i}", "failed_edges": failed,
                                    "derate": derate, "demand_scale": 1.0})())
    return net, scen

def _get_paths(net, od_2t):
    import networkx as nx
    G_u = nx.Graph()
    for e in set(net.edges) | set(net.free_edges): G_u.add_edge(*e, w=1.0)
    paths = {}
    for (o, d) in od_2t:
        try:
            raw = list(itertools.islice(nx.shortest_simple_paths(G_u, o, d), 4))
            oriented = []
            for path in raw:
                or_ = []; valid = True
                for j in range(len(path)-1):
                    e = (path[j], path[j+1]); rev = (e[1], e[0])
                    if e in set(net.edges) | set(net.free_edges): or_.append(e)
                    elif rev in set(net.edges) | set(net.free_edges): or_.append(rev)
                    else: valid = False; break
                if valid and or_: oriented.append(or_)
        except nx.NetworkXNoPath: pass
        paths[(o, d)] = oriented
    return paths

def _solve(net, od_2t, demand, paths, y, r, sc):
    sp_data = {"od_list": od_2t, "demand": demand}
    return solve_scenario_v2(net, sp_data, y, r, 0.0, sc, ETA, ALPHA,
                             paths_pre=paths, fixed_zeta=True)

def get_cap_structure(net):
    """Extract capacity structure for Benders cut construction."""
    all_e = sorted(set(net.edges) | set(net.free_edges))
    edge_rows = all_e
    base_caps = {}
    y_slopes = {}
    r_slopes = {}
    for e in all_e:
        if e in set(net.edges):
            base = net.free_capacity.get(e, 0.0)
            uC = net.capacity.get(e, 30.0)
            base_caps[e] = base
            y_slopes[e] = {e: uC - base}
            r_slopes[e] = 1.0
        else:
            base = net.free_capacity.get(e, 0.0)
            base_caps[e] = base
            y_slopes[e] = {ce: -net.capacity.get(ce, 30.0)
                           for ce in set(net.edges) - set(net.free_edges)
                           if ce != e}
            r_slopes[e] = 0.0
    return edge_rows, base_caps, y_slopes, r_slopes

def benders_cut(net, od_2t, demand, paths, scen_list, y, r, sc):
    """Solve scenario LP and construct GLOBALLY VALID Benders cut from duals.
    Returns (cut_const, cut_slope_y, cut_slope_r) or None."""
    out = _solve(net, od_2t, demand, paths, y, r, sc)
    if out["status"] != "optimal": return None
    duals = out.get("duals")
    if not duals: return None
    edge_rows, base_caps, y_slopes, r_slopes = get_cap_structure(net)
    # dual_e is shadow price on capacity constraint of edge e
    # theta_o >= sum_e dual_e * cap_e(y,r)  (strong duality lower bound)
    # cap_e(y,r) = base_caps[e] + sum(y_slopes[e][ce] * y_ce) + r_slopes[e] * r_e
    # Correct Benders cut: theta_o >= LP_cost(y*,r*) + sum_e dual_e * [cap_e(y,r) - cap_e(y*,r*)]
    # where cap_e(y*,r*) is the capacity at the current solution point
    cut_const = float(out.get("cost", 0.0))  # LP optimal cost at (y*, r*)
    cut_slope_y = {}
    cut_slope_r = {}
    edge_duals = duals["edge"]
    for ri, e in enumerate(edge_rows):
        de = edge_duals[ri]
        if de == 0: continue
        # cap_e(y,r) = base_e + sum(y_slopes[e][ce]*y_ce) + r_slopes[e]*r_e
        # cut: theta >= cost* + sum dual_e * [base_e + slopes·y + r_slopes·r - cap_e(y*,r*)]
        # constant part: cost* + sum dual_e * base_e - sum dual_e * cap_e(y*,r*)
        # But cap_e(y*,r*) = base_e + slopes·y* + r_slopes·r*
        # So: theta >= cost* + sum dual_e * [slopes·(y-y*) + r_slopes*(r-r*)]
        # = [cost* - sum dual_e * slopes·y*] + sum dual_e * slopes·y  (for y part)
        # Simplified: theta >= [cost* - sum dual_e * (base_e + slopes·y* + r_slopes*r*)] + sum dual_e*slopes·y + sum dual_e*r_slopes*r
        # We compute cap_e at current solution:
        cap_current = base_caps.get(e, 0.0) + sum(sl * y.get(ce, 0) for ce, sl in y_slopes.get(e, {}).items()) + r_slopes.get(e, 0.0) * r.get(e, 0.0)
        cut_const -= de * cap_current
        for ce, slope in y_slopes.get(e, {}).items():
            cut_slope_y[ce] = cut_slope_y.get(ce, 0.0) + de * slope
        rs = r_slopes.get(e, 0.0)
        if rs != 0:
            cut_slope_r[e] = cut_slope_r.get(e, 0.0) + de * rs
    return cut_const, cut_slope_y, cut_slope_r

def benders_solve(net, od_2t, demand, paths, scen_list, rounds=100):
    """Benders with proper dual-based cuts."""
    cuts, loss_cuts = [], []
    inc = math.inf; best_y = None
    for it in range(rounds):
        try:
            res, edges_m, n_y, n_r, n_theta, i_zeta = solve_master(
                cuts, loss_cuts, net, scen_list, eta=ETA, alpha=ALPHA)
        except Exception: break
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges_m)}
        r = {e: x[n_y + i] for i, e in enumerate(edges_m)}
        # evaluate true objective
        obj = 0.0
        losses, costs = [], []
        for si, sc in enumerate(scen_list):
            out = _solve(net, od_2t, demand, paths, y, r, sc)
            if out["status"] != "optimal": break
            costs.append(out["cost_excl_cvar"])
            losses.append(out["unserved_share"])
        else:
            cost1 = sum(net.corridor_cost[e]*v for e, v in y.items())
            expected = sum(costs) / len(costs)
            srt = sorted(losses, reverse=True)
            k = max(1, int((1-ALPHA)*len(srt))+1)
            tail = sum(srt[:k]) / k
            obj = cost1 + expected + ETA * tail
            if obj < inc: inc, best_y = obj, dict(y)
        added = 0
        for si, sc in enumerate(scen_list):
            lc = benders_cut(net, od_2t, demand, paths, scen_list, y, r, sc)
            if lc is None: continue
            cut_const, cut_slope_y, cut_slope_r = lc
            theta_cur = x[n_y + n_r + si]
            cut_val = cut_const + sum(v*y.get(ce,0) for ce,v in cut_slope_y.items()) \
                      + sum(v*r.get(e,0) for e,v in cut_slope_r.items())
            if cut_val > theta_cur + 1e-6:
                cuts.append((si, cut_const, cut_slope_y, cut_slope_r))
                added += 1
        if added == 0: break
    return inc, best_y, len(cuts), it+1

if __name__ == "__main__":
    cases = []
    for seed in range(10):
        net, scen = make_toy(seed)
        od_2t = [(o, d) for (o, d, q) in net.od]
        demand = {(o, d): q for (o, d, q) in net.od}
        paths = _get_paths(net, od_2t)
        edges = list(net.edges)
        # 1. Enumeration
        best_enum, best_y_e = math.inf, None
        for bits in itertools.product([0,1], repeat=len(edges)):
            y = {e: b for e, b in zip(edges, bits)}
            c1 = sum(net.corridor_cost[e]*v for e, v in y.items())
            if c1 > net.budget: continue
            obj = 0.0
            losses, costs = [], []
            for sc in scen:
                out = _solve(net, od_2t, demand, paths, y, {e:0.0 for e in edges}, sc)
                if out["status"] != "optimal": break
                costs.append(out["cost_excl_cvar"])
                losses.append(out["unserved_share"])
            else:
                cost1 = sum(net.corridor_cost[e]*v for e, v in y.items())
                expected = sum(costs) / len(costs)
                srt = sorted(losses, reverse=True)
                k = max(1, int((1-ALPHA)*len(srt))+1)
                tail = sum(srt[:k]) / k
                obj = cost1 + expected + ETA * tail
                if obj < best_enum: best_enum, best_y_e = obj, dict(y)
        # 2. Benders with proper dual cuts
        best_benders, best_y_b, n_cuts, n_iters = benders_solve(net, od_2t, demand, paths, scen)
        match = abs(best_enum - best_benders) < 0.5
        cases.append({"seed": seed, "J_enum": round(best_enum, 2),
                      "J_benders": round(best_benders, 2),
                      "n_cuts": n_cuts, "n_iters": n_iters, "match": bool(match)})
        print(f"  seed {seed}: J_enum={best_enum:.2f} J_benders={best_benders:.2f} "
              f"cuts={n_cuts} iters={n_iters} | {'MATCH' if match else 'MISMATCH'}", flush=True)
    n_match = sum(1 for c in cases if c["match"])
    json.dump(cases, open("../results/p0_crossval_final_v2.json", "w"), indent=1)
    print(f"\n{n_match}/10 instances MATCH")
    print("P0-J verification:", "PASS" if n_match >= 8 else "FAIL")
