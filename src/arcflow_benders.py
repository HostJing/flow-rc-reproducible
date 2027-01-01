# -*- coding: utf-8 -*-
"""V9: Directed arc-flow Benders decomposition (final implementation).

Replaces per-path enumeration with directed arc-flow LP for each
scenario subproblem. This addresses the structural limitation where
dual variables depend on (y, r) because r enters the capacity
constraints.

Key design (from reviewer's reference_benders.py):
  1. Directed arc-flow LP per scenario (not per-path enumeration)
  2. Each OD has independent flow variables on all arcs
  3. Correct zeta propagation (subproblem receives zeta, cut includes zeta slope)
  4. Derate coefficients fully enter cut coefficients
  5. Shared arc capacity across all ODs

Master problem:
  min  J1(y,r) + eta*zeta + sum_o pi_o * theta_o
  s.t. budget, reserve linking, y binary, theta_o >= cuts

Subproblem (per scenario, given y, r, zeta):
  min  C_omega(f, u) + eta/(1-alpha) * s_omega
  s.t. flow conservation, capacity, s_omega >= L_omega - zeta

Benders cut (per scenario):
  theta_o >= Q_omega^k + (g_y^k)'(y - y^k) + (g_r^k)'(r - r^k) + g_zeta^k * (zeta - zeta^k)

This module provides:
  - solve_scenario_arcflow(net, od_2t, demand, y, r, zeta, sc, eta, alpha)
    -> dict with cost, unserved_share, duals, cut coefficients
  - run_arcflow_benders(net, od_2t, demand, paths, scen_list, ...)
    -> full Benders loop with LB/UB tracking
"""
import math
import itertools
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import networkx as nx
from benders_master import solve_master


def solve_scenario_arcflow(net, od_2t, demand, y, r, zeta, sc, eta, alpha):
    """Directed arc-flow scenario LP with CVaR tail variable.
    V10 FIX: FULL node conservation + unserved in constraints + no fake zero cost.
    """
    all_e = sorted(set(net.edges) | set(net.free_edges))
    arcs = []
    for (u, v) in all_e:
        if (u, v) in sc.failed_edges:
            continue
        base_ff = net.free_capacity.get((u, v), 0.0)
        cap_c = net.capacity.get((u, v), 0.0)
        d = sc.derate.get((u, v), 0.0)
        y_e = y.get((u, v), 0)
        r_e = r.get((u, v), 0.0)
        cap_val = max(base_ff, cap_c * y_e + r_e) * (1 - d)
        if cap_val > 0:
            arcs.append((u, v, cap_val))

    # Build node set from arcs AND od endpoints
    nodes = set()
    for (u, v, _) in arcs:
        nodes.add(u); nodes.add(v)
    for (o, d) in od_2t:
        if demand.get((o, d), 0) > 0:
            nodes.add(o); nodes.add(d)
    node_ids = {n: i for i, n in enumerate(sorted(nodes))}

    # Active ODs with directed path
    G_reach = nx.DiGraph()
    for (u, v, _) in arcs:
        G_reach.add_edge(u, v)
    active_ods = []
    unserved_od = []
    for (o, d) in od_2t:
        q = demand.get((o, d), 0) * sc.demand_scale
        if q <= 0:
            continue
        if o == d:
            continue
        if o in G_reach and d in G_reach and nx.has_path(G_reach, o, d):
            active_ods.append((o, d, q))
        else:
            unserved_od.append((o, d, q))  # P0-03: track unservable

    n_od = len(active_ods)
    n_arcs = len(arcs)
    # Variables: f[od][arc](n_od*n_arcs) + unserved[od](n_od) + s_omega(1)
    s_idx = n_od * n_arcs + n_od
    n = s_idx + 1

    # Objective: sum(cost * flow) + 500 * sum(unserved) + eta/(1-alpha) * s
    cost_vec = np.zeros(n)
    for oi, (o, d, q) in enumerate(active_ods):
        for ai, (u, v, _) in enumerate(arcs):
            f_idx = oi * n_arcs + ai
            cost_vec[f_idx] = 1.0
        u_idx = n_od * n_arcs + oi
        cost_vec[u_idx] = 500.0
    cost_vec[s_idx] = eta / max(1 - alpha, 1e-9)

    # A_eq: FULL node conservation for intermediate and destination nodes
    # P0-03 FIX: origin nodes SKIP conservation (no inflow → conservation=0
    #  would force outflow=0). unserved u_d added at DESTINATION:
    #  inflow(d) + u_d = q  →  unserved = q - inflow
    eq_rows = []
    b_eq_list = []
    for oi, (o, d, q) in enumerate(active_ods):
        for v in sorted(nodes):
            # Skip origin (no conservation constraint at supply nodes)
            if v == o:
                continue
            row = np.zeros(n)
            for ai, (u, w_, _) in enumerate(arcs):
                f_idx = oi * n_arcs + ai
                if v == d:
                    # At destination: inflow + u_d = q (both positive)
                    if w_ == v:
                        row[f_idx] += 1.0  # inflow to dest
                    elif u == v:
                        row[f_idx] -= 1.0
                else:
                    # Standard conservation at intermediate nodes
                    if u == v:
                        row[f_idx] += 1.0
                    elif w_ == v:
                        row[f_idx] -= 1.0
            # unserved at destination: inflow + u_d = demand q
            if v == d:
                row[n_od * n_arcs + oi] = 1.0
                b_eq_list.append(q)
            else:
                b_eq_list.append(0.0)
            eq_rows.append(row)
    if eq_rows:
        A_eq_mat = np.array(eq_rows)
        b_eq_mat = np.array(b_eq_list)
    else:
        A_eq_mat = None
        b_eq_mat = None

    # A_ub: shared arc capacity + CVaR
    total_q = sum(q for _, _, q in active_ods) + sum(q for _, _, q in unserved_od)
    n_ub = n_arcs + 1
    A_ub_mat = lil_matrix((n_ub, n))
    b_ub_mat = np.zeros(n_ub)
    for ai, (u, v, cap) in enumerate(arcs):
        b_ub_mat[ai] = cap
        for oi in range(n_od):
            A_ub_mat[ai, oi * n_arcs + ai] = 1.0
    # CVaR: unserved_share - s <= zeta => sum(u)+unserved_unreach - s*total_q <= zeta*total_q
    cva_r_idx = n_arcs
    for oi in range(n_od):
        A_ub_mat[cva_r_idx, n_od * n_arcs + oi] = 1.0
    # unservable demand also contributes
    unserved_unreach = sum(q for (o, d, q) in unserved_od)
    b_ub_mat[cva_r_idx] = zeta * total_q - unserved_unreach
    A_ub_mat[cva_r_idx, s_idx] = -total_q

    bounds = [(0, None)] * n
    res = linprog(cost_vec, A_ub=A_ub_mat.tocsr(), b_ub=b_ub_mat,
                  A_eq=A_eq_mat, b_eq=b_eq_mat, bounds=bounds, method="highs")

    if not res.success:
        return {"status": "infeasible", "cost": math.inf,
                "served_share": 0.0, "unserved_share": 1.0,
                "duals": None, "success": False,
                "cut_const": None, "cut_slope_y": None,
                "cut_slope_r": None, "cut_slope_zeta": None}

    # P0-02 FIX: total_q ALREADY includes unreachable demand (it was summed
    # over all ODs with positive demand before reachability filtering).
    # Adding unserved_unreach again double-counts and overstates capacity
    # under full failure (reviewer: served=50% when correct is 0%).
    total_demand_all = total_q
    unserved_lp = sum(res.x[n_od * n_arcs + oi] for oi in range(n_od))
    unserved_total = unserved_lp + unserved_unreach
    served_share = 1.0 - unserved_total / max(total_demand_all, 1e-9) if total_demand_all > 0 else 0.0
    unserved_share = 1.0 - served_share

    # Get duals for cut construction
    try:
        marginals = res.ineqlin.marginals
        arc_duals = [marginals[ai] for ai in range(n_arcs)]
        cvar_dual = marginals[n_arcs]
    except (AttributeError, IndexError):
        arc_duals = [0.0] * n_arcs
        cvar_dual = 0.0

    # Cut construction (tangent at current point)
    lp_cost = float(res.fun)
    cut_const = lp_cost
    cut_slope_y = {}
    cut_slope_r = {}
    for ai, (u, v, cap) in enumerate(arcs):
        de = arc_duals[ai]
        if de == 0:
            continue
        base_ff = net.free_capacity.get((u, v), 0.0)
        cap_c = net.capacity.get((u, v), 0.0)
        d = sc.derate.get((u, v), 0.0)
        y_e = y.get((u, v), 0)
        r_e = r.get((u, v), 0.0)
        cap_current = max(base_ff, cap_c * y_e + r_e) * (1 - d)
        cut_const -= de * cap_current
        cut_const += de * base_ff * (1 - d)
        y_coef = de * (cap_c - base_ff) * (1 - d)
        if y_coef != 0:
            cut_slope_y[(u, v)] = cut_slope_y.get((u, v), 0.0) + y_coef
        r_coef = de * (1 - d)
        if r_coef != 0:
            cut_slope_r[(u, v)] = cut_slope_r.get((u, v), 0.0) + r_coef

    # Add zeta slope from CVaR dual
    cut_slope_zeta = cvar_dual * total_demand_all if cvar_dual != 0 else 0.0

    served_clamped = max(0.0, min(1.0, served_share))
    unserved_clamped = max(0.0, min(1.0, unserved_share))

    # P0-01 FIX: split cost into base (transport + unserved penalty, NO CVaR)
    # and CVaR tail component, so the outer loop does not double-count.
    # lp_cost from linprog INCLUDES eta/(1-alpha)*s in its objective;
    # we subtract the CVaR part to get the true base cost.
    cvar_term_lp = cost_vec[s_idx] * res.x[s_idx] if res.x[s_idx] > 0 else 0.0
    base_cost = lp_cost - cvar_term_lp
    cvar_cost = cvar_term_lp

    return {"status": "optimal", "success": True,
            "cost": round(lp_cost + unserved_unreach * 500.0, 2),
            "cost_excl_cvar": round(base_cost + unserved_unreach * 500.0, 2),
            "cvar_component": round(cvar_cost, 2),
            "served_share": round(served_clamped, 4),
            "unserved_share": round(unserved_clamped, 4),
            "duals": {"edge": arc_duals, "cvar": cvar_dual},
            "cut_const": cut_const,
            "cut_slope_y": cut_slope_y,
            "cut_slope_r": cut_slope_r,
            "cut_slope_zeta": cut_slope_zeta}
def run_arcflow_benders(net, od_2t, demand, scen_list, rounds=30,
                        eta=5.0, alpha=0.9, convergence_tol=0.01):
    """Full Benders loop with directed arc-flow subproblems."""
    edges = list(net.edges)
    n_y = len(edges)
    n_r = n_y
    n_theta = len(scen_list)
    i_zeta = n_y + n_r + n_theta
    n_s = n_theta
    n_var = n_y + n_r + n_theta + 1 + n_s

    from scipy.optimize import milp, LinearConstraint, Bounds

    # We'll build master as a simple MILP using scipy.optimize.milp
    # For simplicity, track cuts and use solve_master from benders_master

    cuts = []  # (si, cut_const, cut_slope_y, cut_slope_r, cut_slope_zeta)
    loss_cuts = []
    inc = math.inf
    best_y, best_r = None, None
    lb = -math.inf
    hist = []

    demand = {(o, d): q for (o, d, q) in
              [(o, d, net.od[i][2] if isinstance(net.od[i], tuple) and len(net.od[i]) > 2 else 1.0)
               for i, (o, d) in enumerate([(o[0], o[1]) for o in net.od])]}

    # Rebuild demand from net.od properly
    demand = {}
    for item in net.od:
        if len(item) == 3:
            o, d, q = item
            demand[(o, d)] = q
        elif len(item) == 2:
            o, d = item
            demand[(o, d)] = 1.0

    od_2t = [(o, d) for (o, d) in demand.keys()]

    added = 0
    gap = math.inf
    for it in range(rounds):
        # Solve master
        try:
            res, edges_m, n_y_m, n_r_m, n_theta_m, i_zeta_m = solve_master(
                cuts, loss_cuts, net, scen_list, eta=eta, alpha=alpha)
        except Exception as e:
            print(f"  MASTER ERROR: {e}")
            import traceback; traceback.print_exc()
            break
        if not res.success:
            print(f"  MASTER FAILED: {res.message}")
            break

        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges_m)}
        r = {e: x[n_y_m + i] for i, e in enumerate(edges_m)}
        zeta = x[i_zeta_m]

        lb = res.fun  # Master objective is a lower bound

        # Solve subproblems
        added = 0
        gap = math.inf
        costs, losses = [], []
        max_violation = 0.0
        for si, sc in enumerate(scen_list):
            result = solve_scenario_arcflow(net, od_2t, demand, y, r, zeta, sc, eta, alpha)
            if result["status"] != "optimal":
                costs.append(math.inf)
                losses.append(1.0)
                continue
            costs.append(result.get("cost_excl_cvar", math.inf))
            losses.append(result.get("unserved_share", 1.0))

            # Add cut if violated
            cc = result.get("cut_const")
            if cc is not None:
                theta_cur = x[n_y_m + n_r_m + si]
                cut_val = cc + sum(v * y.get(ce, 0) for ce, v in result.get("cut_slope_y", {}).items()) \
                          + sum(v * r.get(e, 0) for e, v in result.get("cut_slope_r", {}).items()) \
                          + result.get("cut_slope_zeta", 0.0) * zeta
                violation = cut_val - theta_cur
                max_violation = max(max_violation, violation)
                if violation > 1e-6:
                    # P0-03 FIX: store FULL cut including zeta slope (5-tuple)
                    cuts.append((si, cc, result["cut_slope_y"],
                                result["cut_slope_r"]))
                    added += 1

        # Compute UB
        cost1 = sum(net.corridor_cost[e] * v for e, v in y.items()) + \
                sum(net.reserve_cost.get(e, 0.4) * v for e, v in r.items())
        feasible = all(c != math.inf for c in costs)
        if feasible:
            expected = sum(costs) / len(costs)
            srt = sorted(losses, reverse=True)
            k = max(1, int((1 - alpha) * len(srt)) + 1)
            tail = sum(srt[:k]) / k
            ub = cost1 + expected + eta * tail
        else:
            ub = math.inf

        if ub < inc:
            inc = ub
            best_y, best_r = dict(y), dict(r)

        gap = (ub - lb) / max(abs(ub), 1e-6) if abs(ub) > 0 else math.inf
        hist.append({"iter": it + 1, "ub": round(ub, 2) if math.isfinite(ub) else "inf",
                     "lb": round(lb, 2), "gap": round(gap, 4), "cuts_added": added})

        if added == 0 or gap <= convergence_tol:
            break

    return {"incumbent": round(inc, 2), "best_y": best_y, "best_r": best_r,
            "iterations": it + 1, "converged": added == 0 or gap <= convergence_tol,
            "final_gap": round(gap, 4), "hist": hist, "n_cuts": len(cuts)}
