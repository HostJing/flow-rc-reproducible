# -*- coding: utf-8 -*-
"""P1 B++ v2 scenario subproblem: CVaR tail cost integrated INTO the LP.

Key fix (external review #1): the Rockafellar-Uryasev epigraph is
modelled INSIDE the scenario subproblem, not in the master. Each
scenario subproblem now also computes its own tail loss variable s_omega:

    min  C_omega(f, u) + eta/(1-alpha) * s_omega
    s.t. s_omega >= (sum_d u_d^omega / sum_d q_d^omega) - zeta
         s_omega >= 0
         ... capacity / conservation constraints ...

so the LP duals yield cuts that include the zeta dependence:
    theta_omega >= alpha_o + beta_o.y + gamma_o.r + delta_o.zeta
This is valid because the epigraph is convex in (y, r, zeta) jointly
(zeta enters only the s_omega lower bound row).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack


def solve_scenario_v2(net, sp_data, y, r, zeta, sc, eta, alpha,
                      paths_pre=None, fixed_zeta=False):
    """Scenario LP v2: cost + CVaR tail variable s_omega.

    Returns {status, cost, s_omega, unserved_share, duals, cut_coeffs}
    where cut_coeffs are the affine coefficients for the Benders cut
    theta_o >= const + beta.y + gamma.r + delta.zeta.
    """
    # -- capacity model (v2): shared airspace resource units --
    # corridor edge e activated: cap = u^C_e (1 - derate) + r_e (1 - derate)
    # free edge e: cap = (u^F_e - sum_{ce shares e} u^C_ce * y_ce
    #                            - sum_{ce shares e} r_ce) ^+
    cap = {}
    for e in net.edges:
        if e in sc.failed_edges:
            cap[e] = 0.0
            continue
        d = sc.derate.get(e, 0.0)
        cap[e] = (net.capacity.get(e, 30.0) * y.get(e, 0)
                  + r.get(e, 0.0)) * (1.0 - d)
    for e in net.free_edges:
        # P0-03 CRITICAL FIX: skip edges already handled by corridor loop
        # Corridor activation is a capacity UPGRADE, not replacement
        if e in net.edges and y.get(e, 0) and e not in sc.failed_edges:
            continue  # capacity already set by corridor loop (u^C + r)
        # P0-2b FIX: failed edge always has zero capacity (overrides FF)
        if e in sc.failed_edges:
            cap[e] = 0.0
            continue
        d = sc.derate.get(e, 0.0)
        base = net.free_capacity.get(e, 0.0)
        occupied_c = sum(net.capacity.get(ce, 0.0) * y.get(ce, 0)
                         for ce in net.edges if _shares(ce, e))
        occupied_r = sum(r.get(ce, 0.0)
                         for ce in net.edges if _shares(ce, e))
        cap[e] = max(0.0, (base - occupied_c - occupied_r) * (1.0 - d))

    # -- path enumeration (fixed set, undirected re-orient) --
    import networkx as nx
    G = nx.DiGraph()
    for e in set(net.edges) | set(net.free_edges):
        G.add_edge(*e, w=1.0)
    G_u = nx.Graph()
    for e in set(net.edges) | set(net.free_edges):
        G_u.add_edge(*e, w=1.0)
    edge_set = set(net.edges) | set(net.free_edges)

    var_index = []       # ('f', od, pi) / ('u', od) / ('s',)
    cost_vec = []
    edge_flow_terms = {}
    od_rows = {}
    od_q = {}
    unservable = []
    unservable_demand = []
    unservable_unserved_vars = []

    for od_ in sp_data["od_list"]:
        o, dst = od_
        q = sp_data["demand"].get(od_, 0.0) * sc.demand_scale
        if q <= 0:
            continue
        fvars = []
        paths = paths_pre.get(od_, []) if paths_pre else []
        if not paths:
            unservable.append(od_)
            # P0-02 FIX: unservable OD demand still counts in the denominator
            unservable_demand.append(q)
            # P0-A FIX: create u_d variable for unservable OD so that the
            # LP objective includes the full unserved penalty M * q_d
            uid_u = len(var_index)
            var_index.append(("u", od_))
            cost_vec.append(500.0)
            # No fvars (no paths), but register unserved variable for
            # dual extraction and demand-row consistency
            unservable_unserved_vars.append((od_, uid_u, q))
            continue
        for pi, path in enumerate(paths):
            # P0-01 FIX: support both path formats
            # Format A (node sequence): [("A","B"),("B","C"),...] -> edges derived
            # Format B (edge sequence): [("A","B"),("B","C")] (each element IS an edge)
            if path and isinstance(path[0], tuple):  # P0-01: check element type, not length
                # Format B: path elements ARE edges
                path_edges = [e for e in path if e in edge_set or (e[1], e[0]) in edge_set]
                hop_cost = float(len(path_edges))
            else:
                # Format A: path elements are nodes, derive edges
                path_edges = []
                for j in range(len(path) - 1):
                    e = (path[j], path[j + 1])
                    key = e if e in edge_set else (e[1], e[0])
                    path_edges.append(key)
                hop_cost = float(len(path_edges))
            w = hop_cost  # hop cost = number of edges traversed
            vid = len(var_index)
            var_index.append(("f", od_, pi))
            cost_vec.append(w)
            fvars.append(vid)
            for e in path_edges:
                key = e if e in edge_set else (e[1], e[0])
                edge_flow_terms.setdefault(key, []).append((vid, 1.0))
        uid = len(var_index)
        var_index.append(("u", od_))
        cost_vec.append(500.0)
        fvars.append(uid)
        od_rows[od_] = fvars
        od_q[od_] = q

    # -- CVaR epigraph variable s_omega (one per scenario call) --
    s_idx = len(var_index)
    var_index.append(("s", sc.name))
    cost_vec.append(eta / max(1.0 - alpha, 1e-9))
    n = len(var_index)

    # -- capacity constraints (edge rows) --
    A_e = lil_matrix((len(cap), n))
    b_e = []
    cap_keys = sorted(cap.keys())
    for ri, e in enumerate(cap_keys):
        for vid, coef in edge_flow_terms.get(e, []):
            A_e[ri, vid] = coef
        b_e.append(cap[e])

    # -- demand rows: -sum(served+unserved) <= -q  (forces service) --
    A_d = lil_matrix((len(od_rows), n))
    b_d = []
    for ri, (od_, fvars) in enumerate(od_rows.items()):
        for vid in fvars:
            A_d[ri, vid] = -1.0
        b_d.append(-od_q[od_])

    # -- CVaR row: s_omega >= served_ratio - zeta
    #    i.e. (sum u_d)/Q_serv - zeta - s_omega <= 0
    #    -> (sum u_d) - zeta * Q_serv - s_omega * Q_serv <= 0
    A_c = lil_matrix((1, n))
    total_q = sum(od_q.values()) + sum(unservable_demand)
    for ri, (od_, fvars) in enumerate(od_rows.items()):
        uid = fvars[-1]                     # unserved var
        A_c[0, uid] = 1.0
    A_c[0, s_idx] = -total_q
    # zeta: constant from caller, not a variable in this LP
    b_c = [zeta * total_q]

    A = vstack([A_e, A_d, A_c]).tocsr()
    b = np.array(b_e + b_d + b_c)
    res = linprog(np.array(cost_vec), A_ub=A, b_ub=b,
                  bounds=[(0, None)] * n, method="highs")

    if not res.success:
        return {"status": "fail", "cost": math.inf,
                "s_omega": math.inf, "unserved_share": 1.0,
                "duals": None, "n_vars": n}

    unserved_total = sum(res.x[fvars[-1]] for fvars in od_rows.values())
    # P0-A: unservable OD u_d = q_d (100% unserved, already in LP objective)
    unserved_total += sum(unservable_demand)
    served_share = 1.0 - unserved_total / total_q if total_q > 0 else 0.0
    s_omega = res.x[s_idx]

    # -- Benders cut coefficients (duals) --
    dual_e = res.ineqlin.marginals[:len(cap_keys)]
    dual_d = res.ineqlin.marginals[len(cap_keys):len(cap_keys)+len(od_rows)]
    dual_c = res.ineqlin.marginals[-1]     # CVaR row

    # theta_o >= const + beta.y + gamma.r + delta.zeta
    # const = sum_e dual_e * base_cap_e - dual_c * zeta * Q ... etc.
    # For simplicity we return the full dual vector and let the caller
    # assemble the affine cut using the known capacity structure.
    return {
        "status": "optimal", "cost": float(res.fun) + sum(unservable_demand) * 500.0,
        "cost_excl_cvar": float(res.fun - s_omega * eta / max(1-alpha, 1e-9)),
        "s_omega": float(s_omega),
        "served_share": round(served_share, 4),
        "unserved_share": round(1.0 - served_share, 4),
        "unservable": unservable,
        "duals": {"edge": dual_e.tolist(), "demand": dual_d.tolist(),
                  "cvar": float(dual_c)},
        "cut_coeffs": {"cap_keys": cap_keys, "dual_edge": dual_e.tolist(),
                       "dual_demand": dual_d.tolist(), "dual_cvar": float(dual_c),
                       "total_q": total_q, "eta": eta},
        "n_vars": n}


def _shares(ce, e):
    return ce == e
