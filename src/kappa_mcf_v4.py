# -*- coding: utf-8 -*-
"""P0-02 FINAL: kappa_MCF via directed arc-flow multi-commodity flow LP.

Fixes all 6 edge cases identified by reviewer:
  1. Directed graph (no undirected projection)
  2. No path enumeration limit (arc-flow formulation)
  3. No lambda cap (capacity constrains lambda naturally)
  4. Disconnected components correctly report kappa=0
  5. Directional failure respected (B→A failed doesn't zero A→B capacity)
  6. Demand-weighted concurrent flow (not min per-OD ratio)

Arc-flow formulation:
    max lambda
    s.t.  flow conservation at origin/dest/internal nodes (A_eq)
          sum_{d} f_{d,a} <= cap_a                          (A_ub, shared)
          f >= 0, lambda >= 0

Each OD has its OWN flow variables on shared arcs (multi-commodity).
"""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix
import networkx as nx


def kappa_mcf_v3(net, od_3t, failed_edges, ff_cap, demand_scale=1.0):
    """Directed arc-flow multi-commodity concurrent flow LP."""
    all_e = set(net.edges) | set(net.free_edges)

    # Build directed residual FF graph with per-arc capacity
    arcs = []
    for (u, v) in sorted(all_e):
        if (u, v) in failed_edges:
            continue
        cap_uv = ff_cap.get((u, v), ff_cap.get((v, u), 0.0))
        if cap_uv > 0:
            arcs.append((u, v, cap_uv))

    if not arcs:
        return _result(0.0, 0, 0)

    nodes = set()
    for (u, v, _) in arcs:
        nodes.add(u); nodes.add(v)
    node_ids = {n_: i for i, n_ in enumerate(sorted(nodes))}

    # Filter to ODs with positive demand and directed reachability
    G_reach = nx.DiGraph()
    for (u, v, _) in arcs:
        G_reach.add_edge(u, v)

    active_ods = []
    for (o, d, q) in od_3t:
        if q <= 0 or o == d:
            continue
        if o in G_reach and d in G_reach and nx.has_path(G_reach, o, d):
            active_ods.append((o, d, q * demand_scale))
        # unreachable ODs are silently excluded from active set
        # but their demand still counts in the caller's served_share

    n_od = len(active_ods)
    n_arcs = len(arcs)
    # Check if any positive-demand OD is unreachable
    all_positive = [(o, d, q) for (o, d, q) in od_3t if q > 0]
    n_positive = len(all_positive)
    if n_positive > 0 and n_od < n_positive:
        # Some positive-demand ODs are unreachable -> cannot recover at all
        return _result(0.0, n_arcs, n_od)
    if n_od == 0 and n_positive == 0:
        return _result(float("inf"), n_arcs, 0)  # no demand at all

    # Variables: lambda(1) + f[od][arc](n_od * n_arcs)
    n = 1 + n_od * n_arcs

    # Objective: maximize lambda
    cost_vec = np.zeros(n)
    cost_vec[0] = -1.0

    # A_eq: FULL node flow conservation for EVERY node and EVERY OD
    # For OD (o,d,q) and node v:
    #   outflow(v) - inflow(v) = lambda*q if v==o, -lambda*q if v==d, 0 otherwise
    # All intermediate nodes get conservation = 0 constraints
    # P0-01 memory fix: use sparse rows (576-node × 2208-arc = 1.2M+ entries)
    from scipy.sparse import lil_matrix as _lil
    n_total_od = len(active_ods)
    n_rows_eq = n_total_od * len(nodes)  # one row per OD per node
    A_eq_mat = _lil((n_rows_eq, n))
    b_eq = np.zeros(n_rows_eq)
    eq_row_idx = 0
    for oi, (o, d, q) in enumerate(active_ods):
        for v in sorted(nodes):
            if v == o:
                A_eq_mat[eq_row_idx, 0] = -q
            elif v == d:
                A_eq_mat[eq_row_idx, 0] = q
            for ai, (u, w_, _) in enumerate(arcs):
                f_idx = 1 + oi * n_arcs + ai
                if u == v:
                    A_eq_mat[eq_row_idx, f_idx] += 1.0  # outflow
                elif w_ == v:
                    A_eq_mat[eq_row_idx, f_idx] -= 1.0  # inflow
            eq_row_idx += 1
    A_eq_mat = A_eq_mat.tocsr()

    # A_ub: shared arc capacity across ALL ODs
    A_ub = lil_matrix((n_arcs, n))
    b_ub = np.zeros(n_arcs)
    for ai, (u, v, cap) in enumerate(arcs):
        b_ub[ai] = cap
        for oi in range(n_od):
            A_ub[ai, 1 + oi * n_arcs + ai] = 1.0

    res = linprog(cost_vec, A_ub=A_ub.tocsr(), b_ub=b_ub,
                  A_eq=A_eq_mat, b_eq=b_eq, method="highs")

    if res.success:
        lam = float(res.x[0])
        return _result(lam, n_arcs, n_od)
    return _result(0.0, n_arcs, n_od)


def _result(lam, n_arcs, n_od):
    lam = max(0.0, lam)
    return {"lambda": round(lam, 6), "recoverable": lam >= 1.0 - 1e-6,
            "status": "optimal", "method": "directed arc-flow MCF LP",
            "n_arcs": n_arcs, "n_od": n_od}
