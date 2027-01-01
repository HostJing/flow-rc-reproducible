# -*- coding: utf-8 -*-
"""P0-04 FINAL: kappa_MCF via strict multi-commodity flow LP.

Correct formulation:
    max lambda
    s.t.  sum_{p in P_d} f_dp = lambda * q_d^shift     for each OD d  (A_eq)
          sum_{d, p: e in p} f_dp <= u_e^F             for each edge e (A_ub)
          f >= 0, lambda >= 0

Key fixes:
  - Edge capacity lookup uses normalised (sorted tuple) key
  - Per-OD demand scaling uses A_eq (equality), not A_ub (inequality)
  - lambda has upper bound to prevent unbounded
"""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack
import networkx as nx
import itertools


def kappa_mcf_v3(net, od_3t, failed_edges, ff_cap, demand_scale=1.0, n_paths=4):
    all_e = set(net.edges) | set(net.free_edges)
    # residual FF graph (undirected for path enumeration)
    G_u = nx.Graph()
    for e in all_e:
        if e not in failed_edges:
            G_u.add_edge(*e, w=1.0)

    # normalise edge key: sorted tuple
    def norm_e(e):
        return tuple(sorted(e))

    # FF capacity lookup (bidirectional)
    def get_cap(e):
        for d in [e, (e[1], e[0])]:
            if d in failed_edges:
                return 0.0
        for d in [e, (e[1], e[0])]:
            if d in ff_cap:
                return ff_cap[d]
        return 0.0

    # path enumeration per OD
    paths = {}
    for (o, d, q) in od_3t:
        if q <= 0:
            continue
        if o not in G_u or d not in G_u or o == d:
            paths[(o, d)] = []
            continue
        try:
            raw = list(itertools.islice(
                nx.shortest_simple_paths(G_u, o, d), n_paths))
            oriented = []
            for path in raw:
                or_ = []
                valid = True
                for j in range(len(path) - 1):
                    e = (path[j], path[j + 1])
                    ne = tuple(sorted(e))
                    if ne not in failed_edges:
                        or_.append(e)
                    else:
                        valid = False
                        break
                if valid and or_:
                    oriented.append(or_)
        except nx.NetworkXNoPath:
            pass
        paths[(o, d)] = oriented

    # LP variables: [lambda] + [f_{d,p} for each od/path pair]
    var_index = [("lambda",)]
    cost_vec = [-1.0]  # max lambda
    edge_terms = {}  # normalised edge -> [(var_idx, 1.0)]
    od_eq_data = []  # (od_key, [f_var_indices], q_d)

    for (o, d, q) in od_3t:
        if q <= 0:
            continue
        od_vars = []
        for pi, path in enumerate(paths.get((o, d), [])):
            v = len(var_index)
            var_index.append(("f", o, d, pi))
            cost_vec.append(0.0)
            od_vars.append(v)
            for e in path:  # path elements are already edges (node pairs)
                edge_terms.setdefault(e, []).append((v, 1.0))
        od_eq_data.append(((o, d), od_vars, q * demand_scale))

    n = len(var_index)

    # A_ub: edge capacity constraints
    edge_keys = list(edge_terms.keys())
    A_cap = lil_matrix((len(edge_keys), n))
    b_cap = np.zeros(len(edge_keys))
    for ri, ne in enumerate(edge_keys):
        for v, coef in edge_terms[ne]:
            A_cap[ri, v] = coef
        b_cap[ri] = get_cap(ne)

    # A_eq: per-OD demand scaling
    A_eq = lil_matrix((len(od_eq_data), n))
    b_eq = np.zeros(len(od_eq_data))
    for ri, ((o, d), od_vars, q) in enumerate(od_eq_data):
        for v in od_vars:
            A_eq[ri, v] = 1.0
        A_eq[ri, 0] = -q  # lambda coefficient
        # b_eq = 0: sum(f) = lambda * q

    A_ub_csr = A_cap.tocsr()
    A_eq_csr = A_eq.tocsr()

    bounds = [(0, 10.0)] + [(0, None)] * (n - 1)
    res = linprog(np.array(cost_vec), A_ub=A_ub_csr, b_ub=b_cap,
                  A_eq=A_eq_csr, b_eq=b_eq, bounds=bounds, method="highs")

    if res.success:
        lam = float(res.x[0])
        return {"lambda": round(lam, 4), "recoverable": lam >= 1.0 - 1e-6,
                "status": "optimal", "n_vars": n,
                "n_edges_constrained": len(edge_keys),
                "n_od_constrained": len(od_eq_data)}
    return {"lambda": 0.0, "recoverable": False, "status": "infeasible"}
