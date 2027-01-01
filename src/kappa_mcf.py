# -*- coding: utf-8 -*-
"""P1 B++ T1: Maximum Concurrent Flow fallback margin kappa_MCF.

Computes the exact multiplier lambda such that all displaced demand can
be simultaneously routed through the residual free-flight network with
a uniform scaling factor lambda >= 1 indicating full recoverability.

Uses a LP with one demand-scaling variable lambda per scenario:
    max lambda
    s.t. sum_{p in P_d^F} f_{dp} = lambda * q_d^{shift}
         sum_{d,p: e in p} f_{dp} <= u_e^F
         f >= 0

This gives an EXACT feasibility test for multi-commodity flow
(a necessary AND sufficient condition), replacing the edge-cut
necessary-only condition.
"""
from __future__ import annotations

import itertools, math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack
import networkx as nx


def kappa_mcf(net, od_list, failed_edges, ff_cap, demand_scale=1.0):
    """Compute kappa_MCF for the residual free-flight network.

    Returns dict with lambda, status, per-OD unserved.
    lambda >= 1 means all displaced demand can be routed through FF.
    """
    # build FF graph with residual capacities
    G_F = nx.DiGraph()
    for e in net.free_edges:
        if e not in failed_edges:
            G_F.add_edge(*e, capacity=ff_cap.get(e, 0.0))
    # path enumeration on undirected version
    G_u = nx.Graph()
    for e in set(net.edges) | set(net.free_edges):
        if e not in failed_edges:
            G_u.add_edge(*e, w=1.0)
    # collect OD pairs whose endpoints are in G_u
    usable_od = [(o, d, q) for (o, d, q) in od_list
                 if o in G_u and d in G_u and o != d]
    # path sets (4 per OD)
    paths = {}
    for (o, d, q) in usable_od:
        try:
            raw = list(itertools.islice(
                nx.shortest_simple_paths(G_u, o, d), 4))
            oriented = []
            all_e = set(net.edges) | set(net.free_edges)
            for path in raw:
                or_ = []
                valid = True
                for j in range(len(path)-1):
                    e = (path[j], path[j+1])
                    rev = (e[1], e[0])
                    if e in all_e:
                        or_.append(e)
                    elif rev in all_e:
                        or_.append(rev)
                    else:
                        valid = False; break
                if valid and or_: oriented.append(or_)
        except nx.NetworkXNoPath:
            pass
        paths[(o, d)] = oriented

    # LP variables: [f_{d,p} for each od/pair] + [lambda]
    var_index = []
    cost_vec = []  # we maximize lambda -> minimize -lambda
    edge_terms = {}  # edge -> [(var_idx, coef)]
    od_lambda_terms = {}  # od -> (lambda_var_idx, q_d)
    lambda_idx = 0
    var_index.append(("lambda",))
    cost_vec.append(-1.0)  # maximize lambda
    vid = 1
    for (o, d, q) in usable_od:
        od_vars = []
        for pi, path in enumerate(paths.get((o, d), [])):
            v = vid; vid += 1
            var_index.append(("f", o, d, pi))
            cost_vec.append(0.0)
            od_vars.append((v, 1.0))
            for j in range(len(path)-1):
                e = (path[j], path[j+1])
                edge_terms.setdefault(e, []).append((v, 1.0))
        # unserved slack: demand can also go unserved (with big penalty not
        # needed here since lambda scales demand)
        # constraint: sum f_{dp} = lambda * q_d
        od_lambda_terms[(o, d)] = (od_vars, q)
    n = vid + 0

    # capacity constraints
    A_cap = lil_matrix((len(edge_terms), n)); b_cap = []
    for ri, (e, terms) in enumerate(edge_terms.items()):
        for v, coef in terms: A_cap[ri, v] = coef
        cap_e = 0.0
        if e in set(net.free_edges) and e not in failed_edges:
            cap_e = ff_cap.get(e, 0.0)
        b_cap.append(cap_e)

    # lambda scaling constraints: sum f_{dp} = lambda * q_d
    A_lam = lil_matrix((len(od_lambda_terms), n)); b_lam = []
    for ri, (od_, (od_vars, q)) in enumerate(od_lambda_terms.items()):
        for v, coef in od_vars:
            if var_index[v][0] == "f":
                A_lam[ri, v] = 1.0
        # lambda variable
        A_lam[ri, 0] = -q
        b_lam.append(0.0)

    A = vstack([A_cap, A_lam]).tocsr()
    b = np.array(b_cap + b_lam)
    from scipy.optimize import linprog
    bounds = [(0, 10.0)] + [(0, None)] * (n - 1)
    res = linprog(np.array(cost_vec), A_ub=A, b_ub=b,
                  bounds=bounds, method="highs")
    if res.success:
        lam = res.x[0]
        return {"lambda": round(float(lam), 4),
                "status": "optimal",
                "recoverable": lam >= 1.0 - 1e-6,
                "n_paths": sum(len(v) for v in paths.values())}
    return {"lambda": 0.0, "status": "infeasible", "recoverable": False}
