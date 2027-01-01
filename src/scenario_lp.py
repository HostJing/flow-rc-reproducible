# -*- coding: utf-8 -*-
"""Scenario LP with FIXED path sets and duals -- the Benders subproblem.

Key design (W2): paths are enumerated ONCE on the full candidate+FF graph
so the LP stays a valid relaxation for every y. Capacity of each edge is
an affine function of the first-stage decisions:

    corridor e : cap_e(y, r) = (u_e^C * y_e + r_e) * (1 - derate_e)
    free    e  : cap_e(y)     = (base_e - sum_{ce shares e} u_ce * y_ce)
                                * (1 - derate_e)          [affine in y]

so LP duals translate directly into valid Benders optimality cuts:

    theta_omega >= const_omega + sum_e slope_y(e,omega) * y_e
                              + sum_e slope_r(e,omega) * r_e

(affine capacity dropped from the cut keeps it conservative when the
true capacity max(0, affine) is larger).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, vstack

BIG_M = 500.0
K_PATHS = 6


@dataclass
class SubproblemData:
    """Pre-computed once per (network, scenario) pair."""
    paths: dict[tuple[str, str], list[list[tuple[str, str]]]]
    edge_rows: list[tuple[str, str]]                 # capacity rows (edge)
    base_caps: dict[tuple[str, str], float]          # constant part
    y_slopes: dict[tuple[str, str], dict[tuple[str, str], float]]  # edge -> {ce: slope}
    r_slopes: dict[tuple[str, str], float]           # edge -> slope on r_e
    demand: dict[tuple[str, str], float]
    od_list: list[tuple[str, str]]


def build_subproblem(net, od_subset, k_paths: int = K_PATHS) -> SubproblemData:
    """Enumerate path sets and record capacity affine structure."""
    # Airspace is bidirectional in practice (no one-way streets in the sky):
    # enumerate paths on the undirected projection, then re-orient each hop
    # to a directed edge (both (u,v) and (v,u) carry the same cell pair).
    Gu = nx.Graph()
    for e in set(net.edges) | set(net.free_edges):
        Gu.add_edge(e[0], e[1], w=1.0)
    edge_set = set(net.edges) | set(net.free_edges)
    directed_pair = {}
    for (u, v) in edge_set:
        directed_pair.setdefault(frozenset((u, v)), (u, v))
    paths = {}
    for (o, dst, _q) in od_subset:
        if o not in Gu or dst not in Gu:
            paths[(o, dst)] = []
            continue
        try:
            raw = list(itertools.islice(
                nx.shortest_simple_paths(Gu, o, dst, weight="w"), k_paths))
        except nx.NetworkXNoPath:
            paths[(o, dst)] = []
            continue
        oriented = []
        for path in raw:
            or_ = []
            for j in range(len(path) - 1):
                e = (path[j], path[j + 1])
                if e in edge_set:
                    or_.append(e)
                else:
                    or_.append((e[1], e[0]))
            oriented.append(or_)
        paths[(o, dst)] = oriented

    edge_rows = sorted(set(net.edges) | set(net.free_edges))
    base_caps, y_slopes, r_slopes = {}, {}, {}

    # Corridor edges and free-flight edges that OVERLAP must be MERGED:
    # one physical segment = one capacity row whose capacity is
    #     cap_e(y, r) = base_FF_e - shared_congestion_from_other_corridors
    #                   + (u^C_e - base_FF_e) * y_e + r_e
    # i.e. activating the corridor on segment e *upgrades* it from the
    # free-flight baseline to the structured capacity (y_e coefficient is
    # POSITIVE), while other corridors activated on *distinct* segments
    # that share this segment's airspace reduce it (negative cross terms).
    for e in net.edges:
        base_caps[e] = net.free_capacity.get(e, 0.0)
        y_slopes[e] = {e: net.capacity[e] - net.free_capacity.get(e, 0.0)}
        r_slopes[e] = 1.0
    for e in net.free_edges:
        if e in y_slopes:
            continue                      # corridor row already owns this edge
        base_caps[e] = net.free_capacity[e]
        y_slopes[e] = {ce: -net.capacity[ce]
                       for ce in net.edges if _shares_airspace(ce, e)}
        r_slopes[e] = 0.0

    demand = {(o, dst): q for (o, dst, q) in od_subset}
    return SubproblemData(paths, edge_rows, base_caps, y_slopes, r_slopes,
                          demand, list(demand))


def _shares_airspace(corridor_edge, free_edge) -> bool:
    """Conservative sharing test: same directed edge (exact cell-pair overlap).
    Endpoint-only coincidence over-penalises the free-flight envelope and
    zeroed out the whole residual network in the toy case."""
    return bool(corridor_edge == free_edge)


def solve_scenario_lp(net, sp: SubproblemData, y: dict[tuple[str, str], int],
                      r: dict[tuple[str, str], float], sc) -> dict:
    """Solve one scenario LP for given (y, r); return cost, duals, service."""
    # variable blocks: path flow vars + one unserved var per OD
    var_index, cost_vec = [], []
    od_vars = {}
    edge_flow_terms = {}   # edge -> [(var, coef)]
    unservable = []                       # NoPath ODs: structurally disconnected
    active = {e for e, v in y.items() if v}    # activated corridors
    for od in sp.od_list:
        o, dst = od
        q = sp.demand[od]
        fvars = []
        if not sp.paths.get(od):
            unservable.append(od)
            continue
        for pi, path in enumerate(sp.paths.get(od)):
            # path is an EDGE LIST (re-oriented in build_subproblem)
            active_set = active
            w = sum(0.3 if e in active_set else 1.0 for e in path)
            vid = len(var_index)
            var_index.append(("f", od, pi))
            cost_vec.append(w)
            fvars.append(vid)
            for e in path:
                edge_flow_terms.setdefault(e, []).append((vid, 1.0))
        uid = len(var_index)
        var_index.append(("u", od))
        cost_vec.append(BIG_M)
        fvars.append(uid)
        od_vars[od] = fvars

    n = len(var_index)
    # capacity rows (edge) -- RHS affine in (y, r)
    A_edge = lil_matrix((len(sp.edge_rows), n))
    b_edge = []
    for ri, e in enumerate(sp.edge_rows):
        for vid, coef in edge_flow_terms.get(e, []):
            A_edge[ri, vid] = coef
        # RHS: base + y-slopes·y + r-slope·r  (constant part here; slopes go
        # into the cut). Failed edges: base 0 and zero slopes -> row forces 0 flow.
        d = sc.derate.get(e, 0.0)
        # P0-03 FIX: fully failed edge (in failed_edges) has ZERO capacity
        # regardless of y_e activation -- failure overrides design
        if e in sc.failed_edges:
            b_edge.append(0.0)
            continue
        base = sp.base_caps[e] * (1.0 - d)
        ys = {ce: sl * (1.0 - d) for ce, sl in sp.y_slopes.get(e, {}).items()}
        rs = sp.r_slopes.get(e, 0.0) * (1.0 - d)
        rhs = base + sum(v * y.get(ce, 0) for ce, v in ys.items()) + rs * r.get(e, 0.0)
        b_edge.append(max(0.0, rhs))
    # demand rows: -sum(served+unserved) <= -q   (forces service)
    A_od = lil_matrix((len(sp.od_list), n))
    b_od = []
    for ri, od in enumerate(sp.od_list):
        if od in unservable:
            b_od.append(0.0)              # disconnected: no service row
            continue
        q = sp.demand[od] * sc.demand_scale
        for vid in od_vars[od]:
            A_od[ri, vid] = -1.0
        b_od.append(-q)

    A = vstack([A_edge, A_od]).tocsr()
    b = np.array(b_edge + b_od)
    res = linprog(c=np.array(cost_vec), A_ub=A, b_ub=b,
                  bounds=[(0.0, None)] * n, method="highs")
    if not res.success:
        return {"success": False, "cost": float("inf"), "served_share": 0.0,
                "duals": None, "unserved_share": 1.0}

    marg = res.ineqlin.marginals        # <=0 for binding rows (min problem)
    n_e = len(sp.edge_rows)
    dual_e = marg[:n_e]                 # capacity rows
    dual_d = marg[n_e:]                 # demand rows (<= -q form)

    total_q = sum(sp.demand[od] * sc.demand_scale
                  for od in sp.od_list if od not in unservable)
    unserved_total = sum(res.x[vids[-1]] for vids in od_vars.values())
    served_share = 1.0 - unserved_total / total_q if total_q > 0 else 1.0

    # ---- Benders optimality cut coefficients -------------------------------
    # theta >= const + sum_ce slope_y(ce) * y_ce + sum_e slope_r(e) * r_e
    # const = sum_e dual_e * (base part incl y-independent) + sum_d dual_d * (-q)
    #   (y-dependent parts move into slopes)
    const = 0.0
    slope_y = {}
    slope_r = {}
    for ri, e in enumerate(sp.edge_rows):
        de = dual_e[ri]
        d = sc.derate.get(e, 0.0)
        const += de * (sp.base_caps[e] * (1.0 - d))
        for ce, sl in sp.y_slopes.get(e, {}).items():
            slope_y[ce] = slope_y.get(ce, 0.0) + de * sl * (1.0 - d)
        sr = sp.r_slopes.get(e, 0.0)
        if sr:
            slope_r[e] = slope_r.get(e, 0.0) + de * sr * (1.0 - d)
    for ri, od in enumerate(sp.od_list):
        if od in unservable:
            continue
        q = sp.demand[od] * sc.demand_scale
        const += dual_d[ri] * (-q)

    return {"success": True, "cost": float(res.fun),
            "served_share": served_share,
            "unserved_share": 1.0 - served_share,
            "cut_const": float(const),
            "cut_slope_y": {k: float(v) for k, v in slope_y.items()},
            "cut_slope_r": {k: float(v) for k, v in slope_r.items()},
            "duals": {"edge": dual_e.tolist(), "demand": dual_d.tolist()},
            "n_vars": n, "unservable": unservable}
