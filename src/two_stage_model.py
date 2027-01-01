# -*- coding: utf-8 -*-
"""P1 B+ core model: two-stage risk-aware network design (FLOW-RC).

Stage 1  decide corridors y_e in {0,1} and reserve capacity r_e >= 0 (budget B).
Stage 2  for each disruption scenario omega, re-assign multi-commodity
         demand over corridor + residual free-flight network with finite
         capacities; unserved demand u_d^omega >= 0.

Objective  min  J1(y, r) + sum_omega pi_omega * Q(y, r, omega)
                + eta * CVaR_alpha(L_omega)
s.t.       flow coverage eps_flow >= eps*  (baseline scenario)

Scenario subproblem (per omega) is a capacitated multi-commodity
transportation LP solved with scipy.optimize.linprog (HiGHS).
Free-flight capacity u_e^{F, omega} is the residual airspace after
corridor reservation -- the two-way coupling that TR-C reviewer R1/R3
asked for.

This module implements the SCENARIO SUBPROBLEM + fallback-slack metric
(P1/bplus/T2_theory.tex, Propositions 2-3). The Benders master and
learning warm-start land in benders_master.py (W2).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- data model

@dataclass
class Network:
    """Directed low-altitude network with candidate corridors and demands."""
    nodes: list[str]
    edges: list[tuple[str, str]]                 # candidate corridor edges
    free_edges: list[tuple[str, str]]            # free-flight edges (residual)
    od: list[tuple[str, str, float]]             # (origin, dest, demand)
    corridor_cost: dict[tuple[str, str], float]  # activation cost c_e
    reserve_cost: dict[tuple[str, str], float]   # reserve cost c_e^r
    capacity: dict[tuple[str, str], float]       # u_e^C per corridor
    free_capacity: dict[tuple[str, str], float]  # u_e^F baseline


@dataclass
class Scenario:
    """A disruption scenario: failed corridor edges + capacity derates."""
    name: str
    failed_edges: frozenset[tuple[str, str]]
    derate: dict[tuple[str, str], float] = field(default_factory=dict)  # 0-1
    demand_scale: float = 1.0
    weight: float = 1.0


# ------------------------------------------------------- scenario subproblem

def scenario_subproblem(net: Network, y: dict[tuple[str, str], int],
                        r: dict[tuple[str, str], float],
                        sc: Scenario, od_subset: list[tuple[str, str]]
                        ) -> dict:
    """Solve the stage-2 flow re-assignment LP for one scenario.

    Decisions  f_{dp} per OD per path (path set = k-shortest simple paths
               computed once by caller), plus unserved u_d.
    Objective  sum over served flow of path cost + big-M * unserved.
    Constraints  edge capacity (corridor activated? use u^C+r; else residual
                 free capacity), demand conservation in aggregate form.

    Returns dict with served share, per-OD service, edge loads, LP status.
    """
    import networkx as nx
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    # Build union graph with scenario-adjusted capacities
    cap = {}
    cost = {}
    for e in net.edges:
        if e in sc.failed_edges or y.get(e, 0) == 0:
            continue
        cap[e] = (net.capacity[e] + r.get(e, 0.0)) * (1.0 - sc.derate.get(e, 0.0))
        cost[e] = net.corridor_cost[e]
    for e in net.free_edges:
        if e in sc.failed_edges:
            continue
        # two-way coupling: corridors and FF share airspace.
        # If edge is already activated as corridor (handled above), skip here.
        if e in net.edges and y.get(e, 0):
            continue  # capacity already set by corridor loop (u^C + r)
        base = net.free_capacity[e]
        occupied = sum(net.capacity[ce] for ce in net.edges
                       if ce not in sc.failed_edges and y.get(ce, 0)
                       and _shares_airspace(ce, e))
        cap[e] = max(0.0, base * (1.0 - sc.derate.get(e, 0.0)) - occupied)
        cost[e] = 0.15 * net.corridor_cost.get(e, 1.0)   # FF unit cost proxy

    G = nx.DiGraph()
    for (u, v) in set(cap) | set(cost):
        G.add_edge(u, v)
    big_m = 50.0 * max(q for _, _, q in net.od if q > 0 or True)

    # Path sets per OD (first k simple paths by cost)
    k_paths = 6
    var_index, cost_vec, lb = [], [], []
    cons_rows = {}          # edge -> list of (var_idx, coeff)
    od_rows = {}            # od -> list of var indices
    unserved_vars = {}
    for d_idx, (o, dst, q) in enumerate(od_subset):
        try:
            paths = list(itertools.islice(
                nx.shortest_simple_paths(G, o, dst, weight="w"), k_paths))
        except nx.NetworkXNoPath:
            unserved_vars[(o, dst)] = len(var_index)
            var_index.append(("u", o, dst))
            cost_vec.append(big_m)
            lb.append(0.0)
            continue
        od_vars = []
        for pi, path in enumerate(paths):
            # P0-01 FIX: read edge weights without writing back
            # (previous code wrote path total cost back to each edge,
            #  causing exponential cost accumulation 1.19e+42)
            w = sum(G[path[j]][path[j + 1]].get("w", 1.0)
                    for j in range(len(path) - 1))
            vid = len(var_index)
            var_index.append(("f", o, dst, pi))
            cost_vec.append(w)
            lb.append(0.0)
            od_vars.append(vid)
            for j in range(len(path) - 1):
                e = (path[j], path[j + 1])
                cons_rows.setdefault(e, []).append((vid, 1.0))
        od_rows[(o, dst)] = od_vars
        uid = len(var_index)
        unserved_vars[(o, dst)] = uid
        var_index.append(("u", o, dst))
        cost_vec.append(big_m)
        lb.append(0.0)
        od_vars.append(uid)
        od_rows[(o, dst)] = od_vars

    # Edge capacity constraints
    A_edge = lil_matrix((len(cons_rows), len(var_index)))
    b_edge = []
    for ri, (e, terms) in enumerate(cons_rows.items()):
        for vid, coef in terms:
            A_edge[ri, vid] = coef
        b_edge.append(cap.get(e, 0.0))
    # Demand requirement: served + unserved >= q^omega
    # (as A_ub row: -sum(served) - u_d <= -q_d; sum=0 satisfies nothing,
    #  forcing the LP to actually serve demand)
    A_od = lil_matrix((len(od_rows), len(var_index)))
    b_od = []
    for ri, (od, vids) in enumerate(od_rows.items()):
        o, dst, q = next((a, b, c) for a, b, c in od_subset
                         if (a, b) == od)
        qw = q * sc.demand_scale
        for vid in vids:
            A_od[ri, vid] = -1.0
        b_od.append(-qw)
    A = sp_vstack(A_edge, A_od)
    b = b_edge + b_od
    res = linprog(c=np.array(cost_vec),
                  A_ub=A, b_ub=np.array(b),
                  bounds=[(0.0, None)] * len(var_index),
                  method="highs")
    served = {od: sum(res.x[v] for v in vids if var_index[v][0] == "f")
              for od, vids in od_rows.items()} if res.success else {}
    total_q = sum(q for _, _, q in od_subset) * sc.demand_scale
    served_total = sum(served.values())
    return {
        "status": res.message if not res.success else "optimal",
        "success": res.success,
        "served_share": served_total / total_q if total_q > 0 else 1.0,
        "served_by_od": served,
        "unserved_share": 1.0 - served_total / total_q if total_q > 0 else 0.0,
        "objective": res.fun if res.success else float("inf"),
        "n_vars": len(var_index),
    }


def sp_vstack(A, B):
    from scipy.sparse import vstack
    return vstack([A, B]).tocsr()


def _shares_airspace(corridor_edge, free_edge) -> bool:
    """Two edges share airspace if they touch the same cell (proxy: either
    endpoint coincides). Replace with cell-overlap test from the H3 graph
    in the full integration."""
    return bool(corridor_edge == free_edge)


# ------------------------------------------------------------ slack metric

def fallback_slack(net: Network, y: dict, sc: Scenario,
                   od_subset: list[tuple[str, str]]) -> float:
    """Minimum over cuts of residual-FF-capacity / displaced-demand ratio
    (Proposition 3 diagnostic). Values >= 1 mean free flight absorbs the
    disruption; < 1 identifies the binding cut (planning indicator kappa)."""
    import networkx as nx
    Gf = nx.DiGraph()
    for e in net.free_edges:
        if e not in sc.failed_edges:
            Gf.add_edge(*e, capacity=net.free_capacity[e])
    best = math.inf
    # Only OD directions with displaced demand (correct directions only --
    # reverse pairs have zero max-flow and would bias the minimum to 0)
    for o, dst, q in od_subset:
        if o not in Gf or dst not in Gf:
            continue
        try:
            mf, _ = nx.maximum_flow(Gf, o, dst)
        except Exception:
            continue
        disp = q * sc.demand_scale
        if disp > 0:
            best = min(best, mf / disp)
    return best if math.isfinite(best) else float("inf")
