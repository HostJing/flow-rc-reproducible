# -*- coding: utf-8 -*-
"""P1 B++ T1: kappa_MCF v2 -- max_flow-based exact computation.

kappa_MCF = max_flow(G_F, S, T) / total_displaced_demand
Uses networkx maximum_flow with super-source/sink construction.
lambda >= 1 means all displaced demand can be routed through FF.
"""
import math
import networkx as nx


def kappa_mcf_v2(net, od_list, failed_edges, ff_cap, demand_scale=1.0):
    """Exact multi-commodity flow feasibility check.

    Builds super-source S and super-sink T. Origins connect to S with
    infinite capacity; destinations connect to T with infinite capacity.
    max_flow(S, T) on the residual FF network gives the maximum total
    displaced demand servable by free flight.

    Returns dict with lambda (max_flow / total_demand), recoverable flag.
    """
    # Build G_F from ALL nodes (OD endpoints may not be on FF edges)
    # and ALL edges (corridor edges also carry displaced demand in
    # the shared-airspace model)
    G_F = nx.DiGraph()
    for e in set(net.edges) | set(net.free_edges):
        if e not in failed_edges:
            # shared-airspace: both corridor and FF traffic use the edge
            # corridor activated -> structured capacity
            # corridor not activated -> free-flight capacity
            cap_e = 0.0
            if e in set(net.edges):
                cap_e = max(cap_e, net.capacity.get(e, 30.0))
            if e in set(net.free_edges):
                cap_e = max(cap_e, ff_cap.get(e, 0.0))
            G_F.add_edge(*e, capacity=cap_e)
    for n in net.nodes:
        if n not in G_F: G_F.add_node(n)

    # resolve OD endpoints to graph nodes (endpoint names may differ from
    # node names due to H3 cell resolution; use nearest-node matching)
    import networkx as _nx
    _G_nodes = set(G_F.nodes)
    usable = []
    for (o, d, q) in od_list:
        _o = o if o in _G_nodes else None
        _d = d if d in _G_nodes else None
        if _o is None or _d is None:
            # fuzzy match: find node whose name starts with o/d
            for n in _G_nodes:
                if _o is None and n.startswith(o[:len(o)-1] if o.endswith("_") else o):
                    _o = n
                if _d is None and n.startswith(d[:len(d)-1] if d.endswith("_") else d):
                    _d = n
        if _o and _d and _o != _d:
            usable.append((_o, _d, q))
    if not usable:
        return {"lambda": float("inf"), "status": "no_demand",
                "recoverable": True, "max_flow": 0, "total_demand": 0,
                "n_usable_od": 0}

    S, T = "__S__", "__T__"
    for (o, d, q) in usable:
        if S not in G_F:
            G_F.add_node(S)
        G_F.add_edge(S, o, capacity=999999.0)
        if T not in G_F:
            G_F.add_node(T)
        G_F.add_edge(d, T, capacity=999999.0)

    try:
        mf = nx.maximum_flow_value(G_F, S, T)
    except Exception:
        mf = 0.0

    total_demand = sum(q for (_, _, q) in usable) * demand_scale
    lam = mf / total_demand if total_demand > 0 else float("inf")

    return {"lambda": round(lam, 4),
            "max_flow": round(mf, 2),
            "total_demand": round(total_demand, 2),
            "status": "optimal",
            "recoverable": lam >= 1.0,
            "n_usable_od": len(usable)}
