# -*- coding: utf-8 -*-
"""Exact loss-cut derivatives from scenario LP duals.

For scenario LP: min c^T f  s.t.  A_cap f <= cap(y,r);  A_dem f <= -q
The unserved share L = sum_d u_d / Q. u_d appears in demand rows with
coefficient -1. By LP sensitivity:
    dL/d(cap_e) = -dual_cap_e / Q      (relaxing cap_e reduces unserved)
    dL/dy_e     = dL/d(cap_e) * d(cap_e)/dy_e
and d(cap_e)/dy_e = y_slope_e (from build_subproblem).

So the EXACT loss cut slopes are:
    slope_y(ce) = -dual_cap(ce)/Q * d(cap_ce)/d(y_ce)
    slope_r(e)  = -dual_cap(e)/Q
This replaces the -2x proxy in benders_master.run().
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))


def exact_loss_cut(out, sp, net, sc, y, r):
    """Return (const, slope_y, slope_r) for the loss function L(y,r) using
    LP duals already present in `out` (duals: {'edge': [...], 'demand': [...]})."""
    if not (out.get("success") and out.get("duals")):
        return None
    dual_e = out["duals"]["edge"]
    Q = sum(sp.demand[od] * sc.demand_scale for od in sp.od_list
            if od not in out.get("unservable", []))
    if Q <= 0:
        return None
    # current unserved share as the cut constant at (y, r)
    const = out["unserved_share"]
    slope_y, slope_r = {}, {}
    for ri, e in enumerate(sp.edge_rows):
        de = dual_e[ri]                      # d(cost)/d(cap_e)  (<=0 binding)
        d = sc.derate.get(e, 0.0)
        # corridor edge: cap = base_ff + (u^C - base_ff)*y_e + r_e
        if e in set(net.edges):
            dc_dye = net.capacity[e]                       # d cap/d y_e
            dc_dre = 1.0
        else:
            dc_dye = sum(-net.capacity[ce] for ce in net.edges
                         if _shares(ce, e))                # FF edge: y reduces
            dc_dre = 0.0
        sl_y = (-de / Q) * dc_dye * (1.0 - d)
        sl_r = (-de / Q) * dc_dre * (1.0 - d)
        if abs(sl_y) > 1e-12:
            # accumulate on the edge itself (y_e drives cap_e)
            slope_y[e] = slope_y.get(e, 0.0) + sl_y
        if abs(sl_r) > 1e-12:
            slope_r[e] = slope_r.get(e, 0.0) + sl_r
    return const, slope_y, slope_r


def _shares(ce, e):
    return ce == e
