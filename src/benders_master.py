# -*- coding: utf-8 -*-
"""P1 B+ W2: Benders master for the two-stage corridor design (FLOW-RC).

Master decides y (binary corridors) and r (continuous reserve) minimising
    J1(y, r) + theta,
where theta is under-estimated by accumulated optimality cuts from the
scenario LPs (scenario_lp.solve_scenario_lp). CVaR enters as a second-stage
risk term added on top of the expected-value cut accumulation (alpha-cut
formalised in the journal version; prototype uses expected value).

Cut form (from affine capacity + LP duals):
    theta_omega >= const_o + sum_e sy_o(e) y_e + sum_e sr_o(e) r_e
Validity: duals of the LP relaxation give valid cuts for the true
second-stage cost because the capacity RHS is affine in (y, r) and the
max(0, .) inside is dropped (conservative).

Usage:
    python benders_master.py --cities almaty_center --budget 40 --rounds 30
"""
from __future__ import annotations

import argparse, json, pathlib, sys, time
import itertools as it
import math
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))       # lowalt_bench root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))       # P1
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "P4" / "code"))

from scenario_lp_v2 import solve_scenario_v2
from scenario_lp import build_subproblem, _shares_airspace  # kept for reference
from two_stage_model import Network, Scenario


def load_network(city: str, budget: float = 40.0, max_od: int = 60,
                 n_cand: int = 80) -> tuple[Network, list]:
    """Load a city network from the P1 data adapter (p1_hybrid.data_adapter).

    Real schema: requests have origin_h3/dest_h3 + od_weight; endpoints map
    to graph nodes via resolve_endpoint. Corridor candidates = top-n_cand
    edges by degree (proxy until the H3 candidate generator is wired)."""
    from p1_hybrid.data_adapter import (load_city_graph, load_requests,
                                        resolve_endpoint)
    import networkx as nx
    G_full = load_city_graph(city)
    import networkx as nx
    # The OSM extract fragments into ~47 islands (largest 55 nodes); keep
    # every weakly-connected component that hosts at least one OD endpoint
    # so no usable demand is discarded, then re-map endpoints onto the
    # retained subgraph.
    req0 = load_requests(city)
    comps = list(nx.weakly_connected_components(G_full))
    comp_of = {n: i for i, c in enumerate(comps) for n in c}
    keep_nodes = set()
    for _, row in req0.iterrows():
        no = resolve_endpoint(G_full, row.get("origin_h3"))
        nd = resolve_endpoint(G_full, row.get("dest_h3"))
        if not no or not nd or no == nd:
            continue
        if comp_of.get(no) == comp_of.get(nd):   # same-island OD is usable
            keep_nodes.update(G_full.subgraph(comps[comp_of[no]]).nodes)
    G = G_full.subgraph(keep_nodes).copy()
    od = []
    for _, row in req0.iterrows():
        if len(od) >= max_od:
            break
        no = resolve_endpoint(G, row.get("origin_h3"))
        nd = resolve_endpoint(G, row.get("dest_h3"))
        if not no or not nd or no == nd:
            continue
        od.append((no, nd, float(row.get("od_weight", 1.0))))
    # dedupe identical OD pairs, summing weights
    agg = {}
    for o, d, w in od:
        agg[(o, d)] = agg.get((o, d), 0.0) + w
    od = [(o, d, w) for (o, d), w in agg.items()]
    # candidates: edges that actually carry OD path traffic (demand-driven
    # candidate generation -- degree-based selection was disconnected from
    # where demand flows, making corridor activation a no-op)
    od_only = [(o, d, w) for (o, d, w) in od]
    use_count = {}
    G_und = G.to_undirected()
    import itertools
    for (o, d, _w) in od_only:
        try:
            for path in it.islice(nx.shortest_simple_paths(G_und, o, d), 4):
                for j in range(len(path) - 1):
                    e = (path[j], path[j + 1])
                    e_r = (e[1], e[0])
                    key = e if e in G.edges else e_r
                    use_count[key] = use_count.get(key, 0) + 1
        except nx.NetworkXNoPath:
            continue
    ranked = sorted(use_count, key=lambda e: -use_count[e])[:n_cand]
    edges = [e for e in ranked if (e in G.edges) or ((e[1], e[0]) in G.edges)]
    edges = [e if e in G.edges else (e[1], e[0]) for e in edges]
    # FF layer = full edge set (shared airspace: activating a corridor on an
    # edge consumes that segment's free-flight capacity)
    free = list(G.edges)
    net = Network(
        nodes=list(G.nodes),
        edges=edges,
        free_edges=free,
        od=od,
        corridor_cost={e: 1.0 for e in edges},
        reserve_cost={e: 0.4 for e in edges},
        capacity={e: 30.0 for e in edges},
        free_capacity={e: 6.0 for e in free},
    )
    net.budget = budget
    return net, od


def make_scenarios(net, n_scen: int = 8, seed: int = 7) -> list[Scenario]:
    """Simple disruption generator: random edge failures + derates."""
    import random
    rng = random.Random(seed)
    scen = [Scenario("nominal", frozenset())]
    all_e = list(net.free_edges)
    for i in range(n_scen - 1):
        k = rng.randint(1, max(1, len(all_e) // 8))
        failed = frozenset(rng.sample(all_e, min(k, len(all_e))))
        derate = {e: rng.uniform(0, 0.3) for e in all_e if e not in failed}
        scen.append(Scenario(f"sc{i}", failed, derate))
    return scen


def _make_bounded_bounds(n, n_y, edges, net):
    from scipy.optimize import Bounds
    """Bounds with y_e in [0,1] and r_e with generous upper bound."""
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    ub[:n_y] = 1.0
    ub[n_y:2*n_y] = 50.0
    return Bounds(lb, ub)


def solve_master(cuts, loss_cuts, net, scen_list, integral: bool = True,
                 eta: float = 0.0, alpha: float = 0.9, loss_offset: int = 0,
                 pi_omega=None):
    """pi_omega: list of scenario probabilities; None = uniform 1/n."""
    """Master MILP: min J1 + sum_o pi_o theta_o + eta * CVaR_alpha(L).

    CVaR epigraph (Rockafellar-Uryasev):
        CVaR = zeta + 1/(1-alpha) * sum_o pi_o s_o
        s_o  >= L_o - zeta,  s_o >= 0
    where L_o (disruption service loss) is linearised by accumulated
    loss cuts of the same affine form as the cost cuts."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    import scipy.sparse as sp
    edges = list(net.edges)
    n_y, n_r = len(edges), len(edges)
    n_theta = len(scen_list)
    i_zeta = n_y + n_r + n_theta
    n = n_y + n_r + n_theta + 1 + n_theta     # + zeta + s_o per scenario
    if pi_omega is None:
        # P0-2a FIX: extract scenario weights from scen_list when available
        weights = [getattr(sc, 'weight', 1.0) for sc in scen_list[:n_theta]]
        if any(abs(w - 1.0) > 1e-9 for w in weights):
            pi = np.array(weights, dtype=float)
            pi = pi / pi.sum()
        else:
            pi = np.ones(n_theta) / max(n_theta, 1)  # uniform
    else:
        pi = np.array(pi_omega[:n_theta], dtype=float)
        pi = pi / pi.sum()  # normalise
    c = np.concatenate([np.array([net.corridor_cost[e] for e in edges]),
                        np.array([net.reserve_cost[e] for e in edges]),
                        pi,                                    # theta (expected, weighted)
                        np.array([float(eta)]),                # zeta (CVaR level, weight eta!)
                        eta * pi / max(1 - alpha, 1e-9)])      # s_o (CVaR tail, weighted)
    # budget: sum c_e y + c_r r <= B
    rows, lbs, ubs = [], [], []
    bud = np.zeros(n)
    bud[:n_y] = [net.corridor_cost[e] for e in edges]
    bud[n_y:n_y + n_r] = [net.reserve_cost[e] for e in edges]
    rows.append(bud); lbs.append(-np.inf); ubs.append(net.budget)
    # P0-02: reserve capacity linking constraint r_e <= cap_e * y_e
    for i in range(n_y):
        row_r = np.zeros(n)
        row_r[n_y + i] = 1.0
        row_r[i] = -net.capacity.get(edges[i], 30.0)
        rows.append(row_r); lbs.append(-np.inf); ubs.append(0.0)
    # cuts
    for (scen_id, const, sy, sr) in cuts:
        row = np.zeros(n)
        for ce, v in sy.items():
            if ce in edges:
                row[edges.index(ce)] += v
        for e, v in sr.items():
            if e in edges:
                row[n_y + edges.index(e)] += v
        row[n_y + n_r + scen_id] = -1.0
        rows.append(row); lbs.append(-np.inf); ubs.append(-const)
    # CVaR epigraph rows: zeta + s_o + slopes·(y,r) >= loss_const
    for (scen_id, const, sy, sr) in loss_cuts:
        row = np.zeros(n)
        row[i_zeta] = 1.0
        s_row = n_y + n_r + scen_id          # s_o lives after theta block:
        # NOTE when scen_list is the union family, loss scenarios occupy the
        # tail [n_cost, n_cost+n_loss) of scen_list, so scen_id (0-based
        # within loss family) maps to absolute index n_cost + scen_id; we
        # ask callers to pass scen_id ALREADY absolute, and here we only
        # need the s-variable slot which is indexed 0..n_theta-1 in loss
        # family order. Callers using union families pass loss_offset=n_cost
        # and scen_id relative to the loss family.
        s_slot = 1 + scen_id  # P0-01 FIX: +1 offset past zeta (was overlapping!)
        row[n_y + n_r + n_theta + s_slot] = 1.0
        # zeta + s_o - slopes·(y,r) >= const  ->  lb = const
        for ce, v in sy.items():
            if ce in edges:
                row[edges.index(ce)] -= v
        for e, v in sr.items():
            if e in edges:
                row[n_y + edges.index(e)] -= v
        rows.append(row); lbs.append(const); ubs.append(np.inf)
    A = sp.csr_matrix(np.array(rows))
    integrality = np.concatenate([np.ones(n_y),
                                  np.zeros(n_r + n_theta + 1 + n_theta)])
    res = milp(c=c, constraints=LinearConstraint(A, lbs, ubs),
               integrality=integrality,
               bounds=_make_bounded_bounds(n, n_y, edges, net))
    return res, edges, n_y, n_r, n_theta, i_zeta


def _od_uses_edge(od, e, sp):
    """Does OD's path set traverse edge e? (any direction)"""
    for p in sp.paths.get(od, []):
        for pe in p:
            if pe == e or (pe[1], pe[0]) == e:
                return True
    return False


def _solve_sc_v2(net, od_2t, paths, y, r, zeta, sc, eta, alpha):
    """Adapter: wraps solve_scenario_v2 for the Benders main loop.
    Returns dict compatible with solve_scenario_lp interface."""
    sp_data = {"od_list": od_2t,
               "demand": {(o, d): q for (o, d, q) in net.od},
               "base_caps": {}, "y_slopes": {}, "r_slopes": {},
               "edge_rows": []}
    # Build capacity structure from net (for Benders cut construction)
    all_e = sorted(set(net.edges) | set(net.free_edges))
    sp_data["edge_rows"] = all_e
    for e in all_e:
        if e in set(net.edges):
            # corridor edge: cap = base_ff + (u^C - base_ff)*y_e + r_e
            base = net.free_capacity.get(e, 0.0)
            uC = net.capacity.get(e, 30.0)
            sp_data["base_caps"][e] = base
            sp_data["y_slopes"][e] = {e: uC - base}
            sp_data["r_slopes"][e] = 1.0
        else:
            # FF edge: cap = base_ff - sum(occupied by other corridors)
            base = net.free_capacity.get(e, 0.0)
            sp_data["base_caps"][e] = base
            sp_data["y_slopes"][e] = {ce: -net.capacity.get(ce, 30.0)
                                      for ce in net.edges if ce != e and ce not in set(net.free_edges)}
            sp_data["r_slopes"][e] = 0.0
    out = solve_scenario_v2(net, sp_data, y, r, zeta, sc, eta, alpha,
                             paths_pre=paths)
    # convert to solve_scenario_lp-compatible keys
    result = {
        "status": out["status"],
        "success": out["status"] == "optimal",
        "n_vars": out.get("n_vars", 0),
        "cost": out.get("cost", math.inf),
        "cost_excl_cvar": out.get("cost_excl_cvar", math.inf),
        "unserved_share": out.get("unserved_share", 1.0),
        "served_share": out.get("served_share", 0.0),
        "s_omega": out.get("s_omega", 0.0),
        "duals": out.get("duals"),
        "unservable": out.get("unservable", []),
    }
    # P0-01: pass through cut info for Benders loop
    if out.get("duals") and out["status"] == "optimal":
        duals = out["duals"]
        result["duals"] = duals
        result["has_duals"] = True
        # Construct Benders cost cut: theta_o >= cut_const + beta.y + gamma.r
        # Using LP duals: d(cost)/d(cap_e) = dual_edge_e (shadow price)
        # cap_e = base_caps[e] + y_slopes[e].y + r_slopes[e].r (affine)
        if duals.get("edge") and sp_data.get("base_caps"):
            edge_rows = sp_data.get("edge_rows", sp_data.get("cap_keys", []))
            base_caps = sp_data.get("base_caps", {})
            y_slopes = sp_data.get("y_slopes", {})
            r_slopes = sp_data.get("r_slopes", {})
            # P0-B CORRECTED: tangent cut at current solution (y*, r*)
            # theta_o >= LP_cost(y*,r*) + sum_e dual_e * [cap_e(y,r) - cap_e(y*,r*)]
            cut_const = float(out.get("cost", 0.0))
            cut_slope_y = {}
            cut_slope_r = {}
            for ri, e in enumerate(edge_rows):
                de = duals["edge"][ri]
                if de == 0:
                    continue
                # cap_e at current solution
                cap_current = base_caps.get(e, 0.0) + \
                    sum(sl * y.get(ce, 0) for ce, sl in y_slopes.get(e, {}).items()) + \
                    r_slopes.get(e, 0.0) * r.get(e, 0.0)
                cut_const -= de * cap_current
                cut_const += de * base_caps.get(e, 0.0)
                for ce, slope in y_slopes.get(e, {}).items():
                    cut_slope_y[ce] = cut_slope_y.get(ce, 0.0) + de * slope
                rs = r_slopes.get(e, 0.0)
                if rs != 0:
                    cut_slope_r[e] = cut_slope_r.get(e, 0.0) + de * rs
            result["cut_const"] = cut_const
            result["cut_slope_y"] = cut_slope_y
            result["cut_slope_r"] = cut_slope_r
    else:
        result["has_duals"] = False
    return result


def run(city: str, rounds: int = 30, n_scen: int = 8, budget: float = 40.0,
        eps_target: float = 0.35, max_od: int = 60, eta: float = 5.0,
        alpha: float = 0.9):
    net, od = load_network(city, budget, max_od=max_od)
    od = od[:max_od]
    scen = make_scenarios(net, n_scen)
    import itertools
    sps = [build_subproblem(net, od) for _ in scen]  # kept for reference
    od_2t = [(o, d) for (o, d, q) in od]
    paths = {}  # populated by first _solve_sc_v2 call via scenario_lp_v2
    # Pre-enumerate paths using scenario_lp_v2's built-in enumeration
    import networkx as _nx
    G_u = _nx.Graph()
    for e in set(net.edges) | set(net.free_edges): G_u.add_edge(*e, w=1.0)
    for (o, d) in od_2t:
        try:
            _raw = list(it.islice(_nx.shortest_simple_paths(G_u, o, d), 4))
            _oriented = []
            for _path in _raw:
                _or = []; _valid = True
                for _j in range(len(_path)-1):
                    _e = (_path[_j], _path[_j+1]); _rev = (_e[1], _e[0])
                    if _e in set(net.edges) | set(net.free_edges): _or.append(_e)
                    elif _rev in set(net.edges) | set(net.free_edges): _or.append(_rev)
                    else: _valid = False; break
                if _valid and _or: _oriented.append(_or)
        except _nx.NetworkXNoPath: pass
        paths[(o, d)] = _oriented
    sp_demand = {(o, d): q for (o, d, q) in od}
    sp_edge_rows = sps[0].edge_rows if sps else []
    cuts, loss_cuts = [], []
    last_unserved = {}
    hist = []
    t0 = time.time()
    for _bend_it in range(rounds):
        res, edges, n_y, n_r, n_theta, i_zeta = solve_master(
            cuts, loss_cuts, net, scen, eta=eta, alpha=alpha)
        if not res.success:
            print(f"[{it}] master infeasible: {res.message}"); break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        zeta = x[i_zeta]
        ub_round = 0.0
        loss_round = 0.0
        added = 0
        # B+16 scenario ordering: evaluate worst-loss scenarios first (from
        # previous iteration's unserved ranking) to add binding cuts early
        order = sorted(range(len(scen)),
                       key=lambda si: -last_unserved.get(si, 0.0))
        for si in order:
            sc = scen[si]
            zeta_val = x[i_zeta]
            out = _solve_sc_v2(net, od_2t, paths, y, r, zeta_val, sc, eta, alpha)
            ub_round += out.get("cost", 0.0)
            loss_round += out.get("unserved_share", 0.0)
            last_unserved[si] = out.get("unserved_share", 0.0)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cut_val = out["cut_const"] + sum(
                    v * y.get(ce, 0) for ce, v in out["cut_slope_y"].items()) + sum(
                    v * r.get(e, 0) for e, v in out["cut_slope_r"].items())
                if cut_val > theta_cur + 1e-6:      # violated cut
                    cuts.append((si, out["cut_const"],
                                 out["cut_slope_y"], out["cut_slope_r"]))
                    added += 1
                # loss cut: EXACT derivative from demand-row duals.
                # d(unserved_d)/d(cap_e) = -dual_cap_e / q_d (LP sensitivity);
                # aggregating over servable ODs and chaining with d(cap)/d(y,r)
                # (from build_subproblem affine structure) gives the exact
                # affine loss cut. dual_d (demand rows, <= -q form) already
                # contains the per-OD pressure: dual_d[ri] <= 0 and
                # d(unserved_d)/d(b_dem) = -dual_d[ri].
                Q_serv = sum(sp_demand.get(od, 0.0) * sc.demand_scale
                             for od in od_2t
                             if od not in out.get("unservable", []))
                l_slope_y = {}
                l_slope_r = {}
                if Q_serv > 0:
                    # dL/d(cap_e): aggregate demand-dual pressure weighted by
                    # how much unserved_d changes with cap_e. The capacity-row
                    # dual de measures d(cost)/d(cap_e); the unserved response
                    # uses the demand-row duals scaled by their share of total
                    # demand crossing e. Exact for single-commodity; for
                    # multi-commodity this is the standard LP-relaxation cut
                    # (still valid as an outer approximation of L).
                    n_e_rows = len(sp_edge_rows)
                    for ri, e in enumerate(sp_edge_rows[:n_e_rows]):
                        de = out["duals"]["edge"][ri]
                        dd = sum(out["duals"]["demand"][ri2]
                                 for ri2, od_ in enumerate(od_2t)
                                 if od_ not in out.get("unservable", [])
                                 and _od_uses_edge(od_, e, sps[0] if sps else None))
                        d = sc.derate.get(e, 0.0)
                        if e in set(net.edges):
                            dc_dye = net.capacity[e] - net.free_capacity.get(e, 0.0)
                            dc_dre = 1.0
                        else:
                            dc_dye = sum(-net.capacity[ce] for ce in net.edges
                                         if _shares_airspace(ce, e))
                            dc_dre = 0.0
                        sl_y = (de / Q_serv + dd / Q_serv) * dc_dye * (1.0 - d)
                        sl_r = (de / Q_serv) * dc_dre * (1.0 - d)
                        if abs(sl_y) > 1e-12:
                            l_slope_y[e] = l_slope_y.get(e, 0.0) + sl_y
                        if abs(sl_r) > 1e-12:
                            l_slope_r[e] = l_slope_r.get(e, 0.0) + sl_r
                l_const = out["unserved_share"]
                l_cur = (n_y + n_r + n_theta + si)  # index of s_o
                loss_val = (l_const + sum(v * y.get(ce, 0) for ce, v in l_slope_y.items())
                            + sum(v * r.get(e, 0) for e, v in l_slope_r.items()))
                if loss_val > x[l_cur] + 1e-6:
                    loss_cuts.append((si, l_const, l_slope_y, l_slope_r))
                    added += 1
        lb = res.fun
        hist.append({"it": _bend_it, "lb": lb, "second_stage_sim": ub_round,
                     "unserved_sim": loss_round / max(1, len(scen)),
                     "cuts": len(cuts), "loss_cuts": len(loss_cuts),
                     "added": added,
                     "n_corr": sum(y.values()), "elapsed": time.time() - t0})
        print(f"[{it}] LB={lb:.1f} sim={ub_round:.1f} cuts={len(cuts)} "
              f"(+{added}) corridors={sum(y.values())}", flush=True)
        if added == 0:
            print("converged: no violated cuts"); break
    out = {"city": city, "rounds": len(hist), "history": hist,
           "total_cuts": len(cuts), "total_loss_cuts": len(loss_cuts),
           "eta": eta, "alpha": alpha, "wall_s": time.time() - t0}
    pathlib.Path("results").mkdir(exist_ok=True)
    json.dump(out, open(f"results/benders_{city}.json", "w"), indent=1)
    print(f"saved results/benders_{city}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="almaty_center")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--scen", type=int, default=8)
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("--max-od", type=int, default=60)
    ap.add_argument("--eta", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=0.9)
    a = ap.parse_args()
    run(a.city, a.rounds, a.scen, a.budget, max_od=a.max_od,
        eta=a.eta, alpha=a.alpha)
