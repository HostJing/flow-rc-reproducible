# -*- coding: utf-8 -*-
"""P1 E7 UNIFIED: ablation using the SAME evaluation function as E4/Benders.
This fixes the pipeline inconsistency that caused E7 to show no differentiation.

Variants:
  A1  Conventional Benders (eta=0, no warm start)
  A5  CVaR Benders (eta=5, no warm start)
  A9  Full FLOW-RC (eta=5 + GNN warm start)

City: shenzhen_nanshan (377-node WCC, demand-driven candidates)
Eval: scenario_lp.solve_scenario_lp (same as Benders master subproblem)
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json, time, glob
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from scenario_lp import build_subproblem, solve_scenario_lp
from benders_master import load_network, make_scenarios

CITY = "shenzhen_nanshan"
ETA = 5.0
ALPHA = 0.9
BUDGET = 30.0
ROUNDS = 15

# load network (same as E4/E6)
net, od = load_network(CITY, budget=BUDGET, max_od=42, n_cand=80)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
od_2t = [(o, d) for (o, d, q) in od]
od_3t = od  # 3-tuple list for build_subproblem
scen = make_scenarios(net, n_scen=5, seed=11)
for _sc in scen: _sc.demand_scale = 3.0
print(f"{CITY}: {len(od)} OD | {len(net.edges)} candidates | {len(net.free_edges)} FF edges")

# build subproblem data (shared across variants)
sps = [build_subproblem(net, od_3t) for _ in scen]
sp_demand = {(o, d): q for (o, d, q) in od}

# ---- train warm start (strong labels: converged Benders corridors) ----
label_sets = []
for f in glob.glob(os.path.join(os.path.dirname(PROJECT_ROOT), "results", "labels", "shenzhen*.json")):
    r = json.load(open(f))
    if r.get("corridors"):
        label_sets.append({tuple(k.split("|")): v for k, v in r["corridors"].items()})
print(f"强标签: {len(label_sets)}")
if label_sets:
    from warm_start_gnn import train_multi_graph, predict_warm_start
    meta = train_multi_graph(net, od_2t, scen,
                             [{"net": net, "labels": ls} for ls in label_sets], epochs=40)
    warm, wscores = predict_warm_start(net, od_3t, meta, k=12)
    print(f"warm 分数 top5: {[round(x,2) for x in sorted(wscores.values(), reverse=True)[:5]]}")
else:
    warm = None
    print("无标签，warm 跳过")


def run_variant(name, eta, warm_init, rounds=ROUNDS, alpha=ALPHA):
    """Benders loop using solve_scenario_lp (E4-consistent evaluation)."""
    cuts, loss_cuts = [], []
    inc = float("inf"); best_y = None
    hist = []; last_uns = {}
    it = 0
    # warm start injection
    if warm_init:
        wc = sum(solve_scenario_lp(net, sps[i], warm_init, {e: 0.0 for e in net.edges}, sc)["cost"]
                 for i, sc in enumerate(scen))
        wobj = sum(net.corridor_cost[e]*v for e, v in warm_init.items()) + wc
        inc = wobj; best_y = dict(warm_init)
        hist.append({"round": 0, "inc": round(inc, 1)})
        print(f"    warm init: {round(inc,1)}")
    t0 = time.time()
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=eta, alpha=alpha, loss_offset=0)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sps[i], y, r, sc)["cost"]
                  for i, sc in enumerate(scen))
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc, best_y = obj, dict(y)
        hist.append({"round": it+1, "inc": round(inc, 1)})
        # add violated cost cuts + loss cuts
        added = 0
        for i, sc in enumerate(scen):
            out = solve_scenario_lp(net, sps[i], y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
                    added += 1
                # loss cut: unserved_share is affine in (y, r) via same duals
                l_const = out.get("unserved_share", 0.0)
                l_slope_y = {ce: -v for ce, v in out["cut_slope_y"].items()}
                l_slope_r = {e: -v for e, v in out["cut_slope_r"].items()}
                l_val = l_const + sum(v*y.get(ce,0) for ce,v in l_slope_y.items()) + sum(v*r.get(e,0) for e,v in l_slope_r.items())
                s_cur = x[n_y + n_r + n_theta + i]
                if l_val > s_cur + 1e-6:
                    loss_cuts.append((i, l_const, l_slope_y, l_slope_r))
                    added += 1
        if added == 0: break
    wall = time.time() - t0
    return {"variant": name, "rounds": it+1, "inc_final": round(inc, 1),
            "wall_s": round(wall, 1), "n_corr": sum(best_y.values()),
            "hist": hist}


from benders_master import solve_master
import time as _time

print("\n=== B+24 UNIFIED ABLATION ===")
rows = []
for name, eta, wi in (("A1 Benders η=0 cold", 0.0, None),
                      ("A5 CVaR Benders η=5 cold", 5.0, None),
                      ("A9 FLOW-RC η=5 + warm", 5.0, warm if label_sets else None)):
    r = run_variant(name, eta, wi)
    rows.append(r)
    h5 = next((h["inc"] for h in r["hist"] if h["round"] == 5), None)
    h10 = next((h["inc"] for h in r["hist"] if h["round"] == 10), None)
    print(f"  {name}: inc@5={h5} inc@10={h10} final={r['inc_final']} | {r['rounds']} rounds | wall={r['wall_s']}s", flush=True)

json.dump(rows, open("../results/e7_unified_ablation.json", "w"), indent=1)
print("\nsaved results/e7_unified_ablation.json")
