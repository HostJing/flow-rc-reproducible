# -*- coding: utf-8 -*-
"""P1 B+24 final ablation (all components now functional):
  A1 Conventional Benders (eta=0, cold)          -- pure exact baseline
  A5 CVaR but no GNN warm start (cold)           -- warm-start contribution
  A9 full FLOW-RC (in-city strong warm + CVaR)   -- complete method
Plus independent loss scenarios (post-bugfix CVaR, shenzhen).

Metrics: incumbent at round budgets {5,10,20} + served/tail at end.
"""
import sys, json, glob, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master, _od_uses_edge
from scenario_lp import build_subproblem, solve_scenario_lp
from two_stage_model import Scenario
from warm_start_gnn import build_graph_data, train_multi_graph, predict_warm_start
import random

CITY = "shenzhen_nanshan"
net, od = load_network(CITY, budget=30, max_od=42, n_cand=120)
net.free_capacity = {e: 1.0 for e in net.free_capacity}

# scenario split: COST family (moderate, seed 7) + LOSS family (independent)
cost_scen = make_scenarios(net, n_scen=3, seed=7)
for sc in cost_scen: sc.demand_scale = 3.0
rng = random.Random(11)
all_e = list(net.free_edges) + list(net.edges)
loss_scen = []
for i in range(5):
    failed = frozenset(rng.sample(all_e, int(len(all_e) * 0.10)))
    derate = {e: rng.uniform(0.05, 0.25) for e in all_e if e not in failed}
    loss_scen.append(Scenario(f"L{i}", failed, derate, demand_scale=3.0))

sp = build_subproblem(net, od)
sp_demand = {(o, d): q for (o, d, q) in od}
r0 = {e: 0.0 for e in net.edges}

# ---- in-city strong warm start ----
label_sets = []
for f in glob.glob(r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus/results/labels/shenzhen*.json"):
    r = json.load(open(f))
    if r.get("corridors"):
        label_sets.append({tuple(k.split("|")): v for k, v in r["corridors"].items()})
print(f"in-city 强标签: {len(label_sets)}")
meta = train_multi_graph(net, od, cost_scen,
                         [{"net": net, "labels": ls} for ls in label_sets], epochs=40)
warm, scores = predict_warm_start(net, od, meta, k=10)
print(f"warm 分数 top5: {[round(x,2) for x in sorted(scores.values(), reverse=True)[:5]]}")


def run_variant(name, eta, warm_init, rounds=15):
    cuts, loss_cuts = [], []
    inc = float("inf"); best_y = None
    hist = []
    it = 0
    if warm_init:
        wc = sum(solve_scenario_lp(net, sp, warm_init, r0, sc)["cost"] for sc in cost_scen)
        wobj = sum(net.corridor_cost[e]*v for e, v in warm_init.items()) + wc
        inc = wobj; best_y = dict(warm_init)
        hist.append({"round": 0, "inc": round(inc, 1)})
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, cost_scen + loss_scen, eta=eta, alpha=0.9)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in cost_scen)
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc, best_y = obj, dict(y)
        hist.append({"round": it+1, "inc": round(inc, 1)})
        # cost cuts
        for i, sc in enumerate(cost_scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + i]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((i, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        # exact loss cuts (loss family)
        for i, sc in enumerate(loss_scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if not (out["success"] and out.get("duals")): continue
            si_full = len(cost_scen) + i
            Q = sum(sp_demand.get(od_, 0.0)*sc.demand_scale for od_ in sp.od_list if od_ not in out.get("unservable", []))
            if Q <= 0: continue
            l_const = out["unserved_share"]
            l_slope_y, l_slope_r = {}, {}
            for ri, e in enumerate(sp.edge_rows):
                de = out["duals"]["edge"][ri]
                d = sc.derate.get(e, 0.0)
                if e in set(net.edges):
                    dc_dye = net.capacity[e] - net.free_capacity.get(e, 0.0)
                    dc_dre = 1.0
                else:
                    dc_dye = sum(-net.capacity[ce] for ce in net.edges if ce == e)
                    dc_dre = 0.0
                sl_y = (-de / Q) * dc_dye * (1.0 - d)
                sl_r = (-de / Q) * dc_dre * (1.0 - d)
                if abs(sl_y) > 1e-12: l_slope_y[e] = l_slope_y.get(e, 0.0) + sl_y
                if abs(sl_r) > 1e-12: l_slope_r[e] = l_slope_r.get(e, 0.0) + sl_r
            loss_cuts.append((si_full, l_const, l_slope_y, l_slope_r))
    # final eval on loss family
    outs = [solve_scenario_lp(net, sp, best_y, r0, sc) for sc in loss_scen]
    served = sum(o["served_share"] for o in outs)/len(outs)
    worst = sorted(o["unserved_share"] for o in outs)[-1]
    tail2 = sorted(o["unserved_share"] for o in outs)[-2]
    return {"variant": name, "inc_5": hist[4]["inc"] if len(hist) > 4 else None,
            "inc_10": hist[9]["inc"] if len(hist) > 9 else None,
            "inc_final": round(inc, 1), "n_corr": sum(best_y.values()),
            "served_loss": round(served, 3), "worst_unserved": round(worst, 3),
            "second_worst": round(tail2, 3), "rounds_used": it+1}

print(f"=== B+24 最终消融（{CITY}，独立 loss 场景，in-city 强标签）===")
rows = []
for name, eta, wi in (("A1 Conventional Benders (η=0 cold)", 0.0, None),
                      ("A5 CVaR no warm (η=5 cold)", 5.0, None),
                      ("A9 full FLOW-RC (η=5 + in-city warm)", 5.0, warm)):
    r = run_variant(name, eta, wi)
    rows.append(r)
    print(f"  {name}: inc@5={r['inc_5']} | inc@10={r['inc_10']} | final={r['inc_final']} | "
          f"走廊={r['n_corr']} | served={r['served_loss']} worst={r['worst_unserved']}", flush=True)
json.dump(rows, open("results/e7_final_ablation.json", "w"), indent=1)
print("saved results/e7_final_ablation.json")
