# -*- coding: utf-8 -*-
"""P1 B+24 full ablation (strong-label regime, almaty in-city).

Variants:
  A1  Conventional Benders (no CVaR, no warm start)  -- pure exact baseline
  A5  no warm start (cold, with CVaR)                -- warm-start contribution
  A9  full FLOW-RC (CVaR + GNN warm start)           -- complete method

Metrics (differentiation-oriented, per E7 guidance):
  - time-to-first-feasible (TFF)
  - incumbent objective at fixed budgets {5, 15, 30, 60}s
  - final served share + worst-scenario unserved (tail)
  - wall time to reach 90% of final improvement
"""
import sys, json, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from warm_start_gnn import build_graph_data, train_multi_graph, predict_warm_start
import glob

net, od = load_network("almaty_center", budget=30, max_od=42)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
scen = make_scenarios(net, n_scen=6, seed=7)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}

# in-city strong warm start (almaty labels only)
label_sets = []
for f in glob.glob(r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus/results/labels/almaty*.json"):
    r = json.load(open(f))
    if r.get("corridors"):
        label_sets.append({tuple(k.split("|")): v for k, v in r["corridors"].items()})
print(f"in-city 强标签: {len(label_sets)} 个")
meta = train_multi_graph(net, od, scen,
                         [{"net": net, "labels": ls} for ls in label_sets], epochs=40)
warm, scores = predict_warm_start(net, od, meta, k=10)
sc = sorted(scores.values(), reverse=True)
print(f"warm 分数 top5: {[round(x,2) for x in sc[:5]]}")

BUDGET_S = 60.0

def run_variant(name, eta, use_warm):
    cuts, loss_cuts = [], []
    t0 = time.time()
    inc = float("inf"); hist = []; last_uns = {}
    tff = None
    it = 0
    warm_eval_cost = None
    if use_warm:
        # GNN warm 解直接评估并注入 incumbent
        warm_cost = sum(solve_scenario_lp(net, sp, warm, r0, sc)["cost"] for sc in scen)
        warm_obj = sum(net.corridor_cost[e] * v for e, v in warm.items()) + warm_cost
        inc = warm_obj
        warm_eval_cost = round(warm_obj, 1)
        hist.append({"t": round(time.time() - t0, 2), "inc": round(inc, 1)})
    while time.time() - t0 < BUDGET_S and it < 40:
        res, edges, n_y, n_r, n_theta, iz = solve_master(
            cuts, loss_cuts, net, scen, eta=eta, alpha=0.9)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e] * v for e, v in y.items()) + sec
        if obj < inc:
            inc = obj
            if tff is None:
                tff = round(time.time() - t0, 2)
        elif tff is None:
            tff = round(time.time() - t0, 2)
        hist.append({"t": round(time.time() - t0, 2), "inc": round(inc, 1)})
        order = sorted(range(len(scen)), key=lambda si: -last_uns.get(si, 0.0))
        for si in order:
            scc = scen[si]
            out = solve_scenario_lp(net, sp, y, r, scc)
            last_uns[si] = out.get("unserved_share", 0.0)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
        it += 1
    wall = time.time() - t0
    # tail metrics from final incumbent y (approximate: re-derive from last master y)
    outs = [solve_scenario_lp(net, sp, warm if use_warm and warm_eval_cost and warm_eval_cost <= inc else y, r0, scc) for scc in scen]
    served = sum(o["served_share"] for o in outs)/len(outs)
    worst = sorted(o["unserved_share"] for o in outs)[-1]
    return {"variant": name, "tff_s": tff, "incumbent_60s": round(inc, 1),
            "iters": it, "wall_s": round(wall, 1),
            "served_share": round(served, 3), "worst_unserved": round(worst, 3),
            "warm_eval_cost": warm_eval_cost, "history": hist}

print("=== B+24 全消融（almaty in-city 强标签，60s 预算）===")
rows = []
for name, eta, uw in (("A1 Conventional Benders (η=0, cold)", 0.0, False),
                      ("A5 cold + CVaR (η=5)", 5.0, False),
                      ("A9 full FLOW-RC (η=5 + warm)", 5.0, True)):
    r = run_variant(name, eta, uw)
    rows.append(r)
    print(f"  {name}:")
    print(f"    TFF={r['tff_s']}s | incumbent@60s={r['incumbent_60s']} | served={r['served_share']} worst={r['worst_unserved']} | iters={r['iters']}", flush=True)
json.dump(rows, open("results/e7_full_ablation.json", "w"), indent=1)
print("saved results/e7_full_ablation.json")
