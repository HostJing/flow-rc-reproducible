# -*- coding: utf-8 -*-
"""B+24 v2: round-limited ablation on san_diego big island.

Differentiation axis = ITERATION BUDGET (not wall-clock): with a small
round cap, the WARM variant starts from a GNN-predicted incumbent and
adds fewer wasted cuts. Metrics: incumbent after {5, 10, 20} rounds.
"""
import sys, json, glob, time
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P4/code")
sys.path.insert(0, r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus")
from benders_master import load_network, make_scenarios, solve_master
from scenario_lp import build_subproblem, solve_scenario_lp
from warm_start_gnn import train_multi_graph, predict_warm_start
import glob

net, od = load_network("san_diego", budget=60, max_od=60, n_cand=160)
net.free_capacity = {e: 1.2 for e in net.free_capacity}
scen = make_scenarios(net, n_scen=5, seed=11)
for sc in scen: sc.demand_scale = 3.0
sp = build_subproblem(net, od)
r0 = {e: 0.0 for e in net.edges}

label_sets = []
for f in glob.glob(r"D:/workbuddy_SPACE/Rocky/2026-11-14-23-03-15 2/lowalt_bench/P1/bplus/results/labels/almaty*.json"):
    r = json.load(open(f))
    if r.get("corridors"):
        label_sets.append({tuple(k.split("|")): v for k, v in r["corridors"].items()})
meta = train_multi_graph(net, od, scen,
                         [{"net": net, "labels": ls} for ls in label_sets], epochs=40)
warm, scores = predict_warm_start(net, od, meta, k=12)
print(f"warm 分数 top5: {[round(x,2) for x in sorted(scores.values(), reverse=True)[:5]]}")

def run_variant(name, eta, warm_init, rounds=20):
    cuts, loss_cuts = [], []
    inc = float("inf"); hist = []
    it = 0
    if warm_init:
        wc = sum(solve_scenario_lp(net, sp, warm_init, r0, sc)["cost"] for sc in scen)
        wobj = sum(net.corridor_cost[e]*v for e, v in warm_init.items()) + wc
        inc = wobj
        hist.append({"round": 0, "inc": round(inc, 1)})
    for it in range(rounds):
        res, edges, n_y, n_r, n_theta, iz = solve_master(cuts, loss_cuts, net, scen, eta=eta, alpha=0.9)
        if not res.success: break
        x = res.x
        y = {e: int(round(x[i])) for i, e in enumerate(edges)}
        r = {e: x[n_y + i] for i, e in enumerate(edges)}
        sec = sum(solve_scenario_lp(net, sp, y, r, sc)["cost"] for sc in scen)
        obj = sum(net.corridor_cost[e]*v for e, v in y.items()) + sec
        if obj < inc: inc = obj
        hist.append({"round": it+1, "inc": round(inc, 1)})
        for si, sc in enumerate(scen):
            out = solve_scenario_lp(net, sp, y, r, sc)
            if out["success"] and out.get("cut_const") is not None:
                theta_cur = x[n_y + n_r + si]
                cv = out["cut_const"] + sum(v*y.get(ce,0) for ce,v in out["cut_slope_y"].items()) + sum(v*r.get(e,0) for e,v in out["cut_slope_r"].items())
                if cv > theta_cur + 1e-6:
                    cuts.append((si, out["cut_const"], out["cut_slope_y"], out["cut_slope_r"]))
    return {"variant": name, "inc_5": hist[4]["inc"] if len(hist) > 4 else None,
            "inc_10": hist[9]["inc"] if len(hist) > 9 else None,
            "inc_20": hist[-1]["inc"], "history": hist}

print("=== B+24 v2（san_diego，轮数受限）===")
rows = []
for name, eta, wi in (("A1 Benders η=0 cold", 0.0, None),
                      ("A9 FLOW-RC η=5 cold", 5.0, None),
                      ("A9+warm FLOW-RC η=5 + GNN warm", 5.0, warm)):
    r = run_variant(name, eta, wi)
    rows.append(r)
    print(f"  {name}: inc@5={r['inc_5']} inc@10={r['inc_10']} inc@20={r['inc_20']}", flush=True)
json.dump(rows, open("results/e7_ablation_v2.json", "w"), indent=1)
print("saved results/e7_ablation_v2.json")
