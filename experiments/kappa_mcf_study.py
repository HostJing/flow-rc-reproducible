# -*- coding: utf-8 -*-
"""P1 κ_MCF comprehensive study: synthetic city + real cities.
Computes kappa_MCF across multiple failure scenarios and corridor counts,
producing the response surface data for the paper.
"""
import os
import sys
# Project root for relative imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), json
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, os.path.join(os.path.dirname(PROJECT_ROOT), "P4", "code"))
from kappa_mcf_v2 import kappa_mcf_v2
from synthetic_city import make_synthetic_city, make_failure_scenarios, make_spatial_failure_scenarios
from benders_master import load_network, make_scenarios
from two_stage_model import Scenario
import random

results = {}

# ---- Part A: synthetic city response surface ----
print("=== Part A: Synthetic city κ_MCF response surface ===", flush=True)
net_s, od_s = make_synthetic_city(n_side=24, ff_cap=3.0)
od_3t_s = [(o, d, q) for (o, d, q) in od_s]
sp_s = {"od_list": [(o, d) for (o, d, q) in od_s],
        "demand": {(o, d): q for (o, d, q) in od_s}}
train_ind = make_failure_scenarios(net_s, n_scen=5, seed=11)
for _sc in train_ind: _sc.demand_scale = 1.0
test_ind = make_failure_scenarios(net_s, n_scen=4, seed=99)
for _sc in test_ind: _sc.demand_scale = 1.0
train_spat = make_spatial_failure_scenarios(net_s, n_scen=5, seed=11)
for _sc in train_spat: _sc.demand_scale = 1.0
test_spat = make_spatial_failure_scenarios(net_s, n_scen=4, seed=99)
for _sc in test_spat: _sc.demand_scale = 1.0

ff_mults = {"inf": 10**6, "2.0x": 6.0, "1.0x": 3.0, "0.5x": 1.5, "0.25x": 0.75}
ks = [0, 10, 20, 40]

surface = {}
for ff_name, mult in ff_mults.items():
    net_s.free_capacity = {e: 3.0 * mult for e in net_s.free_edges} if mult else \
                          {e: 10**6 for e in net_s.free_edges}
    for k in ks:
        yk = {e: (1 if i < k else 0) for i, e in enumerate(net_s.edges)}
        r0 = {e: 0.0 for e in net_s.edges}
        row = {"ff": ff_name, "k": k}
        for label, test in (("ind", test_ind), ("spat", test_spat)):
            lambdas = []
            for sc in test:
                # P0-O: pass yk-adjusted FF capacities into kappa calculation
                ff_caps_k = {}
                for e in all_e_s:
                    if e in set(net_s.edges):
                        # corridor active: FF capacity reduced by corridor capacity
                        ff_caps_k[e] = max(0.0, net_s.free_capacity.get(e, 3.0) - 30.0 * yk.get(e, 0))
                    else:
                        ff_caps_k[e] = net_s.free_capacity.get(e, 3.0)
                r = kappa_mcf_v2(net_s, od_3t_s, sc.failed_edges, ff_caps_k,
                                 demand_scale=sc.demand_scale)
                lambdas.append(r["lambda"])
            row[f"lambda_{label}"] = round(min(lambdas), 2)
            row[f"mean_lambda_{label}"] = round(sum(lambdas)/len(lambdas), 2)
        surface[f"{ff_name}_k{k}"] = row
        print(f"  FF={ff_name:5} k={k:2}: λ_ind={row.get('lambda_ind','?'):>10} "
              f"λ_spat={row.get('lambda_spat','?'):>10}", flush=True)

results["synthetic_surface"] = surface

# ---- Part B: real cities ----
print("\n=== Part B: Real cities κ_MCF ===", flush=True)
real = {}
for city in ("almaty_center", "shenzhen_nanshan", "los_angeles"):
    try:
        net_r, od_r = load_network(city, budget=30, max_od=42, n_cand=80)
        od_3t_r = [(o, d, q) for (o, d, q) in od_r]
        net_r.free_capacity = {e: 1.2 for e in net_r.free_capacity}
        scen_r = make_scenarios(net_r, n_scen=3, seed=11)
        for _sc in scen_r: _sc.demand_scale = 3.0
        city_data = []
        for sc in scen_r:
            r = kappa_mcf_v2(net_r, od_3t_r, sc.failed_edges,
                             {e: 1.2 for e in net_r.free_capacity},
                             demand_scale=sc.demand_scale)
            city_data.append({"scenario": sc.name, "lambda": r["lambda"],
                              "recoverable": r["recoverable"]})
        real[city] = city_data
        print(f"  {city}: {len(city_data)} scenarios", flush=True)
    except Exception as e:
        real[city] = {"error": str(e)[:60]}
        print(f"  {city}: ERR {str(e)[:40]}")
results["real_cities"] = real

json.dump(results, open("../results/kappa_mcf_study.json", "w"), indent=1)
print("\nsaved results/kappa_mcf_study.json")
