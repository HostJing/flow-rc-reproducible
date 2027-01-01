# FLOW-RC Reproducibility Package

Reproducibility package for the TR-C submission:

> **Joint corridor design and traffic assignment for resilient hybrid low-altitude airspace under disruption risks**

Jingjie Li, Xue Zhang, Xutong Zhang (Dalian University of Technology)

## Contents

| Path | Description |
|---|---|
| `src/` | 17 solver & model modules (arc-flow Benders, κ_MCF LP, two-stage model, synthetic city) |
| `experiments/` | 34 experiment scripts (E1–E7, baselines, cross-validation, figure generation) |
| `results/` | 66 result JSONs — raw outputs of every experiment cited in the paper |
| `DATA_PROVENANCE.md` | Number-by-number mapping: paper figures → JSON fields |
| `RESULTS_INDEX.md` | Grouped index of all 66 result files (26 experiment families) |
| `run_all.sh` | One-command pipeline reproducing the core results |
| `requirements.txt` | Python dependencies |

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh
```

## Paper-to-data mapping (key results)

| Paper number | Source file |
|---|---|
| New York served 5.8% → 38.9% | `results/e6_corrected.json` |
| Cut-pool 2,199.4 s → 22.6 s (97×) | `results/b1_cut_management.json` |
| E4 response surface (0.146→0.144; 3.7×) | `results/e_matrix_v3.json` |
| κ_MCF edge cases (7/7 PASS) | `run_all.sh` embedded tests + `results/kappa_mcf_study.json` |
| 576-node κ=0.1697, m_crit=5.89 | `results/v10_kappa_diag.json` |
| MILP = enumeration 10/10 | `results/p0_enum_reference_correct.json` |
| Benders LB ≤ UB 10/10 | `results/v10_p0_04_lb_ub_check.json` |
| Warm-start ablation (78.7% / 78.1%) | `results/hgnn_ablation_standalone.json` |
| E7 CVaR variants (Table 4) | `results/v10_e7_small_test.json` |

Full provenance for every number in the paper: see `DATA_PROVENANCE.md`.

## Known limitations

- per-path Benders exact cross-validation: 5/10 (directed arc-flow reference achieves 10/10)
- 576-node arc-flow LP is memory-limited on 33 GB machines
- HGNN ablation uses a centrality proxy (trained GATv2 model pending)
