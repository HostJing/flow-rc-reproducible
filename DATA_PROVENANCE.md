# DATA PROVENANCE — 论文数字与实验数据对照表

> 2026-12-30 ｜ V11 final：与当前正文逐项对齐
> 本表逐一列出论文中出现的全部关键数值及其在复现包中的来源文件。

## 1. 城市基准与 κ 诊断（Table 1）

| 论文数值 | 数据来源 | 说明 |
|---|---|---|
| Shenzhen--Nanshan 89 节点/190 弧/13 OD | `results/cross_city_e6.json` (n_od=13) | e6 实际运行口径 |
| Los Angeles 122/264/**17 OD** | `results/cross_city_e6.json` (n_od=17) | ✅ 已对齐 |
| Almaty 76/156/**18 OD** | `results/cross_city_e6.json` (n_od=18) | ✅ 已对齐 |
| New York 95/204/15 OD | `results/cross_city_e6.json` (n_od=15) | |
| Synthetic 576/2208/80 OD | `src/synthetic_city.py` (n_side=24) | 可复现生成 |
| κ 基线 0.17 | `results/v10_kappa_diag.json` (0.1697) | 弧流 LP 全守恒 |

## 2. E4 响应面（Fig 2 + 6.4 节）

| 论文数值 | 数据来源 | 字段 |
|---|---|---|
| FF=∞ 0.146→0.144 | `results/e_matrix_v3.json` | e4.inf.served = [0.1457,0.1456,0.1456,0.1439] |
| 2.0×: 0.047→0.061 | 同上 | e4.2.0x.served |
| 0.25×: 0.006→0.023（3.7 倍）| 同上 | e4.0.25x.served = [0.0061,...,0.0228] |

## 3. E6 跨城（Table 3 + 6.4 节）

| 论文数值 | 数据来源 |
|---|---|
| Shenzhen 28.4%→73.3% | `results/e6_corrected.json` |
| Los Angeles 17.4%→46.5% | 同上 |
| Almaty 55.1%→68.9% | 同上 |
| New York 5.8%→38.9% | 同上（被引 ≥3 处）|

## 4. 割池管理（Table 2 + 6.5 节，97×）

| 论文数值 | 数据来源 | 字段 |
|---|---|---|
| 最终 master 2199.4s→22.6s | `results/b1_cut_management.json` | no_pool.master_times[-1]=2199.388 / with_pool=22.575 |
| 总 wall 9781s→242s | 同上 | no_pool.wall_s=9781.1 / with_pool.wall_s=242.1 |

## 5. E1 学习模块消融（6.2 节）

| 论文数值 | 数据来源 | 说明 |
|---|---|---|
| 冷启动 5 轮最终目标 21,225 | `results/hgnn_ablation_standalone.json` | A-cold, 89 节点实测 |
| 启发式热启动 4,531（**78.7% 降幅**）| 同上 | A-heuristic |
| 模拟 HGNN 4,656 | 同上 | A-gnn-simulated（中心性模拟，非真实训练）|
| ALNS 基线 6 走廊/0.359/2.3s | `results/alns_baseline.json` | |

## 6. CVaR 敏感性（Table 4 + 6.6 节，144 节点）

| 论文数值 | 数据来源 | 说明 |
|---|---|---|
| A1 (η=0) obj=80,781 / served 40.3% / CVaR 0.647 | `results/v10_e7_small_test.json` | 真实 CVaR 目标 |
| A9 (η=20) obj=80,913（相同——η<η*）| 同上 | 与 Prop crit-weight 一致 |
| η* ∈ [435, 15489] | **审稿人独立验证**（TRC_V10_audit 包 switch_table.csv）| 论文标注来源 |

## 7. 精确优化交叉验证（6.2/6.3 节）

| 论文数值 | 数据来源 |
|---|---|
| MILP=枚举 10/10 | `results/p0_enum_reference_correct.json` + `p0_final_crossval_v3.json` |
| Benders LB≤UB 10/10 | `results/v10_p0_04_lb_ub_check.json` |
| per-path Benders 5/10 exact（已知限制）| `results/v9_p0_5_final_crossval.json` |
| 统一弧流基线 y+r 10/10 预算 | `results/v10_p0_05_unified_baseline.json` |

## 8. 其他

| 论文数值 | 数据来源 |
|---|---|
| 空间相关扫描 | `results/spatial_correlation_study.json` + `a3_correlation_scan.json`（注意：部分 mismatch_cost 为负——论文已改为边界条件表述）|
| η-Pareto（η 0-50）| `results/cvar_pareto.json`（η<η* 区间，trade-off 小——与 Prop crit-weight 一致）|
| MILP 精确基线 | `results/p08_milp_baseline.json` |
| κ 7 边界测试 | `run_all.sh` 内嵌（中间瓶颈 0.2 / 共享 0.5 等）|

## 9. 审稿人独立验证数字（论文标注来源）

| 数字 | 来源 |
|---|---|
| η* ∈ [435, 15489] | TRC_V10_audit_2026-12-30.zip / switch_table.csv |
| m_crit 降额修正 8.84 | 同包 / calibrate.py |
| 12 倍容量 κ=0.839242 | 同包 / m12.json |

## 10. 已知限制（诚实披露）

- per-path Benders 精确对照 5/10（弧流参考 10/10）
- CVaR Pareto 在 η<η* 区间 trade-off 小
- HGNN 消融为模拟热启动（真实训练模型 pending）
- 576 节点弧流 LP 内存受限（33GB 机器）
- 城市数据需下载（data/README.md）
