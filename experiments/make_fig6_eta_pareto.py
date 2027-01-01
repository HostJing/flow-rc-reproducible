# -*- coding: utf-8 -*-
"""Figure 6 (Nature NPG Editorial Style):
  a  Exact piecewise-constant CVaR_0.9 sensitivity on true symlog scale (10 instances)
  b  Instance-level critical thresholds eta* & exact before/after CVaR_0.9 reduction (Prop. 4)

Data:   ../data/eta_step_curve_10seeds.json, ../data/eta_pareto_10seeds_table.json,
        ../data/eta_star_10seeds_n3.json
Output: ../figures/fig_eta_pareto.pdf
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Unified Nature Publishing Group (NPG) Editorial Palette
NPG_BLUE  = "#3C5488"
NPG_RED   = "#E64B35"
NPG_TEAL  = "#00A087"
NPG_OCHRE = "#E69F00"
INK       = "#0F172A"
SUBINK    = "#475569"
GRID      = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.4,
    "ytick.major.size": 3.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUT_DIR    = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

steps   = json.load(open(os.path.join(DATA_DIR, "eta_step_curve_10seeds.json")))
pareto  = json.load(open(os.path.join(DATA_DIR, "eta_pareto_10seeds_table.json")))
exact10 = json.load(open(os.path.join(DATA_DIR, "eta_star_10seeds_n3.json")))

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)
fig.patch.set_facecolor("white")

# ==================== PANEL a: True Symlog Piecewise-Constant Step Curves ====================
s_etas   = [r["eta"] for r in steps if r["eta"] <= 100000.0]
s_served = [r["mean_served"] for r in steps if r["eta"] <= 100000.0]
s_cvar   = [r["mean_cvar"] for r in steps if r["eta"] <= 100000.0]

# Highlighted Table 5 checkpoints
p_etas   = [r["eta"] for r in pareto]
p_served = [r["mean_served_pct"] / 100.0 for r in pareto]
p_cvar   = [r["mean_cvar"] for r in pareto]

ax_a.set_xscale("symlog", linthresh=20.0, linscale=0.55)

# Objective regime shading aligned to EXACT eta*_min = 493.4
ax_a.axvspan(0, 493.4, color=NPG_BLUE, alpha=0.065, zorder=0)
ax_a.axvspan(493.4, 1.15e5, color=NPG_OCHRE, alpha=0.07, zorder=0)
ax_a.axvline(493.4, color=NPG_RED, linestyle="--", linewidth=0.95, alpha=0.85, zorder=1)

ax_a.text(28, 0.806, "Topology-invariant\n" + r"($\eta < \eta^*_{\min}=493$)", ha="center", va="top",
          fontsize=7.0, color=NPG_BLUE, fontweight="bold")
ax_a.text(1.1e4, 0.806, r"Risk-averse switching ($\eta \geq \eta^*_{\min}$)", ha="center", va="top",
          fontsize=7.0, color="#9A5B00", fontweight="bold")

ax_a.spines["top"].set_visible(False)
ax_a.yaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID, alpha=0.9, zorder=0)
ax_a.set_axisbelow(True)

# Exact piecewise-constant step curve + Table 5 checkpoint markers
l1 = ax_a.step(s_etas, s_served, where="post", color=NPG_BLUE, linewidth=1.8,
               label="Mean served share", zorder=3)
ax_a.scatter(p_etas, p_served, color=NPG_BLUE, s=30, marker="o",
             edgecolors="white", linewidths=0.65, zorder=4)

ax_a.set_xlim(-2, 1.15e5)
ax_a.set_ylim(0.58, 0.82)
ax_a.set_xticks([0, 20, 500, 2500, 15000, 70000])
ax_a.set_xticklabels(["0", "20", "500", "2.5k", "15k", "70k"])
ax_a.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
ax_a.set_xlabel(r"Risk-aversion weight $\eta$ (true symlog scale)", color=INK)
ax_a.set_ylabel("Mean served demand share", color=NPG_BLUE, fontweight="bold")
ax_a.tick_params(axis="y", colors=NPG_BLUE)

# Twin axis for CVaR_0.9 service loss (honest, non-exaggerated scale 0.34-0.48)
ax_a2 = ax_a.twinx()
ax_a2.spines["top"].set_visible(False)
ax_a2.spines["right"].set_color(NPG_RED)
ax_a2.spines["right"].set_linewidth(0.8)
ax_a2.grid(False)

l2 = ax_a2.step(s_etas, s_cvar, where="post", color=NPG_RED, linestyle="--",
                linewidth=1.8, label=r"Mean $\mathrm{CVaR}_{0.9}$ loss", zorder=4)
ax_a2.scatter(p_etas, p_cvar, color=NPG_RED, s=28, marker="s",
              edgecolors="white", linewidths=0.65, zorder=5)
ax_a2.set_ylabel(r"Mean $\mathrm{CVaR}_{0.9}$ service loss", color=NPG_RED, fontweight="bold")
ax_a2.tick_params(axis="y", colors=NPG_RED)
ax_a2.set_ylim(0.34, 0.48)

# Crisp endpoint data callout
ax_a2.annotate(
    r"$\mathrm{CVaR}_{0.9}$: $0.448 \to 0.382$ ($-14.7\%$)" + "\n"
    r"Served: $75.2\% \to 68.7\%$ (7/10 switched)",
    xy=(70000, 0.3819), xytext=(12000, 0.356),
    fontsize=6.9, fontweight="bold", color=NPG_RED, ha="center",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NPG_RED, lw=0.6, alpha=0.95),
    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32",
                    color=NPG_RED, lw=0.8, connectionstyle="arc3,rad=0.12"),
)

lines = l1 + l2
labels = [ln.get_label() for ln in lines]
ax_a.legend(lines, labels, frameon=True, facecolor="white", edgecolor=GRID,
            framealpha=0.95, fontsize=7.0, loc="lower left")
ax_a.text(-0.15, 1.07, "a", transform=ax_a.transAxes, fontsize=12.0,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_a.set_title(r"Exact $\eta$-sensitivity across critical threshold (10 instances)", loc="left",
               pad=9, fontsize=9.0, fontweight="bold", color=INK)

# ==================== PANEL b: Cleveland Dot-Plot of Exact eta* & Before->After CVaR ====================
sw = [r for r in exact10["results"] if r["eta_star"] is not None]
sw.sort(key=lambda r: r["eta_star"])
y_idx    = np.arange(len(sw))
eta_vals = [r["eta_star"] for r in sw]
seed_lbl = [f"Seed {r['seed']}" for r in sw]

ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.xaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID, alpha=0.9, zorder=0)
ax_b.set_axisbelow(True)

ax_b.set_xscale("log")
ax_b.set_xlim(250, 2.2e6)
ax_b.set_ylim(-0.75, len(sw) - 0.02)
ax_b.axvspan(493.4, 61549.7, color=NPG_OCHRE, alpha=0.07, zorder=0)

med_eta = 12665.3
ax_b.axvline(med_eta, color=NPG_TEAL, linestyle="--", linewidth=1.15, zorder=2)
ax_b.text(med_eta * 0.85, 6.48, r"Median $\eta^* = 12{,}665$", color=NPG_TEAL,
          fontsize=7.2, fontweight="bold", va="center", ha="right",
          bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=NPG_TEAL, lw=0.65, alpha=0.95))

# Clean Cleveland dot-plot: faint horizontal guide across full row (no misleading log-bar length!)
for yi, rec in zip(y_idx, sw):
    ev = rec["eta_star"]
    c0 = rec["p0"]["cvar"]
    c1 = rec["p_inf"]["cvar"]
    rr = (c1 - c0) / c0 * 100.0
    ax_b.axhline(yi, color=GRID, linewidth=0.75, linestyle="-", zorder=1)
    c_dot = NPG_RED if rr <= -15.0 else NPG_BLUE
    ax_b.scatter(ev, yi, color=c_dot, s=46, zorder=4, edgecolors="white", linewidths=0.7)
    ax_b.text(ev * 1.28, yi,
              f"$\\eta^*={ev:,.0f}$   ({c0:.2f}$\\to${c1:.2f}, {rr:+.1f}%)",
              va="center", ha="left", fontsize=6.9,
              color=(NPG_RED if rr <= -15.0 else INK),
              fontweight=("bold" if rr <= -15.0 else "normal"))

ax_b.set_yticks(y_idx)
ax_b.set_yticklabels(seed_lbl)
ax_b.set_xticks([1e3, 1e4, 1e5, 1e6])
ax_b.set_xlabel(r"Critical risk weight $\eta^*$ (log scale) & exact $\mathrm{CVaR}_{0.9}$ shift", color=INK)
ax_b.text(-0.14, 1.07, "b", transform=ax_b.transAxes, fontsize=12.0,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_b.set_title(r"Instance-level $\eta^*$ & tail-risk reduction (Proposition 4)", loc="left",
               pad=9, fontsize=9.0, fontweight="bold", color=INK)

ax_b.text(0.985, 0.04, "3/10 instances (Seeds 1, 7, 8)\nalready attain min " + r"$\mathrm{CVaR}_{0.9}$ at $\eta=0$",
          transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.8, color=SUBINK,
          bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.65, alpha=0.95))

fig.tight_layout(w_pad=2.6)
out_pdf = os.path.join(OUT_DIR, "fig_eta_pareto.pdf")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.close(fig)
print(f"Saved {out_pdf}")
