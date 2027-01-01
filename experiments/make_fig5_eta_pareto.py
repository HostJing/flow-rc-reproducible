# -*- coding: utf-8 -*-
"""Figure 5 (Nature NPG Style):
  a  Measured risk-weight sensitivity sweep over eta in [0, 50] (E7, fixed list parser + symlog)
  b  Theoretical critical risk-weight regimes eta* in [435, 15489] (Proposition 8)

Data:   ../data/cvar_pareto.json
Output: ../figures/fig_eta_pareto.pdf
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Unified Nature Publishing Group (NPG) Editorial Palette
NPG_BLUE  = "#3C5488"
NPG_RED   = "#E64B35"
NPG_TEAL  = "#00A087"
NPG_OCHRE = "#E69F00"
INK       = "#111827"
SUBINK    = "#4B5563"
GRID      = "#E5E7EB"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.linewidth": 0.75,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUT_DIR    = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Correctly parse cvar_pareto.json whether list or dict
raw = json.load(open(os.path.join(DATA_DIR, "cvar_pareto.json")))
rows = raw if isinstance(raw, list) else (raw.get("sweep") or raw.get("rows") or raw.get("pareto") or [])
etas   = [r["eta"] for r in rows]
served = [r.get("served", r.get("mean_served", 0.0)) for r in rows]
cvar   = [r.get("CVaR90", r.get("cvar90", r.get("cvar", 0.0))) for r in rows]

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300)
fig.patch.set_facecolor("white")

# ==================== PANEL a: Measured eta Sensitivity Sweep ====================
ax_a.spines["top"].set_visible(False)
ax_a.yaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID, alpha=0.9, zorder=0)
ax_a.set_axisbelow(True)

l1 = ax_a.plot(etas, served, "o-", color=NPG_BLUE, linewidth=1.75, markersize=5.0,
               markeredgecolor="white", markeredgewidth=0.6,
               label="Mean served share", zorder=3)
ax_a.set_xscale("symlog", linthresh=1.0)
ax_a.set_xticks([0, 1, 2, 5, 10, 20, 50])
ax_a.get_xaxis().set_major_formatter(mtick.ScalarFormatter())
ax_a.set_xlabel(r"Risk-aversion weight $\eta$ (symlog scale)", color=INK)
ax_a.set_ylabel("Mean served share", color=NPG_BLUE, fontweight="bold")
ax_a.tick_params(axis="y", colors=NPG_BLUE)
ax_a.set_ylim(0.045, 0.082)

# Twin y-axis for CVaR_0.9 loss
ax_a2 = ax_a.twinx()
ax_a2.spines["top"].set_visible(False)
ax_a2.spines["right"].set_color(NPG_RED)
ax_a2.spines["right"].set_linewidth(0.75)
ax_a2.grid(False)
l2 = ax_a2.plot(etas, cvar, "s--", color=NPG_RED, linewidth=1.75, markersize=4.8,
                markeredgecolor="white", markeredgewidth=0.6,
                label=r"$\mathrm{CVaR}_{0.9}$ service loss", zorder=3)
ax_a2.set_ylabel(r"$\mathrm{CVaR}_{0.9}$ service loss", color=NPG_RED, fontweight="bold")
ax_a2.tick_params(axis="y", colors=NPG_RED)
ax_a2.set_ylim(0.925, 0.968)

# Subtle callout explaining plateau (eta << eta*)
ax_a.text(0.50, 0.12, r"Near-flat plateau ($\eta \ll \eta^*$, $n_{\mathrm{corr}}=10$)",
          transform=ax_a.transAxes, fontsize=7.3, color=SUBINK,
          ha="center", va="bottom",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor=GRID, lw=0.6))

# Combined legend
lines = l1 + l2
labels = [ln.get_label() for ln in lines]
ax_a.legend(lines, labels, frameon=False, fontsize=7.3, loc="upper right",
            bbox_to_anchor=(0.99, 0.97))
ax_a.text(-0.15, 1.07, "a", transform=ax_a.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_a.set_title(r"Measured $\eta$-sensitivity sweep (E7)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

# ==================== PANEL b: Critical Risk-Weight Regimes (Prop. 8) ====================
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.spines["left"].set_visible(False)

# Three clean Nature-tinted regime bands
ax_b.axvspan(0.2, 435,     color=NPG_BLUE,  alpha=0.10, zorder=0)
ax_b.axvspan(435, 15489,   color=NPG_OCHRE, alpha=0.14, zorder=0)
ax_b.axvspan(15489, 1e6,   color=NPG_TEAL,  alpha=0.12, zorder=0)

# Tested range bracket [0.2, 50]
ax_b.axvspan(0.2, 50, color=NPG_BLUE, alpha=0.12, ymin=0.0, ymax=0.22, zorder=1)
ax_b.plot([0.3, 50], [0.11, 0.11], color=NPG_BLUE, lw=2.2, solid_capstyle="butt", zorder=3)
ax_b.text(3.8, 0.16, r"Tested $\eta \in [0, 50]$" + "\n(Panel a & Table 4)",
          fontsize=6.9, color=NPG_BLUE, fontweight="bold", ha="center", va="bottom")

# Critical threshold vertical lines
ax_b.axvline(435,   color=NPG_RED, linestyle="--", linewidth=1.15, zorder=3)
ax_b.axvline(15489, color=NPG_RED, linestyle="--", linewidth=1.15, zorder=3)
ax_b.text(435,   0.95, r"$\eta^*_{\min}=435$",    fontsize=7.0, color=NPG_RED, fontweight="bold", ha="right", va="top", rotation=90)
ax_b.text(15489, 0.95, r"$\eta^*_{\max}=15{,}489$", fontsize=7.0, color=NPG_RED, fontweight="bold", ha="right", va="top", rotation=90)

# Clean regime labels
ax_b.text(9.0, 0.66, "Topology-invariant\nregime\n" + r"($\eta < \eta^*$)",
          fontsize=7.5, color=NPG_BLUE, fontweight="bold", ha="center", va="center")
ax_b.text(2600, 0.54, "Critical window\n" + r"$\eta^* \in [435,\, 15{,}489]$" + "\n(topology switches)",
          fontsize=6.9, color="#9A5B00", fontweight="bold", ha="center", va="center")
ax_b.text(1.3e5, 0.54, "Risk-averse\nregime\n" + r"($\eta > \eta^*$)" + "\nPareto trade-off",
          fontsize=7.0, color=NPG_TEAL, fontweight="bold", ha="center", va="center")

ax_b.set_xscale("log")
ax_b.set_xlim(0.2, 1e6)
ax_b.set_ylim(0, 1.0)
ax_b.set_yticks([])
ax_b.set_xlabel(r"Risk-aversion weight $\eta$ (log scale)", color=INK)
ax_b.text(-0.08, 1.07, "b", transform=ax_b.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_b.set_title(r"Critical risk-weight regimes (Proposition 8)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

fig.tight_layout(w_pad=2.6)
out_pdf = os.path.join(OUT_DIR, "fig_eta_pareto.pdf")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_pdf}")
