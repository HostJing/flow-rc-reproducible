# -*- coding: utf-8 -*-
"""Figure 5 (Nature NPG Editorial Style):
  a  Monotone incumbent convergence trajectories (Shenzhen-Nanshan, 89 nodes)
  b  Master-problem wall-clock scaling with vs. without cut-pool pruning (New York, log scale)

Data:   ../data/hgnn_ablation_standalone.json, ../data/b1_cut_management.json
Output: ../figures/fig_convergence_cutpool.pdf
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


def style_nature_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID, alpha=0.9, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)
fig.patch.set_facecolor("white")

# ==================== PANEL a: Monotone Incumbent Convergence ====================
abl = json.load(open(os.path.join(DATA_DIR, "hgnn_ablation_standalone.json")))
variant_styles = {
    "A-cold": ("Cold-start incumbent", NPG_BLUE, "o", "-"),
    "A-heuristic": ("Heuristic warm start", NPG_TEAL, "s", "-"),
    "A-gnn (centrality proxy, not trained HGNN)": ("GNN-proxy warm start", NPG_OCHRE, "^", "--"),
}

# Subtle warm-start zone shading at Round 0
ax_a.axvspan(-0.38, 0.48, color="#F1F5F9", alpha=0.85, zorder=0)
ax_a.axvline(0.48, color=SUBINK, linestyle=":", linewidth=0.8, alpha=0.55, zorder=1)
ax_a.text(0.05, 37.8, "Round 0\n(init)", fontsize=6.9, color=SUBINK,
          ha="center", va="top", fontweight="bold")

for v in abl:
    key = v["variant"]
    label, col, mk, ls = variant_styles.get(key, (key, SUBINK, "o", "-"))
    hist = v.get("incumbent_history", [])
    rounds = [h["round"] for h in hist if isinstance(h.get("objective"), (int, float))]
    objs   = [h["objective"] for h in hist if isinstance(h.get("objective"), (int, float))]
    if not rounds:
        continue
    mono = []
    best = float("inf")
    for o in objs:
        best = min(best, o)
        mono.append(best)

    if key == "A-cold":
        ax_a.plot(rounds, [o / 1e3 for o in objs], linestyle=":", color=col,
                  linewidth=1.05, alpha=0.55, label="Cold-start raw eval (per round)", zorder=2)

    ax_a.plot(rounds, [m / 1e3 for m in mono], linestyle=ls, marker=mk, color=col,
              label=label, linewidth=1.85, markersize=5.3,
              markeredgecolor="white", markeredgewidth=0.65, zorder=4)

# Transparent gap annotation reporting BOTH warm-start variants honestly
ax_a.annotate(
    "", xy=(5.0, 4.9), xytext=(5.0, 21.0),
    arrowprops=dict(arrowstyle="<->,head_width=0.2,head_length=0.3",
                    color=NPG_RED, lw=1.05),
)
ax_a.text(
    4.80, 13.0,
    "5-round incumbent vs. cold (21.2k):\n"
    r"Heuristic: 4.53k ($-78.7\%$)" + "\n"
    r"GNN-proxy: 4.66k ($-78.1\%$)",
    fontsize=7.0, color=NPG_RED, fontweight="bold", ha="right", va="center",
    bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=NPG_RED, lw=0.55, alpha=0.94),
)

style_nature_axes(ax_a)
ax_a.set_xlabel("Benders iteration (round 0 = warm start)", color=INK)
ax_a.set_ylabel(r"Objective value ($\times 10^3$)", color=INK)
ax_a.set_xticks([0, 1, 2, 3, 4, 5])
ax_a.set_xlim(-0.38, 5.45)
ax_a.set_ylim(0, 39.8)
ax_a.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.94,
            fontsize=7.1, loc="upper right", handlelength=2.0, labelspacing=0.32)
ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=12.0,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_a.set_title("Monotone incumbent convergence (Shenzhen–Nanshan)", loc="left",
               pad=9, fontsize=9.0, fontweight="bold", color=INK)

# ==================== PANEL b: NY Cut-Pool Management (Log Scale) ====================
b1 = json.load(open(os.path.join(DATA_DIR, "b1_cut_management.json")))
no_pool   = b1["no_pool"]["master_times"]
with_pool = b1["with_pool"]["master_times"]
iters = list(range(1, len(no_pool) + 1))

ax_b.fill_between(iters[14:], with_pool[14:], no_pool[14:],
                  color=NPG_RED, alpha=0.09, zorder=1)

ax_b.semilogy(iters, no_pool, "o-", color=NPG_RED, label="Without cut-pool pruning",
              linewidth=1.8, markersize=4.6, markeredgecolor="white",
              markeredgewidth=0.55, zorder=3)
ax_b.semilogy(iters, with_pool, "s-", color=NPG_TEAL, label="With cut-pool pruning",
              linewidth=1.8, markersize=4.6, markeredgecolor="white",
              markeredgewidth=0.55, zorder=4)

ax_b.axvline(15.5, color=SUBINK, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
ax_b.text(15.2, 0.0055, "Cut-pool pruning\nactivates (iter 16)", fontsize=6.9, color=SUBINK,
          ha="right", va="bottom")

ax_b.annotate("2,199.4 s\n(total 9,781 s)", xy=(20, no_pool[-1]),
              xytext=(12.2, 3200), fontsize=7.2, color=NPG_RED, fontweight="bold",
              ha="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NPG_RED, lw=0.55, alpha=0.94),
              arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3",
                              color=NPG_RED, lw=0.8, shrinkB=4))

ax_b.annotate("22.6 s (97× faster)\n(total 242 s, 40.4×)", xy=(20, with_pool[-1]),
              xytext=(11.2, 0.14), fontsize=7.2, color=NPG_TEAL, fontweight="bold",
              ha="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NPG_TEAL, lw=0.55, alpha=0.94),
              arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3",
                              color=NPG_TEAL, lw=0.8, shrinkB=4,
                              connectionstyle="arc3,rad=0.22"))

style_nature_axes(ax_b)
ax_b.set_xlabel("Benders iteration", color=INK)
ax_b.set_ylabel("Master solve time (s, log scale)", color=INK)
ax_b.set_xticks([1, 5, 10, 15, 20])
ax_b.set_xlim(0.4, 21.0)
ax_b.set_ylim(1e-3, 2.0e4)
ax_b.legend(frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.94,
            fontsize=7.2, loc="upper left", handlelength=2.0)
ax_b.text(-0.14, 1.07, "b", transform=ax_b.transAxes, fontsize=12.0,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_b.set_title("Cut-pool management scaling (New York stress test)", loc="left",
               pad=9, fontsize=9.0, fontweight="bold", color=INK)

fig.tight_layout(w_pad=2.4)
out_pdf = os.path.join(OUT_DIR, "fig_convergence_cutpool.pdf")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.close(fig)
print(f"Saved {out_pdf}")
