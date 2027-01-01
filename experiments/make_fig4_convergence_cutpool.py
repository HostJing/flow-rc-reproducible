# -*- coding: utf-8 -*-
"""Figure 4 (Nature NPG Style):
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


def style_nature_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID, alpha=0.9, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300)
fig.patch.set_facecolor("white")

# ==================== PANEL a: Monotone Incumbent Convergence ====================
abl = json.load(open(os.path.join(DATA_DIR, "hgnn_ablation_standalone.json")))
variant_styles = {
    "A-cold": ("Cold-start Benders", NPG_BLUE, "o", "-"),
    "A-heuristic": ("Heuristic warm start", NPG_TEAL, "s", "-"),
    "A-gnn (centrality proxy, not trained HGNN)": ("GNN-proxy warm start", NPG_OCHRE, "^", "--"),
}

# Plot raw per-round evaluations (faint) + monotone incumbent envelope (bold)
for v in abl:
    key = v["variant"]
    label, col, mk, ls = variant_styles.get(key, (key, SUBINK, "o", "-"))
    hist = v.get("incumbent_history", [])
    rounds = [h["round"] for h in hist if isinstance(h.get("objective"), (int, float))]
    objs   = [h["objective"] for h in hist if isinstance(h.get("objective"), (int, float))]
    if not rounds:
        continue
    # Compute monotone incumbent envelope (running minimum, matching Monotone Improvement Gate)
    mono = []
    best = float("inf")
    for o in objs:
        best = min(best, o)
        mono.append(best)

    # Show raw cold-start trajectory subtly as reference
    if key == "A-cold":
        ax_a.plot(rounds, [o / 1e3 for o in objs], linestyle=":", color=col,
                  linewidth=0.9, alpha=0.45, zorder=2)

    ax_a.plot(rounds, [m / 1e3 for m in mono], linestyle=ls, marker=mk, color=col,
              label=label, linewidth=1.8, markersize=5.2,
              markeredgecolor="white", markeredgewidth=0.6, zorder=4)

# Clean gap annotation between cold-start final (21.22k) and warm-start incumbent (4.53k)
ax_a.annotate(
    "", xy=(5.0, 4.75), xytext=(5.0, 21.0),
    arrowprops=dict(arrowstyle="<->,head_width=0.2,head_length=0.3",
                    color=NPG_RED, lw=1.0),
)
ax_a.text(4.82, 12.9, r"$-78.7\%$ incumbent" + "\n(21.2k vs. 4.5k)",
          fontsize=7.3, color=NPG_RED, fontweight="bold", ha="right", va="center")

style_nature_axes(ax_a)
ax_a.set_xlabel("Benders iteration (round 0 = warm start)", color=INK)
ax_a.set_ylabel(r"Best incumbent objective ($\times 10^3$)", color=INK)
ax_a.set_xticks([0, 1, 2, 3, 4, 5])
ax_a.set_xlim(-0.35, 5.45)
ax_a.set_ylim(0, 39.5)
ax_a.legend(frameon=False, fontsize=7.4, loc="upper right", handlelength=2.0)
ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_a.set_title("Monotone incumbent convergence (Shenzhen–Nanshan)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

# ==================== PANEL b: NY Cut-Pool Management (Log Scale) ====================
b1 = json.load(open(os.path.join(DATA_DIR, "b1_cut_management.json")))
no_pool   = b1["no_pool"]["master_times"]
with_pool = b1["with_pool"]["master_times"]
iters = list(range(1, len(no_pool) + 1))

# Subtle shaded speedup region between curves after pruning activates (iter >= 15)
ax_b.fill_between(iters[14:], with_pool[14:], no_pool[14:],
                  color=NPG_RED, alpha=0.08, zorder=1)

ax_b.semilogy(iters, no_pool, "o-", color=NPG_RED, label="Without cut-pool pruning",
              linewidth=1.7, markersize=4.4, markeredgecolor="white",
              markeredgewidth=0.5, zorder=3)
ax_b.semilogy(iters, with_pool, "s-", color=NPG_TEAL, label="With cut-pool pruning",
              linewidth=1.7, markersize=4.4, markeredgecolor="white",
              markeredgewidth=0.5, zorder=4)

# Pruning onset vertical cue
ax_b.axvline(15.5, color=SUBINK, linestyle=":", linewidth=0.85, alpha=0.65, zorder=2)
ax_b.text(15.25, 0.012, "Pool pruning\nactivates", fontsize=6.9, color=SUBINK,
          ha="right", va="bottom")

# Endpoint annotations + 97x vertical bracket
ax_b.annotate("2,199.4 s\n(total 9,781 s)", xy=(20, no_pool[-1]),
              xytext=(13.2, 2600), fontsize=7.2, color=NPG_RED, fontweight="bold",
              ha="center",
              arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3",
                              color=NPG_RED, lw=0.75, shrinkB=4))
ax_b.annotate("22.6 s (97× faster)\n(total 242 s)", xy=(20, with_pool[-1]),
              xytext=(13.0, 0.32), fontsize=7.2, color=NPG_TEAL, fontweight="bold",
              ha="center",
              arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3",
                              color=NPG_TEAL, lw=0.75, shrinkB=4,
                              connectionstyle="arc3,rad=0.18"))

style_nature_axes(ax_b)
ax_b.set_xlabel("Benders iteration", color=INK)
ax_b.set_ylabel("Master solve time (s, log scale)", color=INK)
ax_b.set_xticks([1, 5, 10, 15, 20])
ax_b.set_xlim(0.4, 21.0)
ax_b.set_ylim(1e-3, 1.4e4)
ax_b.legend(frameon=False, fontsize=7.4, loc="upper left", handlelength=2.0)
ax_b.text(-0.14, 1.07, "b", transform=ax_b.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_b.set_title("Cut-pool management scaling (New York adversarial)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

fig.tight_layout(w_pad=2.4)
out_pdf = os.path.join(OUT_DIR, "fig_convergence_cutpool.pdf")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_pdf}")
