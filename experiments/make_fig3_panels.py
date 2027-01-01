# -*- coding: utf-8 -*-
"""Figure 3 (Nature NPG Style):
  a  Synthetic-city resilience response surface (E4, 576-node bidirectional grid)
  b  Cross-city corridor value across four urban networks (E6, full 4-point curves)

Data:   ../data/e_matrix_v3.json, ../data/e6_corrected.json
Output: ../figures/fig_e4_e6_panels.pdf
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
NPG_CYAN  = "#4DBBD5"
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

# ==================== PANEL a: E4 Synthetic Response Surface ====================
e4 = json.load(open(os.path.join(DATA_DIR, "e_matrix_v3.json")))["e4"]
ff_specs = [
    ("inf",   r"$\mathrm{FF}=\infty$",   NPG_BLUE,  "o", "-"),
    ("2.0x",  r"$\mathrm{FF}=2.0\times$", NPG_OCHRE, "s", "-"),
    ("1.0x",  r"$\mathrm{FF}=1.0\times$", NPG_TEAL,  "^", "-"),
    ("0.5x",  r"$\mathrm{FF}=0.5\times$", NPG_CYAN,  "D", "-"),
    ("0.25x", r"$\mathrm{FF}=0.25\times$", NPG_RED,  "v", "-"),
]

for key, label, col, mk, ls in ff_specs:
    rows = e4[key]
    ks = [r["k"] for r in rows]
    ss = [r["served"] for r in rows]
    ax_a.plot(ks, ss, linestyle=ls, marker=mk, color=col, label=label,
              linewidth=1.65, markersize=5.0, markeredgecolor="white",
              markeredgewidth=0.55, zorder=3)

# Invariance reference line & clean callouts
ax_a.axhline(0.145, color=NPG_BLUE, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
ax_a.annotate(
    "Resilience invariance\n" + r"($\approx 0.145$, Prop. 1)",
    xy=(20, 0.1456), xytext=(15.5, 0.112),
    fontsize=7.3, color=NPG_BLUE, fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32",
                    color=NPG_BLUE, lw=0.75, shrinkA=2, shrinkB=4),
)
ax_a.annotate(
    r"$3.7\times$ gain ($0.006 \to 0.023$)" + "\n" + r"at $m=0.25$",
    xy=(40, 0.0228), xytext=(19.5, 0.068),
    fontsize=7.3, color=NPG_RED, fontweight="bold",
    ha="center",
    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32",
                    color=NPG_RED, lw=0.75, shrinkA=2, shrinkB=4,
                    connectionstyle="arc3,rad=0.12"),
)

style_nature_axes(ax_a)
ax_a.set_xlabel(r"Activated corridors $k$", color=INK)
ax_a.set_ylabel("Mean served share", color=INK)
ax_a.set_xticks([0, 10, 20, 30, 40])
ax_a.set_xlim(-2.2, 43.0)
ax_a.set_ylim(-0.005, 0.178)
ax_a.legend(frameon=False, fontsize=7.2, loc="center left", bbox_to_anchor=(0.01, 0.57),
            handlelength=1.8, labelspacing=0.35)
ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_a.set_title("Synthetic-city resilience response surface (E4)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

# ==================== PANEL b: E6 Cross-City Full 4-Point Curves ====================
e6 = json.load(open(os.path.join(DATA_DIR, "e6_corrected.json")))
city_specs = [
    ("shenzhen_nanshan", "Shenzhen–Nanshan", 0.31, "+158%", NPG_BLUE,  "o", (41.4, 0.733)),
    ("almaty_center",    "Almaty",           0.42, "+25%",  NPG_TEAL,  "^", (41.4, 0.675)),
    ("los_angeles",      "Los Angeles",      0.24, "+167%", NPG_OCHRE, "s", (41.4, 0.465)),
    ("new_york",         "New York",         0.28, "+571%", NPG_RED,   "D", (41.4, 0.389)),
]

for key, label, kappa, gain, col, mk, txt_pos in city_specs:
    curve = e6[key]["curve"]
    ks = [pt["k"] for pt in curve]
    ss = [pt["served"] for pt in curve]
    ax_b.plot(ks, ss, linestyle="-", marker=mk, color=col,
              linewidth=1.75, markersize=5.2, markeredgecolor="white",
              markeredgewidth=0.6, zorder=3)
    # Direct right-hand editorial label (Nature style, no cluttered legend box)
    ax_b.text(txt_pos[0], txt_pos[1],
              f"{label}\n" + r"$\kappa_{\mathrm{base}}$=" + f"{kappa:.2f} ({gain})",
              fontsize=7.0, color=col, fontweight="bold",
              va="center", ha="left", linespacing=1.15)

style_nature_axes(ax_b)
ax_b.set_xlabel(r"Activated corridors $k$", color=INK)
ax_b.set_ylabel("Mean served share", color=INK)
ax_b.set_xticks([0, 10, 20, 30, 40])
ax_b.set_xlim(-2.2, 60.5)  # extra right margin for clean direct labels
ax_b.set_ylim(0.0, 0.84)
ax_b.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
ax_b.text(-0.14, 1.07, "b", transform=ax_b.transAxes, fontsize=11.5,
          fontweight="bold", color=INK, va="bottom", ha="left")
ax_b.set_title("Cross-city corridor value under uniform protocol (E6)", loc="left",
               pad=8, fontsize=8.8, fontweight="bold", color=INK)

fig.tight_layout(w_pad=2.4)
out_pdf = os.path.join(OUT_DIR, "fig_e4_e6_panels.pdf")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved {out_pdf}")
