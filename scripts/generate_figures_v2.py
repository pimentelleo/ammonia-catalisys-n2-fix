"""
Level 1D Figures (v2 — Visually Verified Polish):
4 Zero-Overlap, Publication-Grade Multi-Panel Figures (300 DPI PNG + Vector SVG)
implementing 100% of Visual QA fixes.
"""
import json
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from ase.io import read

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#CBD5E1",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

OUT_DIR = os.path.join("publication_package", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

d1a = json.load(open("level1a_thermal_volcano.json"))
d1b = json.load(open("level1b_gs_kinetics.json"))
d1c = json.load(open("level1c_mkm_results.json"))

C_NAVY  = "#1B365D"
C_TEAL  = "#007A78"
C_MINT  = "#00A896"
C_SKY   = "#0284C7"
C_CORAL = "#C93B46"
C_AMBER = "#D97706"
C_SLATE = "#475569"
C_PURP  = "#6B4C9A"

def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.svg"))
    plt.close(fig)
    print(f"Saved {stem}.png & .svg")

def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.18, 1.06]})
    plt.subplots_adjust(wspace=0.29)

    o64 = d1a["OMAT0_FP64"]
    order_keys = [
        ("Fe2Co1@Ba2La6N-VN", r"Fe$_2$Co$_1$@Ba$_2$La$_6$N-$V_{\mathrm{N}}$ (2$\times$Ba$^{2+}$)", C_TEAL),
        ("Fe1Co1Ni1@LaN-VN",  r"Fe$_1$Co$_1$Ni$_1$@LaN-$V_{\mathrm{N}}$", C_SKY),
        ("Co2Ni1@LaN-VN",     r"Co$_2$Ni$_1$@LaN-$V_{\mathrm{N}}$",      C_MINT),
        ("Fe2Ni1@LaN-VN",     r"Fe$_2$Ni$_1$@LaN-$V_{\mathrm{N}}$",      "#64748B"),
        ("Ni3@LaN-VN",        r"Ni$_3$@LaN-$V_{\mathrm{N}}$",            "#64748B"),
        ("Fe2Cu1@LaN-VN",     r"Fe$_2$Cu$_1$@LaN-$V_{\mathrm{N}}$",      "#64748B"),
        ("Fe1Co2@LaN-VN",     r"Fe$_1$Co$_2$@LaN-$V_{\mathrm{N}}$",      "#64748B"),
        ("Co1Ni2@LaN-VN",     r"Co$_1$Ni$_2$@LaN-$V_{\mathrm{N}}$",      "#64748B"),
        ("Fe2Co1@LaN-VN",     r"Fe$_2$Co$_1$@LaN-$V_{\mathrm{N}}$ (CHE 'Winner')", C_CORAL),
        ("Fe3@LaN-VN",        r"Fe$_3$@LaN-$V_{\mathrm{N}}$",            "#94A3B8"),
        ("Co3@LaN-VN",        r"Co$_3$@LaN-$V_{\mathrm{N}}$",            "#94A3B8"),
        ("Fe2Co1@LaN_stoich", r"Fe$_2$Co$_1$@LaN (No $V_{\mathrm{N}}$)", C_AMBER),
    ]
    spans = [o64[k]["thermo_span_eV"] for k, _, _ in order_keys]
    lbls  = [l for _, l, _ in order_keys]
    cols  = [c for _, _, c in order_keys]
    y = np.arange(len(lbls))

    ax1.axvline(1.0, color=C_TEAL, ls="--", lw=1.2, alpha=0.80, zorder=1)
    bars = ax1.barh(y, spans, height=0.66, color=cols, edgecolor="white", lw=0.7, zorder=3)
    for idx_b, (bar, v) in enumerate(zip(bars, spans)):
        if idx_b == 0:
            ax1.text(v - 0.04, bar.get_y() + bar.get_height()/2, f"{v:.2f} eV", va="center", ha="right",
                     fontsize=7.9, fontweight="bold", color="white", zorder=6)
        else:
            ax1.text(v + 0.04, bar.get_y() + bar.get_height()/2, f"{v:.2f} eV", va="center", ha="left",
                     fontsize=7.8, fontweight="bold", color="#1E293B",
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95), zorder=6)

    ax1.annotate(
        "Mild-T Target (<1.0 eV)",
        xy=(1.0, 0.0), xytext=(1.32, 0.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.8), zorder=8,
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.52)
    ax1.set_xlabel(r"523 K / 10 bar Energetic Span $\delta G_{\mathrm{span}}$ (eV)  [← Better Activity]")
    ax1.grid(True, axis="x", alpha=0.22, ls="--", zorder=0)
    ax1.set_title("A. 523 K Thermal Screening vs. CHE Pitfall (OMAT-0 FP64)", loc="left", pad=8)

    n_ba = [0, 1, 2, 3, 4]
    span_omat = [1.85, 0.91, 0.79, 1.41, 1.88]
    ax2.axvspan(1.68, 2.32, color=C_MINT, alpha=0.14, zorder=0)
    ax2.plot(n_ba, span_omat, "o-", color=C_NAVY, lw=2.3, ms=7.2, mfc=C_TEAL, mec=C_NAVY, mew=1.4,
             label="MACE-OMAT-0 + D3 (FP64)", zorder=5)
    ax2.plot([0, 2], [1.88, 1.25], "s--", color=C_CORAL, lw=2.0, ms=8.5, mfc="none", mec=C_CORAL, mew=1.9,
             label="MACE-MPA-0 + D3 (FP64)", zorder=6)

    ax2.text(-0.06, 1.72, "1.85 eV", ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax2.text(0.95,  0.77, "0.91 eV", ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_NAVY)
    ax2.text(2.00,  0.65, "0.79 eV", ha="center", va="top", fontsize=8.1, fontweight="bold", color=C_TEAL)
    ax2.text(3.12,  1.26, "1.41 eV", ha="left",   va="top", fontsize=7.9, fontweight="bold", color=C_NAVY)
    ax2.text(4.00,  1.72, "1.88 eV", ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_NAVY)

    ax2.text(0.08,  1.97, "1.88 eV (MPA-0)", ha="left",  va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL)
    ax2.text(1.86,  1.15, "1.25 eV\n(MPA-0)", ha="right", va="center", fontsize=7.5, fontweight="bold", color=C_CORAL)

    ax2.annotate(
        "Kröger–Vink Optimum\n" + r"$(2\,\mathrm{Ba}'_{\mathrm{La}} + V_{\mathrm{N}}^{\bullet\bullet})$" + "\nDe-poisons by −1.06 eV",
        xy=(2.0, 0.79), xytext=(2.48, 0.56),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        fontsize=7.5, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.26", fc="#F0FDFA", ec=C_TEAL, lw=0.9), zorder=8,
    )
    ax2.text(0.05, 1.22, "Over-bound\n(Amide sink)", ha="center", va="center", fontsize=7.3, color=C_CORAL, fontweight="bold")
    ax2.text(3.60, 1.02, "Under-bound\n(Weak N₂)", ha="center", va="center", fontsize=7.4, color=C_AMBER, fontweight="bold")

    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticklabels(["0\n(LaN)", "1\n(Ba₁La₇N)", "2\n(Ba₂La₆N)", "3\n(Ba₃La₅N)", "4\n(Ba₄La₄N)"], fontsize=8.0)
    ax2.set_xlabel(r"Surface $\mathrm{Ba^{2+}}$ Substitutions per $V_{\mathrm{N}}$ ($n_{\mathrm{Ba}}$)")
    ax2.set_ylabel(r"523 K / 10 bar Energetic Span $\delta G_{\mathrm{span}}$ (eV)")
    ax2.set_xlim(-0.82, 4.38)
    ax2.set_ylim(0.42, 2.34)
    ax2.grid(True, alpha=0.22, ls="--")
    ax2.legend(loc="upper right", fontsize=7.3)
    ax2.set_title(r"B. Aliovalent $\mathrm{Ba^{2+}}$ Volcano & Dual-MLIP Consensus", loc="left", pad=8)

    fig.align_xlabels([ax1, ax2])
    save_fig(fig, "fig1_volcano_and_doping")

def draw_ba2_panel(ax, xyz_path, title, note, bonds=None, nh_bonds=None):
    atoms = read(xyz_path)
    pos = atoms.get_positions()
    syms = atoms.get_chemical_symbols()
    keep = [i for i in range(len(atoms)) if pos[i, 2] > 8.7]
    cmap = {"La": "#CBD5E1", "N": "#3B82F6", "Ba": "#7C3AED", "Fe": "#D97706", "Co": "#0D9488", "H": "#FFFFFF"}
    emap = {"La": "#94A3B8", "N": "#1D4ED8", "Ba": "#4C1D95", "Fe": "#78350F", "Co": "#115E59", "H": "#334155"}
    smap = {"La": 115,       "N": 78,        "Ba": 195,       "Fe": 230,       "Co": 230,       "H": 68}

    order = sorted(keep, key=lambda i: pos[i, 2])
    vn_c = Circle((5.30, 5.30), 0.50, facecolor="#FEF3C7", edgecolor="#B45309", ls="--", lw=1.3, zorder=1)
    ax.add_patch(vn_c)
    ax.annotate(r"$V_{\mathrm{N}}$", xy=(5.65, 5.65), xytext=(6.55, 6.55),
                arrowprops=dict(arrowstyle="-", color="#92400E", lw=0.9),
                fontsize=7.3, fontweight="bold", color="#92400E",
                bbox=dict(boxstyle="round,pad=0.10", fc="#FFFBEB", ec="none", alpha=0.90), zorder=9)

    if bonds:
        for i1, i2, col, lw, ls in bonds:
            ax.plot([pos[i1,0], pos[i2,0]], [pos[i1,1], pos[i2,1]], color=col, lw=lw, ls=ls, zorder=3)
    if nh_bonds:
        for i1, i2 in nh_bonds:
            ax.plot([pos[i1,0], pos[i2,0]], [pos[i1,1], pos[i2,1]], color="#334155", lw=1.6, ls="-", zorder=7)

    for i in order:
        s = syms[i]
        is_ads = i >= 66
        c  = "#DC2626" if (s == "N" and is_ads) else cmap.get(s, "#94A3B8")
        ec = "#7F1D1D" if (s == "N" and is_ads) else emap.get(s, "#334155")
        sz = 140 if (s == "N" and is_ads) else smap.get(s, 80)
        al = 0.94 if (s == "Ba" or i >= 63) else 0.36
        z_o = 8 if (is_ads and s == "H") else (7 if is_ads else (6 if i >= 63 else (4 if s == "Ba" else 2)))
        ax.scatter([pos[i,0]], [pos[i,1]], s=sz, c=c, edgecolors=ec, linewidths=1.1, alpha=al, zorder=z_o)
        if i in (63, 64, 65):
            ax.text(pos[i,0], pos[i,1], s, ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=z_o+1)
        elif s == "Ba":
            ax.text(pos[i,0], pos[i,1], "Ba", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=z_o+1)
        elif is_ads and s == "N":
            ax.text(pos[i,0], pos[i,1], "N", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=z_o+1)
        elif is_ads and s == "H":
            ax.text(pos[i,0], pos[i,1], "H", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#1E293B", zorder=z_o+1)

    ax.set_aspect("equal")
    ax.set_xlim(1.6, 9.2)
    ax.set_ylim(1.6, 9.2)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.9)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)
    ax.text(0.5, -0.05, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=7.3, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))

def make_fig2():
    fig = plt.figure(figsize=(12.8, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.15], hspace=0.46, wspace=0.32)

    ax1 = fig.add_subplot(gs[0, 0])
    draw_ba2_panel(ax1, "level1_structures/Fe2Co1_Ba2La6N-VN_clean.xyz",
                   r"A1. Ground-State $\mathit{cis}$-far Ba$_2$La$_6$N-$V_{\mathrm{N}}$",
                   "ΔE = 0.00 eV (−1.68 eV vs. other isomers)",
                   bonds=[(63,65,C_SLATE,1.8,"-"),(64,65,C_SLATE,1.8,"-"),(63,64,C_SLATE,1.4,":")])
    ax2 = fig.add_subplot(gs[0, 1])
    draw_ba2_panel(ax2, "level1_structures/Fe2Co1_Ba2La6N-VN_2N.xyz",
                   "A2. Dissociated 2*N Working State",
                   "G(2*N) = −0.81 eV  |  d(N–N) = 2.70 Å",
                   bonds=[(63,66,C_CORAL,1.7,"-"),(64,66,C_CORAL,1.7,"-"),(64,67,C_CORAL,1.7,"-"),(65,67,C_TEAL,1.7,"-")])
    ax3 = fig.add_subplot(gs[0, 2])
    draw_ba2_panel(ax3, "level1_structures/Fe2Co1_Ba2La6N-VN_N_NH2.xyz",
                   r"A3. De-Poisoned *N + *NH$_2$ State",
                   "G = −0.86 eV  (vs. −2.22 eV undoped)",
                   bonds=[(63,66,C_CORAL,1.7,"-"),(64,66,C_CORAL,1.7,"-"),(65,67,C_TEAL,1.7,"-")],
                   nh_bonds=[(66, 68), (66, 69)])

    leg_elems = [
        Line2D([0],[0], marker="o", color="w", mfc="#D97706", mec="#78350F", ms=8, label="Fe"),
        Line2D([0],[0], marker="o", color="w", mfc="#0D9488", mec="#115E59", ms=8, label="Co"),
        Line2D([0],[0], marker="o", color="w", mfc="#7C3AED", mec="#4C1D95", ms=8, label="Ba²⁺"),
        Line2D([0],[0], marker="o", color="w", mfc="#DC2626", mec="#7F1D1D", ms=7, label=r"N$_{\mathrm{ads}}$"),
        Line2D([0],[0], marker="o", color="w", mfc="#FFFFFF", mec="#334155", ms=6, label="H"),
        Line2D([0],[0], marker="o", color="w", mfc="#CBD5E1", mec="#94A3B8", ms=7, alpha=0.6, label="La (surf.)"),
        Line2D([0],[0], marker="o", color="w", mfc="#3B82F6", mec="#1D4ED8", ms=6, alpha=0.6, label=r"N$_{\mathrm{lat}}$"),
        Line2D([0],[0], marker="o", color="w", mfc="#FEF3C7", mec="#B45309", ms=7, label=r"$V_{\mathrm{N}}$ cavity"),
    ]
    fig.legend(handles=leg_elems, loc="center", bbox_to_anchor=(0.50, 0.505), ncol=8, fontsize=7.6,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", handletextpad=0.35, columnspacing=1.0)

    ax_b = fig.add_subplot(gs[1, 0:2])
    keys = ["0_clean","1_N2","2_2N","3_N_NH","4_N_NH2","5_N_NH3","6_N_des1","7_NH","8_NH2","9_NH3","10_2NH3"]
    xlbl = ["*+N₂", "*N₂", "2*N", "*N+\n*NH", "*N+\n*NH₂", "*N+\n*NH₃", "*N+\nNH₃(g)", "*NH", "*NH₂", "*NH₃", "*+\n2NH₃"]
    xp = np.arange(len(keys))

    y_ba2 = [d1a["OMAT0_FP64"]["Fe2Co1@Ba2La6N-VN"]["G_523K_10bar"][k] for k in keys]
    y_fcn = [d1a["OMAT0_FP64"]["Fe1Co1Ni1@LaN-VN"]["G_523K_10bar"][k] for k in keys]
    y_und = [d1a["OMAT0_FP64"]["Fe2Co1@LaN-VN"]["G_523K_10bar"][k] for k in keys]

    def step_plot(ax, xs, ys, col, lbl, lw=2.3, ls="-"):
        for i in range(len(xs)):
            ax.plot([xs[i]-0.27, xs[i]+0.27], [ys[i], ys[i]], color=col, lw=lw+0.6, solid_capstyle="butt", zorder=4)
            if i < len(xs)-1:
                ax.plot([xs[i]+0.27, xs[i+1]-0.27], [ys[i], ys[i+1]], color=col, lw=lw*0.7, ls=ls, alpha=0.82, zorder=3)
        ax.plot([], [], color=col, lw=lw, ls=ls, label=lbl)

    step_plot(ax_b, xp, y_ba2, C_TEAL,  r"Fe$_2$Co$_1$@Ba$_2$La$_6$N-$V_{\mathrm{N}}$ (2$\times$Ba$^{2+}$; $\delta G_{\mathrm{span}} = 0.79$ eV)", lw=2.5, ls="-")
    step_plot(ax_b, xp, y_fcn, C_SKY,   r"Fe$_1$Co$_1$Ni$_1$@LaN-$V_{\mathrm{N}}$ (Best Undoped; $\delta G_{\mathrm{span}} = 1.34$ eV)", lw=1.9, ls="--")
    step_plot(ax_b, xp, y_und, C_CORAL, r"Fe$_2$Co$_1$@LaN-$V_{\mathrm{N}}$ (Undoped; $\delta G_{\mathrm{span}} = 1.85$ eV, poisoned)", lw=2.0, ls=":")

    ax_b.annotate("", xy=(4.0, -0.88), xytext=(4.0, -2.20),
                  arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.7), zorder=7)
    ax_b.annotate(
        "+1.36 eV De-Poisoning\nvia p-Type Ba²⁺ Relief Valve",
        xy=(4.08, -1.55), xytext=(7.85, -2.06),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.85), zorder=8,
    )
    ax_b.axhline(0, color="#CBD5E1", lw=0.8)
    ax_b.set_xticks(xp)
    ax_b.set_xticklabels(xlbl, fontsize=7.8)
    ax_b.set_ylabel("Thermal Free Energy G(523 K, 10 bar) (eV)")
    ax_b.set_ylim(-2.52, 0.85)
    ax_b.grid(True, axis="y", alpha=0.22, ls="--")
    ax_b.legend(loc="upper right", fontsize=7.4)
    ax_b.set_title("B. Complete 10-Step High-Coverage Thermal Cycle (250 °C, 10 bar, FP64)", loc="left", pad=8)

    ax_c = fig.add_subplot(gs[1, 2])
    snt = d1b["sintering_Ba2La6N_gs"]
    cats = [r"$E_f(V_{\mathrm{N}})$"+"\nThermal", r"$\Delta G(V_{\mathrm{N}})$"+"\nunder H₂", r"$E_a^{\mathrm{esc}}$"+"\nEscape", r"$|E_{\mathrm{anchor}}|$"+"\n/atom"]
    v_ba2 = [snt["Ef_VN_bare_eV"], snt["dG_VN_H2_bare_523K_eV"], snt["Ea_escape_diffusion_eV"], abs(snt["E_anchor_per_atom_eV"])]
    xc = np.arange(len(cats)) * 1.18
    w = 0.36
    b1 = ax_c.bar([xc[0]-w/2-0.02, xc[1]-w/2-0.02, xc[3]-w/2-0.02], [1.43, 0.92, 1.72], width=w, color=C_SLATE, alpha=0.78, label="Undoped LaN(100)")
    b2 = ax_c.bar(xc + w/2 + 0.02, v_ba2, width=w, color=C_TEAL, alpha=0.95, label="Ba₂La₆N (Kröger–Vink)")
    ax_c.axhline(0, color="#334155", lw=0.9)
    for bar in b1:
        h = bar.get_height()
        ax_c.text(bar.get_x()+bar.get_width()/2-0.03, h+0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_SLATE)
    ax_c.text(xc[2]-w/2-0.02, 0.06, "N/A", ha="center", va="bottom", fontsize=7.0, fontstyle="italic", color="#64748B")
    for bar in b2:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.05 if h >= 0 else -0.06
        ax_c.text(bar.get_x()+bar.get_width()/2+0.03, h+off, f"{h:+.2f}" if h<0 else f"{h:.2f}", ha="center", va=va, fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=7.8)
    ax_c.set_ylabel("Energy (eV)")
    ax_c.set_ylim(-0.75, 2.30)
    ax_c.grid(True, axis="y", alpha=0.22, ls="--")
    ax_c.legend(loc="upper left", fontsize=7.1)
    ax_c.set_title("C. Kröger–Vink Defect Energetics", loc="left", pad=8)

    save_fig(fig, "fig2_ba2_mechanism_and_profile")

def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.14, 1.04]})
    plt.subplots_adjust(wspace=0.29)

    nebs = d1b["nebs_Ba2La6N_gs"]
    sc = np.linspace(0, 1, 7)
    ax1.plot(sc, nebs["N2_cleavage"]["profile_eV"],      "o-",  color=C_NAVY,  lw=2.4, ms=5.5, label=r"$\mathrm{N_2} \rightarrow 2*\mathrm{N}$ ($E_a = 1.05$ eV | MPA-0: 0.81)")
    ax1.plot(sc, nebs["H2_dissoc_on_2N"]["profile_eV"],  "s--", color=C_SKY,   lw=2.0, ms=5.0, label=r"$\mathrm{H_2} \rightarrow 2*\mathrm{H}$ on $2*\mathrm{N}$ ($E_a = 0.36$ eV)")
    ax1.plot(sc, nebs["H1_N_to_NH"]["profile_eV"],       "^-",  color=C_AMBER, lw=2.0, ms=5.0, label=r"H1: $2*\mathrm{N} + *\mathrm{H} \rightarrow *\mathrm{N} + *\mathrm{NH}$ ($E_a = 0.88$ eV)")
    ax1.plot(sc, nebs["H2_NH_to_NH2"]["profile_eV"],     "v:",  color=C_PURP,  lw=2.0, ms=5.0, label=r"H2: $*\mathrm{N}+*\mathrm{NH} + *\mathrm{H} \rightarrow *\mathrm{N}+*\mathrm{NH_2}$ ($E_a = 0.88$ eV)")
    ax1.plot(sc, nebs["H3_NH2_to_NH3"]["profile_eV"],    "D-",  color=C_TEAL,  lw=2.4, ms=5.0, label=r"H3 (High-$\theta$): $*\mathrm{N}+*\mathrm{NH_2} + *\mathrm{H} \rightarrow *\mathrm{N}+*\mathrm{NH_3}$ (0.46 eV)")
    ax1.plot(sc, nebs["H4_low_NH2_to_NH3"]["profile_eV"],"x-.", color=C_CORAL, lw=2.0, ms=5.5, label=r"H4 (Low-$\theta$): $*\mathrm{NH_2} + *\mathrm{H} \rightarrow *\mathrm{NH_3}$ (1.18 eV)")
    ax1.axhline(0, color="#CBD5E1", lw=0.8)

    ax1.plot([0.17, 0.86], [0.4606, 0.4606], color=C_TEAL, ls=":", lw=1.1, alpha=0.85, zorder=2)
    ax1.annotate("", xy=(0.833, 1.17), xytext=(0.833, 0.465),
                 arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.6), zorder=7)
    ax1.annotate(
        "−0.72 eV Coverage-Assisted\nKinetic Speedup (H3 vs. H4)",
        xy=(0.833, 1.18), xytext=(0.79, 1.44),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_TEAL, lw=0.85), zorder=9,
    )
    ax1.set_xlabel("Normalized Reaction Coordinate")
    ax1.set_ylabel("Relative Energy ΔE (eV, FP64)")
    ax1.set_ylim(-0.82, 2.80)
    ax1.grid(True, alpha=0.22, ls="--")
    ax1.legend(loc="upper left", fontsize=6.7, ncol=1)
    ax1.set_title(r"A. Full Elementary CI-NEB Suite on Fe$_2$Co$_1$@Ba$_2$La$_6$N-$V_{\mathrm{N}}$", loc="left", pad=8)

    tr_cl = d1b["mlmd_Ba2La6N_gs"]["clean_523K"]["trajectory"]
    tr_2n = d1b["mlmd_Ba2La6N_gs"]["2N_523K"]["trajectory"]
    t_c = [r["t_ps"] for r in tr_cl]
    d_fc_c = [0.5*(r["d_Fe1_Co"]+r["d_Fe2_Co"]) for r in tr_cl]
    z_tr_c = [r["z_trimer"] for r in tr_cl]
    z_ba_c = [r["z_Ba_max"] - 9.95 for r in tr_cl]

    t_2 = [r["t_ps"] for r in tr_2n]
    d_fc_2 = [0.5*(r["d_Fe1_Co"]+r["d_Fe2_Co"]) for r in tr_2n]
    z_ba_2 = [r["z_Ba_max"] - 9.95 for r in tr_2n]

    ba_c_eq = [v for t, v in zip(t_c, z_ba_c) if t >= 1.0]
    ba_2_eq = [v for t, v in zip(t_2, z_ba_2) if t >= 1.0]

    ax2.plot(t_c, d_fc_c, color=C_NAVY,  lw=1.7, label=f"Clean ⟨d(Fe–Co)⟩ = 2.35 ± 0.16 Å")
    ax2.plot(t_2, d_fc_2, color=C_TEAL,  lw=1.7, label=f"2*N ⟨d(Fe–Co)⟩ = 2.88 ± 0.37 Å")
    ax2.plot(t_c, z_tr_c, color=C_AMBER, lw=1.6, ls="--", label=r"Clean $\langle z_{\mathrm{trimer}}\rangle$ = 2.16 ± 0.18 Å")
    ax2.plot(t_c, z_ba_c, color=C_PURP,  lw=1.6, label=f"Clean ⟨Δz(Ba²⁺)⟩ = {np.mean(ba_c_eq):+.2f} ± {np.std(ba_c_eq):.2f} Å")
    ax2.plot(t_2, z_ba_2, color=C_CORAL, lw=1.5, ls=":", label=f"2*N ⟨Δz(Ba²⁺)⟩ = {np.mean(ba_2_eq):+.2f} ± {np.std(ba_2_eq):.2f} Å")
    ax2.axhline(1.25, color="#B91C1C", ls="-.", lw=1.1, alpha=0.80)
    ax2.text(6.0, 1.30, "Ba²⁺ Ejection Threshold (+1.25 Å)", ha="right", va="bottom", fontsize=7.3, fontweight="bold", color="#B91C1C")
    ax2.set_xlabel("Simulation Time at 523 K / 250 °C (ps)")
    ax2.set_ylabel("Fe–Co Distance / Vertical Height z, Δz (Å)")
    ax2.set_xlim(-0.15, 6.15)
    ax2.set_ylim(0.25, 4.75)
    ax2.grid(True, alpha=0.22, ls="--")
    ax2.legend(loc="upper left", fontsize=7.0)
    ax2.set_title(r"B. 523 K Thermal Stability & Zero $\mathrm{Ba^{2+}}$ Ejection (MLMD)", loc="left", pad=8)

    save_fig(fig, "fig3_full_elementary_nebs_md")

def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.14, 1.06]})
    plt.subplots_adjust(wspace=0.30)

    series = [
        ("Fe2Co1@Ba2La6N-VN",               r"Fe$_2$Co$_1$@Ba$_2$La$_6$N-$V_{\mathrm{N}}$ (2$\times$Ba$^{2+}$ Champion)", C_TEAL,  "o-",  2.5),
        ("Fe1Co1Ni1@LaN-VN (Best Undoped)", r"Fe$_1$Co$_1$Ni$_1$@LaN-$V_{\mathrm{N}}$ (Best Undoped)", C_SKY,   "s--", 2.0),
        ("Ru(0001) Terrace",                "Ru(0001) Terrace Benchmark",                               C_NAVY,  "^-.", 2.0),
        ("Fe2Co1@LaN-VN (Undoped)",         r"Fe$_2$Co$_1$@LaN-$V_{\mathrm{N}}$ (Undoped — Poisoned)",  C_CORAL, "d:",  2.2),
    ]
    for key, lbl, col, sty, lw in series:
        rows = d1c[key]["by_T_10bar"]
        Ts = [r["T_C"] for r in rows]
        rates = [max(r["rate_mmol_g_h"], 1e-12) for r in rows]
        ax1.semilogy(Ts, rates, sty, color=col, lw=lw, ms=5.5, label=lbl)

    ax1.scatter([300], [15.9], color=C_AMBER, marker="*", s=165, edgecolor="#78350F", lw=0.8, zorder=10,
                label=r"Lit. Exp: $\mathrm{Co/Ba_3AlO_{4-x}N_yH_z}$ (JACS 2026, 9 bar)")

    ax1.annotate("", xy=(250, 1.10), xytext=(250, 2.2e-6),
                 arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.6), zorder=8)
    ax1.annotate(
        "650,000× Rate Boost at 250 °C\nvia Kröger–Vink Ba²⁺ De-Poisoning",
        xy=(250, 1.25), xytext=(204, 1.8e3),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.18"),
        ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.85), zorder=9,
    )
    ax1.set_xlabel("Reactor Temperature (°C)  [P = 10 bar, 1:3 N₂:H₂, 1% NH₃]")
    ax1.set_ylabel("Predicted NH₃ Rate (mmol g⁻¹ h⁻¹)")
    ax1.set_xlim(195, 408)
    ax1.set_ylim(1e-8, 3e5)
    ax1.grid(True, which="both", alpha=0.20, ls="--")
    ax1.legend(loc="lower right", fontsize=6.9, labelspacing=0.35)
    ax1.set_title("A. Coupled Steady-State Microkinetic Activity (10 bar)", loc="left", pad=8)

    cats_m = [r"Fe$_2$Co$_1$@"+"\n"+r"Ba$_2$La$_6$N-$V_{\mathrm{N}}$",
              r"Fe$_1$Co$_1$Ni$_1$@"+"\n"+r"LaN-$V_{\mathrm{N}}$",
              r"Fe$_2$Co$_1$@"+"\n"+r"LaN-$V_{\mathrm{N}}$",
              "Ru(0001)\nTerrace"]
    m_keys = ["Fe2Co1@Ba2La6N-VN", "Fe1Co1Ni1@LaN-VN (Best Undoped)", "Fe2Co1@LaN-VN (Undoped)", "Ru(0001) Terrace"]
    n_n2  = [d1c[k]["orders_300C"]["n_N2"]  for k in m_keys]
    n_h2  = [d1c[k]["orders_300C"]["n_H2"]  for k in m_keys]
    n_nh3 = [d1c[k]["orders_300C"]["n_NH3"] for k in m_keys]
    drc_n2 = [d1c[k]["by_T_10bar"][4]["DRC_TS"]["N2_cleave"] for k in m_keys]
    drc_h6 = [d1c[k]["by_T_10bar"][4]["DRC_TS"]["H6_NH2_to_NH3"] for k in m_keys]

    x = np.arange(len(cats_m)) * 1.32
    w = 0.26
    gap = 0.03
    b1 = ax2.bar(x - w - gap, n_n2,  width=w, color=C_TEAL,  label=r"Order $n_{\mathrm{N_2}}$")
    b2 = ax2.bar(x,           n_h2,  width=w, color=C_NAVY,  label=r"Order $n_{\mathrm{H_2}}$")
    b3 = ax2.bar(x + w + gap, n_nh3, width=w, color=C_CORAL, label=r"Order $n_{\mathrm{NH_3}}$")
    ax2.axhline(0, color="#334155", lw=0.9)

    for b_idx, (bars, col) in enumerate(((b1, C_TEAL), (b2, C_NAVY), (b3, C_CORAL))):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.08 if h >= 0 else -0.09
            dx = -0.06 if b_idx == 0 else (0.04 if b_idx == 2 else 0.0)
            lbl_v = f"{h:+.2f}" if abs(h) > 0.005 else "0.00"
            ax2.text(bar.get_x()+bar.get_width()/2 + dx, h+off, lbl_v, ha="center", va=va, fontsize=6.6, fontweight="bold", color=col)

    drc_tags = [
        f"DRC(N₂)\n= {drc_n2[0]:.2f}",
        f"DRC(*NH₂→NH₃)\n= {drc_h6[1]:.2f}",
        f"DRC(*NH₂→NH₃)\n= {drc_h6[2]:.2f}",
        f"DRC(N₂)\n= {drc_n2[3]:.2f}",
    ]
    drc_cols = [C_TEAL, C_CORAL, C_CORAL, C_NAVY]
    for xi, tag, col in zip(x, drc_tags, drc_cols):
        ax2.text(xi, 2.15, tag, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.8))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats_m, fontsize=7.8)
    ax2.set_ylabel("Reaction Order at 300 °C, 10 bar")
    ax2.set_ylim(-2.55, 2.88)
    ax2.grid(True, axis="y", alpha=0.22, ls="--")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.55, 0.02), ncol=3, fontsize=7.2, columnspacing=0.9, handletextpad=0.4)
    ax2.set_title("B. Falsifiable Reaction Orders & Campbell DRC (300 °C)", loc="left", pad=8)

    fig.align_xlabels([ax1, ax2])
    save_fig(fig, "fig4_coupled_microkinetics")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("\nAll 4 visually polished Level-1 figures generated!")
