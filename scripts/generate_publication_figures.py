"""
Stage 3A: Generate 4 Publication-Grade Multi-Panel Figures (300 DPI PNG + Vector SVG)
formatted to ACS Catalysis / Nature Catalysis visual standards, directly from verified
RTX 3050 JSON datasets and FP64 relaxed .xyz atomic coordinates.
"""
import json
import math
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from ase.io import read

# ---------------------------------------------------------------------------
# Global Publication Typography & Style (ACS / Nature Catalysis aesthetic)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

OUT_DIR = os.path.join("publication_package", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Load verified datasets
data_25   = json.load(open("publication_package/data/all_25_catalysts_rtx3050.json"))
data_1a   = json.load(open("publication_package/data/stage1a_fp64_crossval.json"))
data_1b   = json.load(open("publication_package/data/stage1b_neb_md.json"))
data_crt  = json.load(open("publication_package/data/crt_exact.json"))

# Editorial Okabe-Ito / Teal-Terracotta-Navy palette (colorblind-safe)
C_NAVY  = "#1B365D"
C_TEAL  = "#008080"
C_MINT  = "#00A896"
C_CORAL = "#D64550"
C_AMBER = "#E08E00"
C_SLATE = "#475569"
C_PURP  = "#6B4C9A"
C_LIGHT = "#F1F5F9"

def save_fig(fig, stem):
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.svg"))
    plt.close(fig)
    print(f"Saved {stem}.png (300 DPI) & {stem}.svg")

# ===========================================================================
# FIGURE 1: Thermodynamics Paradox & 25-Catalyst Scaling-Relation Landscape
# ===========================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.0, 1.25]})
    plt.subplots_adjust(wspace=0.28)

    # --- Panel A: Exact NIST Equilibrium NH3 mole fraction ---
    R = 8.314462618
    dH_298, dS_298 = -91800.0, -198.11
    b_cp = (-23.0 - (-44.3)) / (700.0 - 298.15)
    a_cp = -44.3 - b_cp * 298.15

    def eq_y(T_C, P_bar):
        T = T_C + 273.15
        T0 = 298.15
        dH = dH_298 + a_cp*(T - T0) + 0.5*b_cp*(T**2 - T0**2)
        dS = dS_298 + a_cp*math.log(T/T0) + b_cp*(T - T0)
        Kp = math.exp(-(dH - T*dS) / (R*T))
        target = Kp * P_bar**2
        lo, hi = 0.0, 1.0 - 1e-12
        for _ in range(90):
            m = 0.5*(lo + hi)
            if (4*m**2*(4 - 2*m)**2)/(27*(1 - m)**4) < target:
                lo = m
            else:
                hi = m
        x = 0.5*(lo + hi)
        return 100.0*(2*x)/(4 - 2*x)

    Ts = np.linspace(150, 500, 141)
    styles = [
        (200, "200 bar (Haber–Bosch)", C_SLATE, "--", 2.0),
        (50,  "50 bar",                C_NAVY,  "-.", 1.9),
        (10,  "10 bar (Target)",       C_TEAL,  "-",  2.6),
        (1,   "1 bar",                 C_AMBER, ":",  2.0),
    ]
    for P, lbl, col, ls, lw in styles:
        ys = [eq_y(t, P) for t in Ts]
        ax1.plot(Ts, ys, label=lbl, color=col, linestyle=ls, linewidth=lw)

    # Shaded Mild Target Window (200-250 C, 10 bar)
    ax1.axvspan(200, 250, color=C_MINT, alpha=0.13, zorder=0)
    y_hb = eq_y(450, 200)
    y_t200 = eq_y(200, 10)
    y_t250 = eq_y(250, 10)
    ax1.scatter([450], [y_hb], color=C_CORAL, s=65, zorder=5, edgecolor="white", lw=1.0)
    ax1.scatter([200, 250], [y_t200, y_t250], color=C_TEAL, s=65, zorder=5, edgecolor="white", lw=1.0)

    ax1.annotate(
        f"Haber–Bosch\n450 °C, 200 bar\n({y_hb:.1f}% NH₃)",
        xy=(450, y_hb), xytext=(360, 48),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2),
        fontsize=8.2, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec=C_CORAL, lw=0.8)
    )
    ax1.annotate(
        f"Mild Target (10 bar)\n200 °C: {y_t200:.1f}% NH₃\n250 °C: {y_t250:.1f}% NH₃",
        xy=(200, y_t200), xytext=(222, 74),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        fontsize=8.2, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec=C_TEAL, lw=0.8)
    )
    ax1.set_xlabel("Temperature (°C)")
    ax1.set_ylabel("Equilibrium NH₃ Mole Fraction (%)")
    ax1.set_xlim(145, 505)
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.25, ls="--")
    ax1.legend(loc="lower left", frameon=True)
    ax1.set_title("A. Mild-Temperature Equilibrium Advantage", loc="left", pad=8)

    # --- Panel B: Montoya-Norskov Scaling Landscape (25 Catalysts, FP64-corrected CrFe!) ---
    # Use FP64-validated coordinates for the 6 cross-validated systems so Fig 1 matches Table 1 exactly!
    fp64_omat = data_1a["models"]["medium-omat-0"]["catalysts"]
    group_styles = {
        "Conventional Metals":     (C_SLATE, "s", 68),
        "MXene DACs (Falsified)":  ("#94A3B8", "v", 58),
        "B,N-Graphene DACs":       (C_PURP,  "D", 56),
        "Fe₂MoCS₃ Cluster":        (C_AMBER, "^", 72),
        "Trimer@LaN-Vₙ (Ablations)": (C_NAVY, "o", 72),
        "Fe₂Co₁@LaN-Vₙ (Champion)": (C_TEAL, "*", 210),
    }

    # Plot theoretical scaling reference band: dG_NNH = dG_NH2 + C
    x_line = np.linspace(-2.9, 0.35, 100)
    ax2.fill_between(x_line, x_line + 0.95, x_line + 1.35, color=C_CORAL, alpha=0.11, label="TM Scaling Band (C = 0.95–1.35 eV)")
    ax2.plot(x_line, x_line + 1.17, color=C_CORAL, ls="--", lw=1.3, alpha=0.8)
    ax2.plot(x_line, x_line + 0.00, color=C_TEAL, ls=":", lw=1.3, alpha=0.8, label="Ideal Decoupled Line (C = 0 eV)")

    # Ideal apex target zone near (0, 0)
    apex = Circle((0.0, 0.0), 0.38, facecolor=C_MINT, edgecolor=C_TEAL, alpha=0.16, lw=1.2, ls="-")
    ax2.add_patch(apex)
    ax2.text(0.0, 0.25, "Ideal\nApex", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL)

    plotted = set()
    pts = {}
    for name, rec in data_25.items():
        if name in fp64_omat:
            x_val = fp64_omat[name]["dG_NH2_ref"]
            y_val = fp64_omat[name]["dG_NNH"]
        else:
            x_val = rec["dG_NH2_ref"]
            y_val = rec["dG_NNH"]
        pts[name] = (x_val, y_val)

        if name == "Fe2Co1@LaN-VN":
            grp = "Fe₂Co₁@LaN-Vₙ (Champion)"
        elif rec["family"] == "Benchmark Metal":
            grp = "Conventional Metals"
        elif "MXene" in rec["family"]:
            grp = "MXene DACs (Falsified)"
        elif "Graphene" in rec["family"]:
            grp = "B,N-Graphene DACs"
        elif "Cluster" in rec["family"]:
            grp = "Fe₂MoCS₃ Cluster"
        else:
            grp = "Trimer@LaN-Vₙ (Ablations)"

        col, mk, sz = group_styles[grp]
        lbl = grp if grp not in plotted else None
        plotted.add(grp)
        zord = 10 if grp == "Fe₂Co₁@LaN-Vₙ (Champion)" else 4
        ax2.scatter([x_val], [y_val], color=col, marker=mk, s=sz, edgecolor="white", lw=0.8, label=lbl, zorder=zord)

    # Selective non-overlapping labels for key scientific milestones
    annots = [
        ("Fe2Co1@LaN-VN",     "Fe₂Co₁@LaN-Vₙ\n(C = −0.26 eV)",      (-1.12, -1.22), C_TEAL,  "bold"),
        ("Fe3@LaN-VN",        "Fe₃@LaN-Vₙ",                         (-1.14, -0.32), C_NAVY,  "normal"),
        ("Fe2Co1@Ba2La6N-VN", "Ba₂La₆N (p-type)\n(C = +1.24 eV)",   (-1.38,  1.18), C_CORAL, "bold"),
        ("Ru(0001)",          "Ru(0001)",                            (-1.24,  0.62), C_SLATE, "normal"),
        ("Fe(111)",           "Fe(111)",                             (-0.46,  1.45), C_SLATE, "normal"),
        ("CrFe-BN5@Gr",       "CrFe-BN₅@Gr\n(FP64 falsified)",       (-2.85,  0.02), C_PURP,  "normal"),
        ("MoFe@Ti3C2O2",      "MXene DACs\n(*NH₂ poisoned)",         (-2.40, -1.72), "#64748B","normal"),
    ]
    for key, txt, xy_t, col, fw in annots:
        px, py = pts[key]
        ax2.annotate(
            txt, xy=(px, py), xytext=xy_t,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95, shrinkA=2, shrinkB=4),
            fontsize=8.0, fontweight=fw, color=col,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            zorder=12,
        )

    ax2.axhline(0, color="#CBD5E1", lw=0.8, zorder=0)
    ax2.axvline(0, color="#CBD5E1", lw=0.8, zorder=0)
    ax2.set_xlabel(r"$\Delta G_{*\mathrm{NH_2}}$ (eV)   [← Stronger *NH₂ poisoning | Easier desorption →]")
    ax2.set_ylabel(r"$\Delta G_{*\mathrm{NNH}}$ (eV)   [← Easier N₂ activation]")
    ax2.set_xlim(-2.95, 0.38)
    ax2.set_ylim(-1.95, 1.62)
    ax2.grid(True, alpha=0.22, ls="--")
    ax2.legend(loc="upper left", fontsize=7.0, ncol=1, framealpha=0.95)
    ax2.set_title("B. Breaking Montoya–Nørskov Scaling (25 Catalysts)", loc="left", pad=8)

    save_fig(fig, "fig1_thermodynamics_and_screening")

# ===========================================================================
# FIGURE 2: Atomic Mechanism, CHE Free Energy Profile & MvK/Stability Synergy
# ===========================================================================
def draw_atomic_panel(ax, xyz_path, title, note, view="top", highlight_bonds=None):
    atoms = read(xyz_path)
    pos = atoms.get_positions()
    syms = atoms.get_chemical_symbols()
    # Select only top surface layer (z > 8.8 A) plus trimer and adsorbate for crystal-clear view
    keep = [i for i in range(len(atoms)) if pos[i, 2] > 8.6]
    color_map = {"La": "#CBD5E1", "N": "#3B82F6", "Fe": "#D97706", "Co": "#0D9488", "H": "#F8FAFC", "Ba": "#9333EA"}
    size_map  = {"La": 130,       "N": 85,        "Fe": 240,       "Co": 240,       "H": 38,        "Ba": 160}
    edge_map  = {"La": "#94A3B8", "N": "#1D4ED8", "Fe": "#78350F", "Co": "#115E59", "H": "#475569", "Ba": "#581C87"}

    # Sort back-to-front by projection depth
    if view == "top":
        cx, cy = 5.30, 4.15
        order = sorted(keep, key=lambda i: pos[i, 2])
        px = lambda i: pos[i, 0]
        py = lambda i: pos[i, 1]
    else:
        order = sorted(keep, key=lambda i: -pos[i, 1])
        px = lambda i: pos[i, 0]
        py = lambda i: pos[i, 2]

    # Mark V_N vacancy location at (5.30, 5.30, 9.95)
    if view == "top":
        vn_c = Circle((5.30, 5.30), 0.52, facecolor="#FEF3C7", edgecolor="#D97706", ls="--", lw=1.3, zorder=1)
        ax.add_patch(vn_c)
        ax.text(5.30, 5.30, "Vₙ", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E", zorder=2)

    # Draw highlighted bonds first
    if highlight_bonds:
        for i1, i2, col, lw, ls in highlight_bonds:
            ax.plot([px(i1), px(i2)], [py(i1), py(i2)], color=col, lw=lw, ls=ls, zorder=3)

    # Draw atoms
    for i in order:
        s = syms[i]
        # Differentiate adsorbate N (index >= 66) from lattice N (< 63)
        c = "#EF4444" if (s == "N" and i >= 66) else color_map.get(s, "#94A3B8")
        ec = "#991B1B" if (s == "N" and i >= 66) else edge_map.get(s, "#334155")
        sz = 145 if (s == "N" and i >= 66) else size_map.get(s, 80)
        al = 0.45 if (i < 63) else 0.98
        ax.scatter([px(i)], [py(i)], s=sz, c=c, edgecolors=ec, linewidths=1.1, alpha=al, zorder=5 if i >= 63 else 2)
        if i in (63, 64, 65):
            ax.text(px(i), py(i), s, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
        elif i >= 66 and s == "N":
            ax.text(px(i), py(i), "N", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=7)

    ax.set_aspect("equal")
    if view == "top":
        ax.set_xlim(1.8, 8.8)
        ax.set_ylim(1.4, 6.7)
    else:
        ax.set_xlim(1.8, 8.8)
        ax.set_ylim(8.2, 13.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.9)
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=4)
    ax.text(0.5, 0.04, note, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.92))

def make_fig2():
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.78, 1.22], hspace=0.26, wspace=0.34)

    # Row 1: 4 Exact FP64 Atomic Snapshots of Fe2Co1@LaN-VN
    ax_a1 = fig.add_subplot(gs[0, 0])
    draw_atomic_panel(
        ax_a1, "fp64_structures/Fe2Co1_LaN-VN_clean.xyz",
        "A1. Clean Fe₂Co₁@LaN-Vₙ", "Fe–Co = 2.28 Å (V-triad)",
        view="top", highlight_bonds=[(63, 65, C_SLATE, 1.8, "-"), (64, 65, C_SLATE, 1.8, "-")]
    )
    ax_a2 = fig.add_subplot(gs[0, 1])
    draw_atomic_panel(
        ax_a2, "fp64_structures/Fe2Co1_LaN-VN_N2_side.xyz",
        "A2. *N₂ Side-On (Fe–Fe)", "d(N–N) = 1.212 Å | Fe–Co = 2.92 Å",
        view="top", highlight_bonds=[(63, 66, C_CORAL, 1.8, "-"), (64, 67, C_CORAL, 1.8, "-"), (66, 67, "#991B1B", 2.5, "-"), (63, 65, C_SLATE, 1.2, ":"), (64, 65, C_SLATE, 1.2, ":")]
    )
    ax_a3 = fig.add_subplot(gs[0, 2])
    draw_atomic_panel(
        ax_a3, "fp64_structures/Fe2Co1_LaN-VN_N2_in_VN.xyz",
        "A3. *N₂ in Vₙ Cavity (Side)", "d(N–N) = 1.303 Å | Co–N = 1.77 Å",
        view="side", highlight_bonds=[(66, 67, "#991B1B", 2.6, "-"), (65, 67, C_TEAL, 2.0, "-")]
    )
    ax_a4 = fig.add_subplot(gs[0, 3])
    draw_atomic_panel(
        ax_a4, "fp64_structures/Fe2Co1_LaN-VN_NH2.xyz",
        "A4. *NH₂ Hopped to Co", "Co–N = 1.893 Å | Fe–Co = 2.31 Å",
        view="top", highlight_bonds=[(65, 66, C_TEAL, 2.2, "-"), (63, 65, C_SLATE, 1.8, "-"), (64, 65, C_SLATE, 1.8, "-")]
    )

    # Row 2 Left (cols 0-2): CHE Free Energy Profile (Fe2Co1@LaN-VN vs Ru(0001) vs Fe(111))
    ax_b = fig.add_subplot(gs[1, 0:3])
    labels_x = ["*+N₂", "*N₂", "*NNH", "*NHNH\n/*NNH₂", "*NHNH₂\n/*N", "*NH₂NH₂\n/*NH", "*NH₂", "*+2NH₃"]
    x_pos = np.arange(len(labels_x))

    r_fe2co = data_25["Fe2Co1@LaN-VN"]
    r_ru    = data_25["Ru(0001)"]
    r_fe    = data_25["Fe(111)"]

    y_fe2co = [0.0, r_fe2co["dG_N2"], r_fe2co["dG_NNH"], r_fe2co["dG_NHNH"], r_fe2co["dG_NHNH2"], r_fe2co["dG_NH2NH2"], r_fe2co["G6_NH2"], -0.34]
    y_ru    = [0.0, r_ru["dG_N2"],    r_ru["dG_NNH"],    r_ru["dG_NNH2"],    r_ru["G4_N"],        r_ru["G5_NH"],       r_ru["G6_NH2"],    -0.34]
    y_fe    = [0.0, r_fe["dG_N2"],    r_fe["dG_NNH"],    r_fe["dG_NNH2"],    r_fe["G4_N"],        r_fe["G5_NH"],       r_fe["G6_NH2"],    -0.34]

    def plot_step_profile(ax, xs, ys, col, lbl, lw=2.3, ls="-"):
        for i in range(len(xs)):
            ax.plot([xs[i] - 0.25, xs[i] + 0.25], [ys[i], ys[i]], color=col, lw=lw + 0.6, solid_capstyle="butt", zorder=4)
            if i < len(xs) - 1:
                ax.plot([xs[i] + 0.25, xs[i+1] - 0.25], [ys[i], ys[i+1]], color=col, lw=lw*0.7, ls=ls, alpha=0.8, zorder=3)
        ax.plot([], [], color=col, lw=lw, ls=ls, label=lbl)

    plot_step_profile(ax_b, x_pos, y_fe2co, C_TEAL,  r"Fe₂Co₁@LaN-Vₙ (Alternating, terminal Co *NH₂; $U_L = -0.36$ V)", lw=2.5, ls="-")
    plot_step_profile(ax_b, x_pos, y_ru,    C_NAVY,  r"Ru(0001) Benchmark (Distal; $U_L = -0.60$ V)", lw=2.0, ls="--")
    plot_step_profile(ax_b, x_pos, y_fe,    C_CORAL, r"Fe(111) Benchmark (Distal; $U_L = -1.17$ V)", lw=1.9, ls=":")

    # Explicitly show the low-coverage Fe-Co bridge basin for *NH2 discovered by NEB 2 (-1.06 eV below Co-apex)!
    y_bridge = y_fe2co[6] - 1.056
    ax_b.plot([6 - 0.25, 6 + 0.25], [y_bridge, y_bridge], color=C_AMBER, lw=2.8, ls="-", zorder=5)
    ax_b.annotate(
        "Low-θ Fe–Co bridge basin\n(−1.06 eV vs terminal Co)",
        xy=(5.75, y_bridge), xytext=(2.25, -1.78),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1),
        fontsize=7.6, fontweight="bold", color="#B45309",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFFBEB", ec=C_AMBER, lw=0.8)
    )
    ax_b.annotate(
        "PDS = +0.36 eV\n(*N₂ → *NNH)",
        xy=(1.5, -0.44), xytext=(0.25, -1.25),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
        fontsize=7.8, fontweight="bold", color=C_TEAL
    )
    ax_b.axhline(0, color="#CBD5E1", lw=0.8)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(labels_x, fontsize=8.3)
    ax_b.set_ylabel("Free Energy ΔG at U = 0 V vs. RHE (eV)")
    ax_b.set_ylim(-1.98, 2.38)
    ax_b.grid(True, axis="y", alpha=0.22, ls="--")
    ax_b.legend(loc="upper right", fontsize=7.6)
    ax_b.set_title("B. Full 6e⁻/6H⁺ Free-Energy Landscape & Coverage-Dependent *NH₂ Basins", loc="left", pad=8)

    # Row 2 Right (col 3): Vacancy Synergy & Trimer Anti-Sintering Bar Chart
    ax_c = fig.add_subplot(gs[1, 3])
    mvk = data_1a["stability_and_mvk"]
    cats = [r"$E_f(V_{\mathrm{N}})$" + "\nThermal", r"$\Delta G(V_{\mathrm{N}})$" + "\nunder H₂", r"$|E_{\mathrm{anchor}}|$" + "\nper atom"]
    vals_base = [mvk["Ef_VN_clean_LaN_eV"], mvk["dG_VN_reductive_H2_clean_eV"], abs(mvk["E_anchor_Fe2Co1_on_LaN_stoich_eV"])/3.0]
    vals_coop = [mvk["Ef_VN_with_Fe2Co1_eV"], mvk["dG_VN_reductive_H2_Fe2Co1_eV"], abs(mvk["E_anchor_Fe2Co1_on_LaN_VN_eV"])/3.0]

    xc = np.arange(len(cats)) * 1.15
    w = 0.34
    b1 = ax_c.bar(xc - w/2 - 0.03, vals_base, width=w, color=C_SLATE, alpha=0.78, label="Clean / Stoich LaN")
    b2 = ax_c.bar(xc + w/2 + 0.03, vals_coop, width=w, color=C_TEAL,  alpha=0.95, label="Cooperative Fe₂Co₁ + Vₙ")
    for is_r, bars in ((False, b1), (True, b2)):
        for bar in bars:
            h = bar.get_height()
            cx = bar.get_x() + bar.get_width()/2 + (0.04 if is_r else -0.04)
            ax_c.text(cx, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=8.0)
    ax_c.set_ylabel("Energy (eV)")
    ax_c.set_ylim(0, 2.15)
    ax_c.grid(True, axis="y", alpha=0.22, ls="--")
    ax_c.legend(loc="upper left", fontsize=7.2)
    ax_c.set_title("C. Vacancy & Anchoring Synergy", loc="left", pad=8)

    save_fig(fig, "fig2_site_hopping_mechanism")

# ===========================================================================
# FIGURE 3: Controlled Ablation Matrix & Dual-MLIP Epistemic Cross-Validation
# ===========================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.15, 1.05]})
    plt.subplots_adjust(wspace=0.28)

    # --- Panel A: Controlled Ablation of Composition & F-Center Doping Parity ---
    fp64_o = data_1a["models"]["medium-omat-0"]["catalysts"]
    st_no_vn = data_1a["stability_and_mvk"]["stoich_Fe2Co1_LaN_no_VN"]

    abl_labels = [
        "Fe₂Co₁@LaN-Vₙ\n(n-type F-center)",
        "Fe₃@LaN-Vₙ\n(No Co site)",
        "Fe₂Ni₁@LaN-Vₙ\n(Ni variant)",
        "Fe₂Co₁@LaN\n(No Vₙ, stoich)",
        "Co₃@LaN-Vₙ\n(No Fe pair)",
        "Fe₂Co₁@Ba₂La₆N\n(p-type Ba²⁺)",
        "Fe₂Mo₁@LaN-Vₙ\n(Mo oxophilic)",
    ]
    C_vals = [
        fp64_o["Fe2Co1@LaN-VN"]["scaling_C"],
        fp64_o["Fe3@LaN-VN"]["scaling_C"],
        data_25["Fe2Ni1@LaN-VN"]["scaling_offset_C"],
        st_no_vn["scaling_C_eV"],
        fp64_o["Co3@LaN-VN"]["scaling_C"],
        fp64_o["Fe2Co1@Ba2La6N-VN"]["scaling_C"],
        data_25["Fe2Mo1@LaN-VN"]["scaling_offset_C"],
    ]
    dNN_vals = [
        fp64_o["Fe2Co1@LaN-VN"]["d_NN_ads"],
        fp64_o["Fe3@LaN-VN"]["d_NN_ads"],
        data_25["Fe2Ni1@LaN-VN"]["d_NN_ads"],
        st_no_vn["d_NN_A"],
        fp64_o["Co3@LaN-VN"]["d_NN_ads"],
        fp64_o["Fe2Co1@Ba2La6N-VN"]["d_NN_ads"],
        data_25["Fe2Mo1@LaN-VN"]["d_NN_ads"],
    ]
    colors_a = [C_TEAL, C_MINT, "#38BDF8", C_AMBER, C_NAVY, C_CORAL, C_PURP]
    y_idx = np.arange(len(abl_labels))

    bars = ax1.barh(y_idx, C_vals, color=colors_a, height=0.62, edgecolor="white", lw=0.8, zorder=3)
    ax1.axvline(0, color="#334155", lw=1.0, zorder=2)
    ax1.axvline(1.17, color=C_CORAL, ls="--", lw=1.2, zorder=1, label="Ru(0001) Scaling Floor (+1.17 eV)")
    for i, (bar, c_v, d_v) in enumerate(zip(bars, C_vals, dNN_vals)):
        x_txt = max(c_v, 0.0) + 0.06
        ax1.text(
            x_txt, i, f"C = {c_v:+.2f} eV  |  " + r"$d_{\mathrm{NN}}$" + f" = {d_v:.3f} Å",
            va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=1.0),
            zorder=10,
        )

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(abl_labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Scaling Offset $C = \Delta G_{*\mathrm{NNH}} - \Delta G_{*\mathrm{NH_2}}$ (eV)  [← Stronger Scaling Break]")
    ax1.set_xlim(-0.72, 2.68)
    ax1.grid(True, axis="x", alpha=0.22, ls="--", zorder=0)
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.set_title("A. Composition & F-Center Doping Parity Ablation (FP64)", loc="left", pad=8)

    # --- Panel B: Dual-MLIP Epistemic Cross-Validation (OMAT-0 FP64 vs MPA-0 FP64) ---
    fp64_m = data_1a["models"]["medium-mpa-0"]["catalysts"]
    cv_keys = ["Fe2Co1@LaN-VN", "Fe3@LaN-VN", "Co3@LaN-VN", "Ru(0001)", "Fe2Co1@Ba2La6N-VN", "CrFe-BN5@Gr"]
    cv_lbls = ["Fe₂Co₁\n@LaN-Vₙ", "Fe₃\n@LaN-Vₙ", "Co₃\n@LaN-Vₙ", "Ru(0001)", "Ba₂La₆N\n(p-type)", "CrFe-BN₅\n(Falsified)"]
    c_omat = [fp64_o[k]["scaling_C"] for k in cv_keys]
    c_mpa  = [fp64_m[k]["scaling_C"] for k in cv_keys]

    xb = np.arange(len(cv_keys)) * 1.18
    w = 0.40
    b1 = ax2.bar(xb - w/2 - 0.02, c_omat, width=w, color=C_NAVY, label="MACE-OMAT-0 + D3 (FP64)")
    b2 = ax2.bar(xb + w/2 + 0.02, c_mpa,  width=w, color=C_TEAL, label="MACE-MPA-0 + D3 (FP64)")
    ax2.axhline(0, color="#334155", lw=1.0)
    for is_right, bars in ((False, b1), (True, b2)):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.06 if h >= 0 else -0.07
            cx = bar.get_x() + bar.get_width()/2 + (0.04 if is_right else -0.04)
            ax2.text(
                cx, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.0, fontweight="bold",
                color=C_TEAL if is_right else C_NAVY,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82),
                zorder=6,
            )

    ax2.annotate(
        "Parity flip (+1.50 to +2.38 eV)\nconfirmed by BOTH MLIPs",
        xy=(xb[4] + w/2, 2.02), xytext=(xb[2] + 0.45, 2.34),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.1),
        fontsize=7.4, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec=C_CORAL, lw=0.8)
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cv_lbls, fontsize=8.0)
    ax2.set_ylabel("Scaling Offset C (eV)")
    ax2.set_xlim(-0.70, xb[-1] + 0.72)
    ax2.set_ylim(-1.25, 2.82)
    ax2.grid(True, axis="y", alpha=0.22, ls="--")
    ax2.legend(loc="upper left", fontsize=7.2)
    ax2.set_title("B. Dual-MLIP Epistemic Cross-Validation (OMAT-0 vs. MPA-0)", loc="left", pad=8)

    save_fig(fig, "fig3_ablation_and_dual_mlip")

# ===========================================================================
# FIGURE 4: CI-NEB Kinetics, 523 K NVT MLMD Stability & Exact CRT Resonance
# ===========================================================================
def make_fig4():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4))
    plt.subplots_adjust(wspace=0.30)

    # --- Panel A: CI-NEB Kinetic Barriers (FP64-evaluated) ---
    nebs = data_1b["neb"]
    s_coord = np.linspace(0, 1, 7)
    ax1.plot(s_coord, nebs["Fe2Co1_N2_cleavage"]["profile_eV"],     "o-",  color=C_TEAL,  lw=2.4, ms=5, label="Fe₂Co₁ *N₂→2*N (Ea = 0.08 eV)")
    ax1.plot(s_coord, nebs["Fe2Co1_NH2NH2_scission"]["profile_eV"], "s--", color=C_MINT,  lw=1.9, ms=4.5, label="Fe₂Co₁ *N₂H₄→2*NH₂ (Ea = 0.13 eV)")
    ax1.plot(s_coord, nebs["Ru0001_N2_cleavage"]["profile_eV"],     "^-.", color=C_NAVY,  lw=2.0, ms=5, label="Ru(0001) *N₂→2*N (Ea = 0.90 eV)")
    ax1.plot(s_coord, nebs["Fe2Co1_MvK_VN_cleavage"]["profile_eV"], "d:",  color=C_CORAL, lw=2.0, ms=5, label="Vₙ Cavity Direct (Ea = 2.30 eV)")
    ax1.axhline(0, color="#CBD5E1", lw=0.8)
    ax1.set_xlabel("Normalized Reaction Coordinate")
    ax1.set_ylabel("Relative Energy ΔE (eV, FP64)")
    ax1.set_ylim(-2.25, 3.85)
    ax1.grid(True, alpha=0.22, ls="--")
    ax1.legend(loc="upper right", fontsize=7.3)
    ax1.set_title("A. CI-NEB Activation Barriers", loc="left", pad=8)

    # --- Panel B: 6.0 ps NVT Langevin MLMD at 523 K (250 C) ---
    tr_clean = data_1b["mlmd"]["clean_523K"]["trajectory"]
    tr_n2    = data_1b["mlmd"]["N2_side_523K"]["trajectory"]
    t_c = [r["t_ps"] for r in tr_clean]
    d_feco_c = [0.5*(r["d_Fe1_Co"] + r["d_Fe2_Co"]) for r in tr_clean]
    z_c = [r["z_trimer_above_LaN"] for r in tr_clean]

    t_n = [r["t_ps"] for r in tr_n2]
    d_feco_n = [0.5*(r["d_Fe1_Co"] + r["d_Fe2_Co"]) for r in tr_n2]
    d_nn_n   = [r["d_NN"] for r in tr_n2]

    ax2.plot(t_c, d_feco_c, color=C_NAVY,  lw=1.7, alpha=0.9, label="Clean ⟨d(Fe–Co)⟩ = 2.31 ± 0.13 Å")
    ax2.plot(t_n, d_feco_n, color=C_TEAL,  lw=1.7, alpha=0.9, label="*N₂ ⟨d(Fe–Co)⟩ = 3.03 ± 0.37 Å")
    ax2.plot(t_c, z_c,      color=C_SLATE, lw=1.4, ls="--", alpha=0.85, label="Trimer height z = 1.50 ± 0.09 Å")
    ax2.plot(t_n, d_nn_n,   color=C_CORAL, lw=2.0, label="*N₂ d(N–N) = 1.25 ± 0.03 Å (max 1.36 Å)")
    ax2.axhline(1.113, color=C_CORAL, ls=":", lw=1.0, alpha=0.7)
    ax2.text(5.9, 1.07, "Free N₂ (1.11 Å)", ha="right", va="top", fontsize=7.0, color=C_CORAL)
    ax2.set_xlabel("Simulation Time at 523 K / 250 °C (ps)")
    ax2.set_ylabel("Interatomic Distance (Å)")
    ax2.set_xlim(0, 6.0)
    ax2.set_ylim(0.95, 4.45)
    ax2.grid(True, alpha=0.22, ls="--")
    ax2.legend(loc="upper left", fontsize=7.0)
    ax2.set_title("B. Thermal Stability (523 K MLMD)", loc="left", pad=8)

    # --- Panel C: Exact Analytical Riccati CRT Frequency Resonance ---
    curve = data_crt["curve"]
    fs = [pt["freq_Hz"] for pt in curve]
    g04 = [pt["gain_04eV"] for pt in curve]
    g06 = [pt["gain_06eV"] for pt in curve]
    g08 = [pt["gain_08eV"] for pt in curve]

    ax3.loglog(fs, g08, "o-",  color=C_TEAL,  lw=2.3, ms=4, label="ΔE = 0.8 eV (481× at 100 Hz)")
    ax3.loglog(fs, g06, "s--", color=C_NAVY,  lw=2.0, ms=4, label="ΔE = 0.6 eV (44× at 100 Hz)")
    ax3.loglog(fs, g04, "^:",  color=C_AMBER, lw=1.9, ms=4, label="ΔE = 0.4 eV (3.8× at 100 Hz)")
    ax3.axhline(1.0, color=C_CORAL, ls="--", lw=1.3, label="Static Sabatier Ceiling (1×)")
    ax3.axvspan(10, 1000, color=C_MINT, alpha=0.12)
    ax3.text(
        180, 0.14, "Accessible\nElectro-Pulsed\nWindow", ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_MINT, lw=0.7, alpha=0.94),
        zorder=8,
    )
    ax3.set_xlabel("Modulation Frequency f (Hz)")
    ax3.set_ylabel("TOF Gain over Static Sabatier Peak")
    ax3.set_xlim(1e-2, 1e5)
    ax3.set_ylim(0.04, 1e6)
    ax3.grid(True, which="both", alpha=0.20, ls="--")
    ax3.legend(loc="upper left", fontsize=7.3)
    ax3.set_title("C. Dynamic CRT Boost (250 °C, 10 bar)", loc="left", pad=8)

    save_fig(fig, "fig4_kinetics_md_crt")

def make_slide2_energy_chart():
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    labels = [
        "Thermodynamic Min (ΔG°)",
        "Haber–Bosch (SMR)",
        "Green HB (Electrolysis)",
        "Nitrogenase (16 ATP + 4 H₂)",
        "Li-NRR Flow (2026, 21% EE)",
    ]
    vals = [19.9, 28.0, 35.0, 45.2, 88.6]
    cols = [C_TEAL, C_NAVY, C_MINT, C_AMBER, C_CORAL]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.56, color=cols, edgecolor="white", lw=0.8)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.8, bar.get_y() + bar.get_height()/2, f"{v:.1f} GJ/t", va="center", ha="left", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Specific Energy Demand (GJ / metric ton NH₃)", fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax.grid(True, axis="x", alpha=0.25, ls="--")
    ax.set_axisbelow(True)
    save_fig(fig, "fig_slide2_energy")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_slide2_energy_chart()
    print("\nAll publication figures + Slide 2 energy chart generated successfully!")
