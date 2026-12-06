"""
Level 1E Figure 5: Publication-Grade 3-Panel Phase Stability, Alkaline-Earth Series
(Ca2+, Sr2+, Ba2+), and Kinetic BaH2 Extraction Barrier (300 DPI PNG + Vector SVG).
"""
import json
import math
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.2,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#CBD5E1",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_NAVY  = "#1B365D"
C_TEAL  = "#007A78"
C_MINT  = "#00A896"
C_SKY   = "#0284C7"
C_CORAL = "#C93B46"
C_AMBER = "#D97706"
C_SLATE = "#475569"
C_PURP  = "#6B4C9A"

d1e = json.load(open("level1e_phase_stability.json"))
kB = 8.617333262e-5

def dmu(sp, T_C, P_bar, y_nh3):
    T = T_C + 273.15
    T0 = 523.15
    S523 = {"N2": 208.1, "H2": 147.0, "NH3": 214.2}[sp]
    Cp   = {"N2": 29.8,  "H2": 29.1,  "NH3": 42.5}[sp]
    P0   = {"N2": 2.475, "H2": 7.425, "NH3": 0.100}[sp]
    Pcur = {"N2": 0.25*(1-y_nh3)*P_bar, "H2": 0.75*(1-y_nh3)*P_bar, "NH3": y_nh3*P_bar}[sp]
    dT = T - T0
    dg_1bar = (-S523*dT + Cp*(dT - T*math.log(T/T0))) / 96485.33212
    return dg_1bar + kB*T*math.log(Pcur) - kB*T0*math.log(P0)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7))
plt.subplots_adjust(wspace=0.31)

# --- Panel A: Alkaline-Earth Series (Ca2+, Sr2+, Ba2+) — Surface Segregation & Dual-MLIP Catalytic Span ---
els = ["Ca²⁺\n(1.00 Å)", "Sr²⁺\n(1.18 Å)", "Ba²⁺\n(1.35 Å)"]
seg_o = [d1e["models"]["medium-omat-0"]["dopants"][m]["E_surface_segregation_eV"] for m in ("Ca", "Sr", "Ba")]
seg_m = [d1e["models"]["medium-mpa-0"]["dopants"][m]["E_surface_segregation_eV"]  for m in ("Ca", "Sr", "Ba")]
spn_m = [
    d1e["catalytic_span_523K_MPA0"]["Fe2Co1@Ca2La6N-VN"]["thermo_span_eV"],
    d1e["catalytic_span_523K_MPA0"]["Fe2Co1@Sr2La6N-VN"]["thermo_span_eV"],
    1.25,  # Ba2La6N-VN MPA-0 FP64 from Level 1A
]
spn_o = [
    d1e["catalytic_span_523K"]["Fe2Co1@Ca2La6N-VN"]["thermo_span_eV"],
    d1e["catalytic_span_523K"]["Fe2Co1@Sr2La6N-VN"]["thermo_span_eV"],
    0.79,  # Ba2La6N-VN OMAT-0 FP64 from Level 1A
]

x = np.arange(3) * 1.48
w = 0.22
offsets = [-1.72*w, -0.58*w, +0.58*w, +1.72*w]
b1 = ax1.bar(x + offsets[0], seg_o, width=w, color=C_NAVY,  label=r"$E_{\mathrm{seg}}$ (surf$-$sub, OMAT-0)")
b2 = ax1.bar(x + offsets[1], seg_m, width=w, color=C_TEAL,  label=r"$E_{\mathrm{seg}}$ (surf$-$sub, MPA-0)")
b3 = ax1.bar(x + offsets[2], spn_o, width=w, color=C_AMBER, label=r"$\delta G_{\mathrm{span}}$ (523 K, OMAT-0)")
b4 = ax1.bar(x + offsets[3], spn_m, width=w, color=C_CORAL, label=r"$\delta G_{\mathrm{span}}$ (523 K, MPA-0)")
ax1.axhline(0, color="#334155", lw=0.9)

for b_idx, (bars, col) in enumerate(((b1, C_NAVY), (b2, C_TEAL), (b3, C_AMBER), (b4, C_CORAL))):
    for g_idx, bar in enumerate(bars):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.06 if h >= 0 else -0.07
        cx = bar.get_x() + bar.get_width()/2
        ha = "center"
        # Prevent adjacent same-height Ca labels (0.12 / 0.13) and Ba (-1.21 next to -1.36 bar) from touching!
        if g_idx == 0 and b_idx == 0:
            cx -= 0.04; ha = "center"
        elif g_idx == 0 and b_idx == 1:
            cx -= 0.05; off += 0.24
        elif b_idx == 2:
            cx -= 0.05; ha = "center"
        elif g_idx == 2 and b_idx == 0:
            cx += 0.06; ha = "right"
        elif g_idx == 2 and b_idx == 1:
            cx += 0.04; ha = "left"
        h_disp = 0.0 if abs(h) < 0.005 else (math.floor(abs(h)*100 + 0.5)/100.0 * (1 if h >= 0 else -1))
        lbl = f"{h_disp:+.2f}" if h_disp < 0 else f"{h_disp:.2f}"
        ax1.text(cx, h + off, lbl, ha=ha, va=va, fontsize=5.5, fontweight="bold", color=col)

ax1.annotate(
    "Only Ba²⁺ self-enriches\nthe LaN(100) surface!",
    xy=(x[2] + offsets[0] - 0.11, -0.68), xytext=(-0.48, -0.95),
    arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.10"),
    ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_TEAL,
    bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_TEAL, lw=0.8),
)
ax1.set_xticks(x)
ax1.set_xticklabels(els, fontsize=8.2)
ax1.set_ylabel("Energy (eV)")
ax1.set_xlim(-0.85, x[-1] + 0.72)
ax1.set_ylim(-1.72, 3.25)
ax1.grid(True, axis="y", alpha=0.22, ls="--")
ax1.legend(loc="upper right", fontsize=6.7)
ax1.set_title("A. Alkaline-Earth Segregation & Span", loc="left", pad=8)

# --- Panel B: T-Dependent Phase Stability of Ba2La6N-VN (MPA-0 FP64, 10 bar 1:3 N2:H2, 1% NH3) ---
base_m = d1e["models"]["medium-mpa-0"]["dopants"]["Ba"]["decomp_250C_10bar_with_trimer"]
Ts = np.linspace(200, 560, 73)
g_ba2n, g_ba3n2, g_banh, g_bah2_10, g_bah2_1 = [], [], [], [], []
for T_C in Ts:
    dn2_10 = dmu("N2",  T_C, 10.0, 0.01)
    dh2_10 = dmu("H2",  T_C, 10.0, 0.01)
    da_10  = dmu("NH3", T_C, 10.0, 0.01)
    dh2_1  = dmu("H2",  T_C,  1.0, 0.01)
    da_1   = dmu("NH3", T_C,  1.0, 0.01)
    g_ba2n.append(base_m["to_M2N"] / 2.0)
    g_ba3n2.append((base_m["to_M3N2"] - (1.0/6.0)*dn2_10) / 2.0)
    g_banh.append((base_m["to_MNH"] - 0.5*dn2_10 - dh2_10) / 2.0)
    g_bah2_10.append((base_m["to_MH2_NH3"] + da_10 - 3.5*dh2_10) / 2.0)
    g_bah2_1.append((base_m["to_MH2_NH3"] + da_1  - 3.5*dh2_1)  / 2.0)

ax2.axhspan(0, 1.55, color=C_MINT, alpha=0.10, zorder=0)
ax2.axhline(0, color="#334155", lw=1.1, ls="-", zorder=1)
ax2.plot(Ts, g_ba3n2,   color=C_NAVY,  lw=1.9, ls="--", label=r"$\rightarrow \mathrm{Ba_3N_2}$")
ax2.plot(Ts, g_ba2n,    color=C_SKY,   lw=1.9, ls="-.", label=r"$\rightarrow \mathrm{Ba_2N}$")
ax2.plot(Ts, g_banh,    color=C_AMBER, lw=2.1, ls="-",  label=r"$\rightarrow \mathrm{BaNH}$ (10 bar)")
ax2.plot(Ts, g_bah2_1,  color=C_PURP,  lw=2.0, ls=":",  label=r"$\rightarrow \mathrm{BaH_2}$ (1 bar)")
ax2.plot(Ts, g_bah2_10, color=C_CORAL, lw=2.4, ls="-",  label=r"$\rightarrow \mathrm{BaH_2}$ (10 bar)")

# Highlight synthesis point (550 C, 1 bar, 50% NH3 -> +0.07 min) cleanly ABOVE curves (zero crossing!)
ax2.scatter([550], [0.07], color=C_TEAL, marker="*", s=150, edgecolor="#0F5156", lw=0.8, zorder=10)
ax2.annotate("550 °C Synth.\n(+0.07 eV/Ba)", xy=(546, 0.09), xytext=(412, 0.30),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
             fontsize=7.2, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=C_TEAL, lw=0.8), zorder=9)
ax2.text(208, 0.28, "Stable Zone (ΔG > 0)", fontsize=7.2, fontweight="bold", color=C_TEAL)
ax2.set_xlabel("Temperature (°C)")
ax2.set_ylabel(r"Exsolution $\Delta G$ per $\mathrm{Ba^{2+}}$ (eV / Ba, MPA-0)")
ax2.set_xlim(195, 575)
ax2.set_ylim(-0.68, 1.52)
ax2.grid(True, alpha=0.22, ls="--")
ax2.legend(loc="upper center", ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=1.8)
ax2.set_title(r"B. $\mathrm{Ba_2La_6N\text{-}V_N}$ Phase Diagram (MPA-0)", loc="left", pad=8)

# --- Panel C: Constrained Kinetic Pull-Out Barrier for Monomeric BaH2 Extraction (OMAT-0 & MPA-0) ---
scan = d1e["BaH2_kinetic_extraction_scan"]
dz = scan["dz_A"]
eo = scan["dE_OMAT0_FP64_eV"]
em = scan["dE_MPA0_FP64_SP_eV"]

ax3.plot(dz, em, "s--", color=C_NAVY, lw=2.2, ms=6.0, label=r"MACE-MPA-0 + D3 ($E_{\mathrm{ext}} = 2.09$ eV)")
ax3.plot(dz, eo, "o-",  color=C_TEAL, lw=2.4, ms=6.0, label=r"MACE-OMAT-0 + D3 ($E_{\mathrm{ext}} = 1.91$ eV)")
ax3.fill_between(dz, eo, em, color=C_MINT, alpha=0.16)

ax3.annotate(
    "Kinetically Trapped!\n1.91–2.09 eV Lattice Pull-Out\n(Unconstrained BaH₂ snaps back\ninto rocksalt site: Δz = 0.04 Å)",
    xy=(2.95, 2.11), xytext=(0.02, 2.38),
    arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_NAVY,
    bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C_NAVY, lw=0.8), zorder=9,
)
ax3.set_xlabel(r"Vertical $\mathrm{BaH_2}$ Extraction Displacement $\Delta z$ (Å)")
ax3.set_ylabel("Extraction Energy ΔE (eV, FP64)")
ax3.set_xlim(-0.15, 3.68)
ax3.set_ylim(-0.12, 2.95)
ax3.grid(True, alpha=0.22, ls="--")
ax3.legend(loc="lower right", fontsize=7.0)
ax3.set_title(r"C. Kinetic Barrier to $\mathrm{BaH_2}$ Leaching", loc="left", pad=8)

out_dir = os.path.join("publication_package", "figures")
fig.savefig(os.path.join(out_dir, "fig5_phase_stability_and_alkaline_earth.png"), dpi=300)
fig.savefig(os.path.join(out_dir, "fig5_phase_stability_and_alkaline_earth.svg"))
plt.close(fig)
print("Saved fig5_phase_stability_and_alkaline_earth.png & .svg!")
