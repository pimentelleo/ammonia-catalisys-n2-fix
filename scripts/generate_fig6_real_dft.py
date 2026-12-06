"""
Level 2D Figure 6: Real Spin-Polarized Plane-Wave DFT Validation (Quantum ESPRESSO 7.5,
PBE-D3(BJ), GBRV USPP, 40/320 Ry, nspin=2) — 3-Panel Publication Figure (300 DPI PNG + SVG):
  Panel A: Quantitative Real DFT vs. MACE-OMAT-0+D3 vs. MACE-MPA-0+D3 benchmark
           (Undoped 2*N & *N+*NH2, Ba2La6N *N+*NH2, Exact +1.59 eV Ba2+ De-Poisoning, Ea(N2))
  Panel B: Real Spin-Resolved Co-3d PDOS (projwfc.exe) proving the -0.33 eV Hammer-Norskov
           d-band downshift upon Ba2+ doping AND exchange-splitting collapse (1.71 -> 0.12 eV) at TS(N2)!
  Panel C: Atomic Löwdin Spin Moment Evolution (Fe1, Fe2, Co, M_tot) along N2 activation & cleavage.
"""
import glob
import json
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.1,
    "axes.titlesize": 9.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 6.9,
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

dft = json.load(open("dft_pilot/gbrv_full_dft_results.json"))

def load_pdos(run_dir, atom_indices, orb="d"):
    E, up, dn = None, None, None
    for idx in atom_indices:
        for fp in glob.glob(os.path.join(run_dir, f"*pdos_atm#{idx}(*)_wfc#*({orb})")):
            arr = np.loadtxt(fp, comments="#")
            if E is None:
                E = arr[:, 0]
                up = np.zeros_like(E)
                dn = np.zeros_like(E)
            up += arr[:, 1]
            dn += arr[:, 2]
    return E, up, dn

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.9), gridspec_kw={"width_ratios": [1.18, 1.08, 1.02]})
plt.subplots_adjust(wspace=0.31)

# ---------------------------------------------------------------------------
# Panel A: Direct Real Spin-DFT vs. MACE-OMAT-0 vs. MACE-MPA-0 Benchmark (523 K, 10 bar)
# ---------------------------------------------------------------------------
cats = [
    "Undoped\nG(2*N)",
    "Undoped\nG(*N+*NH₂)",
    "Ba₂La₆N\nG(*N+*NH₂)",
    "Ba²⁺ Shift\nΔG(*N+*NH₂)",
    "Ba₂La₆N\nEa(N₂→2*N)",
]
v_dft  = [-1.63, -1.77, -0.18, +1.59, +1.47]
v_omat = [-1.96, -2.22, -0.86, +1.36, +1.05]
v_mpa  = [-1.60, -2.21, -1.31, +0.90, +0.81]

x = np.arange(len(cats)) * 1.62
w = 0.29
gap = 0.06
b1 = ax1.bar(x - w - gap, v_dft,  width=w, color=C_TEAL,  edgecolor="white", lw=0.6, label="Real Spin-DFT (QE PBE-D3)", zorder=3)
b2 = ax1.bar(x,           v_omat, width=w, color=C_NAVY,  edgecolor="white", lw=0.6, label="MACE-OMAT-0 + D3 (FP64)", zorder=3)
b3 = ax1.bar(x + w + gap, v_mpa,  width=w, color=C_AMBER, edgecolor="white", lw=0.6, label="MACE-MPA-0 + D3 (FP64)", zorder=3)
ax1.axhline(0, color="#334155", lw=0.9, zorder=2)

for b_idx, (bars, col) in enumerate(((b1, C_TEAL), (b2, C_NAVY), (b3, C_AMBER))):
    for g_idx, bar in enumerate(bars):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.08 if h >= 0 else -0.08
        cx = bar.get_x() + bar.get_width()/2
        ax1.text(
            cx, h + off, f"{h:+.2f}", ha="center", va=va, rotation=90,
            fontsize=6.5, fontweight="bold", color=col, zorder=6,
        )

ax1.annotate(
    "Confirmed in Real DFT!\n+1.59 eV De-Poisoning\n(Stronger than both MLIPs)",
    xy=(x[3] - w - gap, 2.28), xytext=(x[0] - 0.55, 2.38),
    arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.06"),
    ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_TEAL,
    bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.85), zorder=9,
)
ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=7.3)
ax1.set_ylabel("Energy / Free Energy at 523 K (eV)")
ax1.set_xlim(-0.85, x[-1] + 0.85)
ax1.set_ylim(-3.05, 3.05)
ax1.grid(True, axis="y", alpha=0.22, ls="--", zorder=0)
ax1.legend(loc="lower right", fontsize=6.6)
ax1.set_title("A. Real Spin-DFT vs. Dual-MLIP Benchmark", loc="left", pad=8)

# ---------------------------------------------------------------------------
# Panel B: Real Spin-Resolved Co-3d PDOS (projwfc.exe) — Labels strictly left of E_F!
# ---------------------------------------------------------------------------
E_un, u_un, d_un = load_pdos("dft_pilot/gbrv_runs/Undoped_LaN_clean", [66], "d")
ef_un = dft["slabs"]["Undoped_LaN_clean"]["E_Fermi_eV"]

E_ba, u_ba, d_ba = load_pdos("dft_pilot/gbrv_runs/GS_Ba2La6N_clean", [66], "d")
ef_ba = dft["slabs"]["GS_Ba2La6N_clean"]["E_Fermi_eV"]

E_ts, u_ts, d_ts = load_pdos("dft_pilot/gbrv_runs/GS_Ba2La6N_TS_N2", [66], "d")
_,    nu_ts, nd_ts = load_pdos("dft_pilot/gbrv_runs/GS_Ba2La6N_TS_N2", [67, 68], "p")
ef_ts = dft["slabs"]["GS_Ba2La6N_TS_N2"]["E_Fermi_eV"]

def norm_clip(arr, scale=2.0):
    mx = np.max(arr) if np.max(arr) > 0 else 1.0
    return (arr / mx) * scale

y_offs = [14.4, 7.2, 0.0]
rel_un = E_un - ef_un
ax2.fill_between(rel_un, y_offs[0], y_offs[0] + norm_clip(u_un), color=C_CORAL, alpha=0.35)
ax2.plot(rel_un, y_offs[0] + norm_clip(u_un), color=C_CORAL, lw=1.3)
ax2.fill_between(rel_un, y_offs[0], y_offs[0] - norm_clip(d_un), color=C_CORAL, alpha=0.18)
ax2.plot(rel_un, y_offs[0] - norm_clip(d_un), color=C_CORAL, lw=1.2, ls="--")
ax2.axhline(y_offs[0], color="#94A3B8", lw=0.7)
ax2.text(-5.88, y_offs[0] + 2.45, r"Undoped Clean: $\varepsilon_d(\mathrm{Co})=-1.06$ eV ($1.46\mu_{\mathrm{B}}$)",
         fontsize=6.4, fontweight="bold", color=C_CORAL, va="bottom")

rel_ba = E_ba - ef_ba
ax2.fill_between(rel_ba, y_offs[1], y_offs[1] + norm_clip(u_ba), color=C_TEAL, alpha=0.38)
ax2.plot(rel_ba, y_offs[1] + norm_clip(u_ba), color=C_TEAL, lw=1.3)
ax2.fill_between(rel_ba, y_offs[1], y_offs[1] - norm_clip(d_ba), color=C_TEAL, alpha=0.18)
ax2.plot(rel_ba, y_offs[1] - norm_clip(d_ba), color=C_TEAL, lw=1.2, ls="--")
ax2.axhline(y_offs[1], color="#94A3B8", lw=0.7)
ax2.text(-5.88, y_offs[1] + 2.45, r"Ba$_2$La$_6$N Clean: $\varepsilon_d(\mathrm{Co})=-1.39$ eV (−0.33)",
         fontsize=6.4, fontweight="bold", color=C_TEAL, va="bottom")

rel_ts = E_ts - ef_ts
ax2.fill_between(rel_ts, y_offs[2], y_offs[2] + norm_clip(u_ts), color=C_NAVY, alpha=0.35)
ax2.plot(rel_ts, y_offs[2] + norm_clip(u_ts), color=C_NAVY, lw=1.3)
ax2.fill_between(rel_ts, y_offs[2], y_offs[2] - norm_clip(d_ts), color=C_NAVY, alpha=0.18)
ax2.plot(rel_ts, y_offs[2] - norm_clip(d_ts), color=C_NAVY, lw=1.2, ls="--")
ax2.plot(rel_ts, y_offs[2] + norm_clip(nu_ts, 1.35), color=C_AMBER, lw=1.2, alpha=0.95, label=r"$\mathrm{N_{ads}}\;2p$ (TS)")
ax2.plot(rel_ts, y_offs[2] - norm_clip(nd_ts, 1.35), color=C_AMBER, lw=1.2, alpha=0.95)
ax2.axhline(y_offs[2], color="#94A3B8", lw=0.7)
ax2.text(-5.88, y_offs[2] + 2.45, r"Ba$_2$La$_6$N TS($\mathrm{N_2}$): $\Delta E_{\mathrm{ex}}=0.12$ eV (quenched)",
         fontsize=6.4, fontweight="bold", color=C_NAVY, va="bottom")

ax2.axvline(0.0, color="#1E293B", ls=":", lw=1.2)
ax2.text(0.14, 17.65, r"$E_{\mathrm{F}}$", fontsize=8.0, fontweight="bold", color="#1E293B")
ax2.text(2.30, 15.10, r"$\uparrow$", fontsize=8.5, fontweight="bold", color=C_SLATE)
ax2.text(2.30, 13.10, r"$\downarrow$", fontsize=8.5, fontweight="bold", color=C_SLATE)
ax2.set_xlim(-6.0, 2.8)
ax2.set_ylim(-2.9, 18.6)
ax2.set_yticks([])
ax2.set_xlabel(r"$E - E_{\mathrm{F}}$ (eV)   [Solid: spin-$\uparrow$ | Dashed: spin-$\downarrow$]")
ax2.set_ylabel("Spin-Resolved Co 3d PDOS (arb. units)")
ax2.legend(loc="lower right", fontsize=6.9)
ax2.set_title("B. Real DFT Co 3d PDOS & Spin Collapse", loc="left", pad=8)

# ---------------------------------------------------------------------------
# Panel C: Atomic Löwdin Spin Trajectory Along N2 Activation & Cleavage
# ---------------------------------------------------------------------------
st_lbls = ["Clean\nTrimer", "*N₂\n(Ads.)", "TS\n(N₂→2*N)", "*N+*NH₂\n(De-pois.)", "Undoped\n2*N (Ref)"]
st_keys = ["GS_Ba2La6N_clean", "GS_Ba2La6N_N2", "GS_Ba2La6N_TS_N2", "GS_Ba2La6N_N_NH2", "Undoped_LaN_2N"]

def get_spin(k, atom):
    rec = dft["slabs"][k]
    src = rec.get("lowdin_active") or rec.get("lowdin_key_atoms")
    return src[atom]["spin_uB"]

fe1_sp = [get_spin(k, "Fe64") for k in st_keys]
fe2_sp = [get_spin(k, "Fe65") for k in st_keys]
co_sp  = [get_spin(k, "Co66") for k in st_keys]

xp = np.arange(len(st_lbls))
ax3.plot(xp[:4], fe2_sp[:4], "s-",  color=C_AMBER, lw=2.0, ms=5.8, label=r"$\mathrm{Fe_2}$ apex")
ax3.plot(xp[:4], fe1_sp[:4], "^--", color=C_SKY,   lw=1.9, ms=5.8, label=r"$\mathrm{Fe_1}$ edge")
ax3.plot(xp[:4], co_sp[:4],  "o-",  color=C_TEAL,  lw=2.6, ms=7.0, label=r"$\mathrm{Co}$ active")
ax3.axvline(3.5, color="#94A3B8", ls="--", lw=1.1, zorder=1)
ax3.scatter([3.86], [fe2_sp[4]], color=C_AMBER, marker="s", s=40, zorder=5)
ax3.scatter([4.14], [fe1_sp[4]], color=C_SKY,   marker="^", s=40, zorder=5)
ax3.scatter([4.00], [co_sp[4]],  color=C_CORAL, marker="o", s=62, edgecolor="#7F1D1D", lw=1.0, zorder=6, label=r"Undoped $\mathrm{Co}$")

ax3.axhline(0, color="#334155", lw=0.9)
ax3.text(xp[0] + 0.14, co_sp[0] + 0.16, f"{co_sp[0]:+.2f}", ha="left",   va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)
ax3.text(xp[1] - 0.08, co_sp[1] - 0.24, f"{co_sp[1]:+.2f}", ha="right",  va="top",    fontsize=7.2, fontweight="bold", color=C_TEAL)
ax3.text(xp[2],        co_sp[2] + 0.24, f"{co_sp[2]:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)
ax3.text(xp[3],        co_sp[3] + 0.24, f"{co_sp[3]:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)
ax3.text(4.00,         co_sp[4] - 0.18, f"{co_sp[4]:+.2f}", ha="center", va="top",    fontsize=7.2, fontweight="bold", color=C_CORAL)

ax3.annotate(
    "Co Spin Quenched\n(+1.96 → +0.17 μB)\nExchange penalty raises Ea",
    xy=(2.0, 0.14), xytext=(0.18, -0.82),
    arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.12"),
    ha="left", va="center", fontsize=6.8, fontweight="bold", color=C_TEAL,
    bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.85), zorder=9,
)
ax3.set_xticks(xp)
ax3.set_xticklabels(st_lbls, fontsize=7.4)
ax3.set_ylabel(r"Atomic Löwdin Spin Moment ($\mu_{\mathrm{B}}$)")
ax3.set_xlim(-0.38, 4.45)
ax3.set_ylim(-1.35, 4.95)
ax3.grid(True, axis="y", alpha=0.22, ls="--")
ax3.legend(loc="upper left", fontsize=6.5, ncol=2, columnspacing=0.7)
ax3.set_title("C. Atomic Spin Quenching (projwfc)", loc="left", pad=8)

out_dir = os.path.join("publication_package", "figures")
fig.savefig(os.path.join(out_dir, "fig6_real_dft_pdos_and_spin.png"), dpi=300)
fig.savefig(os.path.join(out_dir, "fig6_real_dft_pdos_and_spin.svg"))
plt.close(fig)
print("Saved fig6_real_dft_pdos_and_spin.png & .svg!")
