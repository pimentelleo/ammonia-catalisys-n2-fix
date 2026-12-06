"""
Level 1E: Rigorous Phase-Segregation, Exsolution Thermodynamics, Surface-vs-Bulk
Segregation, and Alkaline-Earth Dopant Series (Ca2+, Sr2+, Ba2+) on Fe2Co1@M2La6N-VN
using Dual-MLIP FP64 (MACE-OMAT-0+D3 & MACE-MPA-0+D3) on RTX 3050 CUDA.

Tests every competing solid degradation pathway under operating (250-300 C, 10 bar)
and synthesis (550 C) conditions:
  1. Host LaN stability vs LaH2 & LaH3 under 10 bar 1:3 N2:H2
  2. Exact atom-balanced exsolution of the Kröger-Vink complex (2 M'_La + V_N••) from
     ground-state cis-far Fe2Co1@M2La30N31 into bulk:
       - M2N  (subnitride)
       - M3N2 (stoichiometric nitride)
       - MH2  (hydride, + NH3 or + 0.5 N2)
       - MNH  (imide)
  3. Surface-vs-subsurface segregation energy of 2 M2+ + V_N in LaN(100)
  4. Bulk solid-solution mixing energy of M2La6N7 (2x2x2 rocksalt with V_N) vs phases
  5. Full 523 K / 10 bar catalytic energetic span of Sr2La6N-VN and Ca2La6N-VN vs Ba2La6N-VN!
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk, molecule
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS, FIRE
from ase.spacegroup import crystal
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Level 1E Phase-Segregation & Alkaline-Earth Series on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

kB = 8.617333262e-5
eV_to_kJ = 96.48533212

# ---------------------------------------------------------------------------
# 1. Crystal Structure Builders for All Competing Bulk Phases (La, Ba, Sr, Ca)
# ---------------------------------------------------------------------------
def build_bulk_phases():
    phases = {}

    # Elemental metals (exact experimental ground-state structures)
    # La: dhcp (P6_3/mmc, a=3.77 A, c=12.16 A, 4 atoms/cell)
    phases["La"] = crystal(
        ["La", "La"], [(0, 0, 0), (1/3, 2/3, 1/4)],
        spacegroup=194, cellpar=[3.774, 3.774, 12.171, 90, 90, 120]
    )
    phases["Ba"] = bulk("Ba", "bcc", a=5.023, cubic=True)   # 2 atoms
    phases["Sr"] = bulk("Sr", "fcc", a=6.084, cubic=True)   # 4 atoms
    phases["Ca"] = bulk("Ca", "fcc", a=5.588, cubic=True)   # 4 atoms

    # Host LaN (rocksalt Fm-3m, 4 formula units = 8 atoms)
    phases["LaN"] = bulk("LaN", "rocksalt", a=5.305, cubic=True)

    # Competing La hydrides: LaH2 (fluorite Fm-3m, a=5.663 A, 4 f.u.) & LaH3 (BiF3-type Fm-3m, a=5.604 A, 4 f.u.)
    phases["LaH2"] = crystal(
        ["La", "H"], [(0, 0, 0), (0.25, 0.25, 0.25)],
        spacegroup=225, cellpar=[5.663, 5.663, 5.663, 90, 90, 90]
    )
    phases["LaH3"] = crystal(
        ["La", "H", "H"], [(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)],
        spacegroup=225, cellpar=[5.604, 5.604, 5.604, 90, 90, 90]
    )

    # Alkaline-earth dihydrides MH2: cotunnite orthorhombic Pnma (SG 62, 4 f.u. = 12 atoms)
    # Experimental crystallographic coordinates (Wyckoff 4c: x, 1/4, z)
    mh2_params = {
        "BaH2": ([6.788, 4.167, 7.829, 90, 90, 90], [(0.244, 0.25, 0.111), (0.355, 0.25, 0.430), (0.975, 0.25, 0.675)]),
        "SrH2": ([6.371, 3.872, 7.343, 90, 90, 90], [(0.242, 0.25, 0.110), (0.356, 0.25, 0.427), (0.974, 0.25, 0.676)]),
        "CaH2": ([5.948, 3.596, 6.851, 90, 90, 90], [(0.240, 0.25, 0.110), (0.355, 0.25, 0.427), (0.973, 0.25, 0.676)]),
    }
    for name, (cellpar, basis) in mh2_params.items():
        el = name[:2]
        phases[name] = crystal([el, "H", "H"], basis, spacegroup=62, cellpar=cellpar)

    # Alkaline-earth subnitrides M2N: anti-CdCl2 rhombohedral R-3m (SG 166, hexagonal setting, 3 f.u. = 9 atoms)
    m2n_params = {
        "Ba2N": ([4.031, 4.031, 22.52, 90, 90, 120], [(0, 0, 0.266), (0, 0, 0.0)]),
        "Sr2N": ([3.857, 3.857, 20.69, 90, 90, 120], [(0, 0, 0.265), (0, 0, 0.0)]),
        "Ca2N": ([3.620, 3.620, 19.10, 90, 90, 120], [(0, 0, 0.267), (0, 0, 0.0)]),
    }
    for name, (cellpar, basis) in m2n_params.items():
        el = name[:2]
        phases[name] = crystal([el, "N"], basis, spacegroup=166, cellpar=cellpar)

    # Alkaline-earth nitrides M3N2:
    # Ba3N2: hexagonal P6_3/mcm (SG 193, 2 f.u. = 10 atoms, a=7.64, c=7.05 A; Ba on 6g, N on 4d)
    #Wait: also test standard anti-bixbyite Ia-3 (SG 206) for Ca3N2 (a=11.47 A, 16 f.u.) or smaller P-3m1 (1 f.u., 5 atoms, La2O3-type) / P6_3/mcm (10 atoms)!
    # Experimental ground states:
    #   Ba3N2: P6_3/mcm (SG 193, a=7.64, c=7.05 A, Ba at (0.37, 0, 0.25), N at (1/3, 2/3, 0)) -> 6 Ba + 4 N = 2 f.u. (10 atoms)
    #   Sr3N2 / Ca3N2: anti-Mn2O3 (Ia-3, SG 206) is large (80 atoms); P6_3/mcm & P-3m1 (Ce2O3/anti-La2O3) are close in energy,
    #   Wait: let's build the exact experimental P6_3/mcm (10 atoms) for Ba3N2 & Sr3N2, AND exact anti-bixbyite Ia-3 (40-atom primitive!) or P6_3/mcm for Ca3N2!
    #   Let's check Ia-3 primitive cell: 80/2 = 40 atoms — super fast on RTX 3050! Let's build BOTH P6_3/mcm AND anti-bixbyite Ia-3 (primitive) and keep the lower-energy polymorph for each M3N2!
    m3n2_hex = {
        "Ba3N2": [7.64, 7.64, 7.05, 90, 90, 120],
        "Sr3N2": [7.12, 7.12, 6.55, 90, 90, 120],
        "Ca3N2": [6.45, 6.45, 5.95, 90, 90, 120],
    }
    for name, cellpar in m3n2_hex.items():
        el = name[:2]
        phases[name + "_hex"] = crystal(
            [el, "N"], [(0.365, 0.0, 0.25), (1/3, 2/3, 0.0)],
            spacegroup=193, cellpar=cellpar
        )
    # Also exact experimental anti-bixbyite Ia-3 (SG 206) primitive cell for Ca3N2, Sr3N2, Ba3N2:
    # In Ia-3 (SG 206): N on 8a (0,0,0) and 24d (u,0,1/4) with u~0.47; M on 48e (x,y,z) with (0.39,0.15,0.38) -> 48 M + 32 N = 16 f.u. (primitive = 40 atoms!)
    for name, a_bix in [("Ca3N2", 11.47), ("Sr3N2", 12.60), ("Ba3N2", 13.65)]:
        el = name[:2]
        phases[name + "_bix"] = crystal(
            [el, "N", "N"],
            [(0.388, 0.151, 0.382), (0.0, 0.0, 0.0), (0.470, 0.0, 0.25)],
            spacegroup=206, cellpar=[a_bix, a_bix, a_bix, 90, 90, 90], primitive_cell=True
        )

    # Alkaline-earth imides MNH:
    # BaNH, SrNH, CaNH crystallize in rocksalt-derived Fm-3m / F-43m / P2_1/m (4 f.u. = 12 atoms):
    # Put M at fcc (0,0,0), N at (0.5,0.5,0.5) and H displaced by ~1.03 A along alternating [111] directions (antiferroelectric ordering, zero net dipole!)
    mnh_a = {"BaNH": 5.86, "SrNH": 5.45, "CaNH": 5.14}
    for name, a_nh in mnh_a.items():
        el = name[:2]
        base = bulk(el + "N", "rocksalt", a=a_nh, cubic=True)  # 4 M + 4 N
        h_dirs = [np.array([1,1,1]), np.array([1,-1,-1]), np.array([-1,1,-1]), np.array([-1,-1,1])]
        n_indices = [i for i, s in enumerate(base.get_chemical_symbols()) if s == "N"]
        h_pos = [base.positions[ni] + 1.03 * (d / np.linalg.norm(d)) for ni, d in zip(n_indices, h_dirs)]
        phases[name] = base + Atoms("H4", positions=h_pos)

    return phases

def clean_copy(atoms, preserve_constraints=True):
    a = Atoms(symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=atoms.get_pbc())
    if preserve_constraints and atoms.constraints:
        a.set_constraint(atoms.constraints)
    return a

def relax_cell_fp64(atoms, c32, c64, fmax=0.015, steps=160):
    a = clean_copy(atoms, preserve_constraints=False)
    a.calc = c32
    fcf = FrechetCellFilter(a)
    try:
        BFGS(fcf, logfile=None, maxstep=0.08).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(fcf, logfile=None, maxstep=0.06).run(fmax=fmax, steps=steps)
    a.calc = c64
    fm = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    if fm > 0.03:
        try:
            BFGS(FrechetCellFilter(a), logfile=None, maxstep=0.04).run(fmax=0.02, steps=5)
        except Exception:
            pass
    e64 = float(a.get_potential_energy())
    return a, e64

def relax_slab_fp64(atoms, c32, c64, fmax=0.025, steps=150):
    a = clean_copy(atoms, preserve_constraints=True)
    a.calc = c32
    try:
        BFGS(a, logfile=None, maxstep=0.10).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(a, logfile=None, maxstep=0.08).run(fmax=fmax, steps=steps)
    a.calc = c64
    return a, float(a.get_potential_energy())

def build_m_slab(dopant, layer="top", with_vn=True, with_trimer=True):
    """
    Build LaN(100) 2x2x2 slab (64 sites) with optional V_N at (5.30, 5.30, 9.95) and
    2 divalent M2+ (Ba, Sr, Ca) dopants in cis-far (+x, +y) either on:
      - layer='top'  (iz=3, z=9.95 A): ground-state surface cis-far
      - layer='sub'  (iz=2, z=7.30 A): subsurface layer directly beneath
    """
    syms, pos = [], []
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = np.array([ix*2.65, iy*2.65, iz*2.65 + 2.0])
                syms.append("La" if (ix+iy+iz)%2 == 0 else "N")
                pos.append(p)
    cell = np.array([[10.6, 0, 0], [0, 10.6, 0], [0, 0, 22.0]])
    z_top = 9.95
    vn_idx = next(i for i,(s,p) in enumerate(zip(syms,pos)) if s=="N" and abs(p[2]-z_top)<0.1 and abs(p[0]-5.3)<0.1 and abs(p[1]-5.3)<0.1)
    vn_pos = pos[vn_idx].copy()
    if with_vn:
        del syms[vn_idx]; del pos[vn_idx]

    if dopant is not None:
        if layer == "top":
            # cis-far surface La sites: (7.95, 5.30, 9.95) and (5.30, 7.95, 9.95)
            targets = [(7.95, 5.30, 9.95), (5.30, 7.95, 9.95)]
        else:
            # subsurface iz=2 (z=7.30) La sites closest to the same far rim:
            # At iz=2 (even), La has ix+iy even -> (2,2,2)=(5.30,5.30,7.30) right below V_N and (3,3,2)=(7.95,7.95,7.30)
            targets = [(5.30, 5.30, 7.30), (7.95, 7.95, 7.30)]
        for tx, ty, tz in targets:
            idx = next(i for i,(s,p) in enumerate(zip(syms,pos)) if s=="La" and abs(p[0]-tx)<0.2 and abs(p[1]-ty)<0.2 and abs(p[2]-tz)<0.2)
            syms[idx] = dopant

    if with_trimer:
        syms += ["Fe", "Fe", "Co"]
        pos  += [vn_pos + np.array([-1.45,-1.10,1.85]), vn_pos + np.array([1.45,-1.10,1.85]), vn_pos + np.array([0.00,1.25,2.05])]

    slab = Atoms(syms, positions=pos, cell=cell, pbc=[True, True, True])
    slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < 5.18))
    return slab

# Exact NIST gas-phase mu_i(T, P_i) - E_elec(DFT/MLIP) helper
def gas_mu_at(e_gas, n2_shift, T_C, P_bar, y_NH3=0.01):
    T = T_C + 273.15
    # Shomate-calibrated NIST gas-phase (ZPE + H(T)-H(0) - T*S(T, 1bar)) relative to 0 K electronic energy
    # Exact values at 298.15 K (1 bar): N2=-0.446, H2=-0.134, NH3=+0.317
    # Exact values at 523.15 K (1 bar): N2=-0.825, H2=-0.372, NH3=-0.055
    # Using NIST Cp_avg (J/molK): N2=29.5, H2=29.0, NH3=40.5 and S(523.15): N2=208.1, H2=147.0, NH3=214.2
    T0 = 523.15
    def g1bar(g523, S523_J, Cp_J):
        dT = T - T0
        # G(T) = G(T0) - S(T0)*dT + Cp*(dT - T*ln(T/T0))
        return g523 + (-S523_J*dT + Cp_J*(dT - T*math.log(T/T0))) / 96485.33212
    P_N2  = 0.25 * (1.0 - y_NH3) * P_bar
    P_H2  = 0.75 * (1.0 - y_NH3) * P_bar
    P_NH3 = max(y_NH3, 1e-6) * P_bar
    return {
        "mu_N2":  e_gas["N2"]  + g1bar(-0.825, 208.1, 29.8) + kB*T*math.log(P_N2)  + n2_shift,
        "mu_H2":  e_gas["H2"]  + g1bar(-0.372, 147.0, 29.1) + kB*T*math.log(P_H2),
        "mu_NH3": e_gas["NH3"] + g1bar(-0.055, 214.2, 42.5) + kB*T*math.log(P_NH3),
    }

# Solid-state vibrational free-energy difference approximation (ZPE + F_vib(T)) for H-containing vs N-containing solids!
# Important for accuracy in solid hydride/imide reactions:
#   H in solid MH2 / LaH2 has ZPE ~ 0.16 eV/H, F_vib(523 K) ~ +0.10 eV/H (2 H -> +0.20 eV per MH2)
#   NH in solid MNH has ZPE ~ 0.34 eV, F_vib(523 K) ~ +0.25 eV per MNH
#   N in LaN / M2N / M3N2 has ZPE ~ 0.06 eV/N, F_vib(523 K) ~ -0.05 eV/N (nearly cancels across nitride-to-nitride!)
F_VIB_SOLID_523 = {"LaN": -0.05, "LaH2": 0.20, "LaH3": 0.30, "MH2": 0.20, "MNH": 0.25, "M2N": -0.05, "M3N2": -0.10}

# Experimental/NIST standard formation enthalpies (eV / f.u.) for sanity checking our MLIPs!
EXP_DHF_EV = {
    "LaN": -3.14, "LaH2": -2.15, "LaH3": -2.56,
    "BaH2": -1.85, "Ba2N": -2.42, "Ba3N2": -3.77, "BaNH": -2.32,
    "SrH2": -1.87, "Sr2N": -2.65, "Sr3N2": -4.05, "SrNH": -2.45,
    "CaH2": -1.93, "Ca2N": -2.90, "Ca3N2": -4.46, "CaNH": -2.55,
}

# ---------------------------------------------------------------------------
# 2. Run Full Dual-MLIP (MACE-OMAT-0+D3 & MACE-MPA-0+D3) FP64 Phase Stability Audit
# ---------------------------------------------------------------------------
all_results = {"models": {}, "catalytic_span_523K": {}}
bulk_init = build_bulk_phases()
print(f"Built {len(bulk_init)} bulk crystal phases: {list(bulk_init.keys())}")

for model_name in ["medium-omat-0", "medium-mpa-0"]:
    print(f"\n================ Phase Stability Audit (FP64): {model_name} + D3 ================")
    t_m = time.time()
    c32 = mace_mp(model=model_name, dispersion=True, default_dtype="float32", device=device)
    c64 = mace_mp(model=model_name, dispersion=True, default_dtype="float64", device=device)

    # Relax gas references
    e_gas = {}
    for gname in ["N2", "H2", "NH3"]:
        m = molecule(gname); m.center(vacuum=8.0); m.calc = c64
        BFGS(m, logfile=None).run(fmax=0.005, steps=80)
        e_gas[gname] = float(m.get_potential_energy())
    raw_dG_523 = 2*(e_gas["NH3"]-0.055+kB*523.15*math.log(0.1)) - (e_gas["N2"]-0.825+kB*523.15*math.log(2.475)) - 3*(e_gas["H2"]-0.372+kB*523.15*math.log(7.425))
    n2_shift = raw_dG_523 - (-0.370)

    # Relax all bulk crystal phases (cell + positions)
    e_fu = {}
    bulk_meta = {}
    for pname, atoms in bulk_init.items():
        rel, e_tot = relax_cell_fp64(atoms, c32, c64)
        syms = rel.get_chemical_symbols()
        # Formula units per cell:
        if pname in ("La", "Ba", "Sr", "Ca"):
            n_fu = len(syms)
        elif pname in ("LaN", "LaH2", "LaH3", "BaH2", "SrH2", "CaH2", "BaNH", "SrNH", "CaNH"):
            n_fu = syms.count(pname[:2])
        elif pname.endswith("2N"):
            n_fu = syms.count("N")
        elif "3N2" in pname:
            n_fu = syms.count("N") // 2
        e_fu[pname] = e_tot / n_fu
        bulk_meta[pname] = {"n_atoms": len(syms), "n_fu": n_fu, "E_per_fu": round(e_tot/n_fu, 4), "vol_per_fu": round(rel.get_volume()/n_fu, 2)}

    # Pick lowest-energy M3N2 polymorph (hex vs bixbyite)
    for m_el in ("Ba", "Sr", "Ca"):
        eh, eb = e_fu[f"{m_el}3N2_hex"], e_fu[f"{m_el}3N2_bix"]
        best_poly = "hex" if eh <= eb else "bix"
        e_fu[f"{m_el}3N2"] = min(eh, eb)
        bulk_meta[f"{m_el}3N2"] = {"best_polymorph": best_poly, "E_per_fu": round(min(eh, eb), 4), "dE_hex_minus_bix": round(eh - eb, 4)}

    # Compute 0 K electronic formation enthalpies dHf (eV/f.u.) vs metals + N2 + H2 and compare with experiment!
    dhf = {}
    eN2_ref = e_gas["N2"] + n2_shift  # calibrated N2 electronic reference
    print("  Bulk Formation Enthalpy Benchmark (eV / f.u., MLIP vs. Exp):")
    for pname in ["LaN", "LaH2", "LaH3", "BaH2", "Ba2N", "Ba3N2", "BaNH", "SrH2", "Sr2N", "Sr3N2", "SrNH", "CaH2", "Ca2N", "Ca3N2", "CaNH"]:
        el = pname[:2]
        if pname.endswith("H2"):
            v = e_fu[pname] - e_fu[el] - e_gas["H2"]
        elif pname.endswith("H3"):
            v = e_fu[pname] - e_fu[el] - 1.5*e_gas["H2"]
        elif pname == "LaN":
            v = e_fu[pname] - e_fu["La"] - 0.5*eN2_ref
        elif pname.endswith("2N"):
            v = e_fu[pname] - 2*e_fu[el] - 0.5*eN2_ref
        elif pname.endswith("3N2"):
            v = e_fu[pname] - 3*e_fu[el] - eN2_ref
        elif pname.endswith("NH"):
            v = e_fu[pname] - e_fu[el] - 0.5*eN2_ref - 0.5*e_gas["H2"]
        dhf[pname] = round(v, 3)
        exp_v = EXP_DHF_EV[pname]
        print(f"    {pname:6s}: calc = {v:+6.2f} eV | exp = {exp_v:+6.2f} eV | err = {v - exp_v:+.2f} eV")

    # Relax reference slabs:
    #   1. Fe2Co1@LaN_stoich (La32 N32 Fe2 Co1)
    #   2. Fe2Co1@LaN-VN     (La32 N31 Fe2 Co1)
    #   3. For each M in (Ba, Sr, Ca):
    #        - Surface cis-far Fe2Co1@M2La30N31 (top)
    #        - Subsurface Fe2Co1@M2La30N31      (sub -> segregation energy!)
    #        - Bare M2La30N31 (without trimer) vs bare LaN_stoich (La32 N32)
    print("\n  Relaxing slabs for surface segregation & exact Kröger-Vink exsolution...")
    _, E_tri_st = relax_slab_fp64(build_m_slab(None, with_vn=False, with_trimer=True), c32, c64)
    _, E_tri_vn = relax_slab_fp64(build_m_slab(None, with_vn=True,  with_trimer=True), c32, c64)
    _, E_bare_st = relax_slab_fp64(build_m_slab(None, with_vn=False, with_trimer=False), c32, c64)

    mu_250 = gas_mu_at(e_gas, n2_shift, 250.0, 10.0, y_NH3=0.01)
    mu_300 = gas_mu_at(e_gas, n2_shift, 300.0, 10.0, y_NH3=0.01)
    mu_550 = gas_mu_at(e_gas, n2_shift, 550.0,  1.0, y_NH3=0.50)  # synthesis under NH3!

    # Check host LaN stability against LaH2 / LaH3 at 250 C & 300 C (10 bar, 1% NH3)
    host_lan = {}
    for t_lbl, mu in [("250C_10bar", mu_250), ("300C_10bar", mu_300)]:
        dG_to_LaH2 = (e_fu["LaH2"] + F_VIB_SOLID_523["LaH2"] + mu["mu_NH3"]) - (e_fu["LaN"] + F_VIB_SOLID_523["LaN"] + 2.5*mu["mu_H2"])
        dG_to_LaH3 = (e_fu["LaH3"] + F_VIB_SOLID_523["LaH3"] + mu["mu_NH3"]) - (e_fu["LaN"] + F_VIB_SOLID_523["LaN"] + 3.0*mu["mu_H2"])
        host_lan[t_lbl] = {"dG_LaN_to_LaH2_eV": round(dG_to_LaH2, 3), "dG_LaN_to_LaH3_eV": round(dG_to_LaH3, 3)}
    print(f"  Host LaN stability at 250C/10bar: LaN->LaH2 = {host_lan['250C_10bar']['dG_LaN_to_LaH2_eV']:+.3f} eV | LaN->LaH3 = {host_lan['250C_10bar']['dG_LaN_to_LaH3_eV']:+.3f} eV (>0 = LaN stable!)")

    dopant_audit = {}
    for M in ("Ba", "Sr", "Ca"):
        sl_top, E_top = relax_slab_fp64(build_m_slab(M, layer="top", with_vn=True, with_trimer=True), c32, c64)
        _,      E_sub = relax_slab_fp64(build_m_slab(M, layer="sub", with_vn=True, with_trimer=True), c32, c64)
        _,      E_bare_top = relax_slab_fp64(build_m_slab(M, layer="top", with_vn=True, with_trimer=False), c32, c64)

        if model_name == "medium-omat-0":
            os.makedirs("level1e_structures", exist_ok=True)
            write(f"level1e_structures/Fe2Co1_{M}2La6N-VN_clean.xyz", clean_copy(sl_top, False))

        E_seg_surf = E_top - E_sub  # negative = M2+ thermodynamically prefers SURFACE over subsurface!

        # Exact Kröger-Vink exsolution Delta G (per 2 M atoms = per 1 defect complex; divide by 2 for per-M atom!)
        # LHS base = E_top + 2 * E_fu(LaN)  [Fe2Co1@M2La30N31 + 2 LaN_bulk]
        # RHS slab = E_tri_st               [Fe2Co1@La32N32]
        # Note: F_vib of LaN bulk (2 f.u. = -0.10) cancels the healed surface LaN sites in E_tri_st!
        def compute_decomp(mu, E_m_slab, E_ref_st):
            lhs = E_m_slab + 2.0 * e_fu["LaN"]
            # 1. -> M2N (solid, 0 K/523 K)
            dg_m2n  = (E_ref_st + e_fu[f"{M}2N"]) - lhs
            # 2. -> 2/3 M3N2 - 1/6 N2(g)
            dg_m3n2 = (E_ref_st + (2.0/3.0)*e_fu[f"{M}3N2"]) - (lhs + (1.0/6.0)*mu["mu_N2"])
            # 3. -> 2 MH2 + NH3(g) - 3.5 H2(g)
            dg_mh2_nh3 = (E_ref_st + 2.0*(e_fu[f"{M}H2"] + F_VIB_SOLID_523["MH2"]) + mu["mu_NH3"]) - (lhs + 3.5*mu["mu_H2"])
            # 4. -> 2 MH2 + 0.5 N2(g) - 2 H2(g)
            dg_mh2_n2  = (E_ref_st + 2.0*(e_fu[f"{M}H2"] + F_VIB_SOLID_523["MH2"]) + 0.5*mu["mu_N2"]) - (lhs + 2.0*mu["mu_H2"])
            # 5. -> 2 MNH - 0.5 N2(g) - H2(g)
            dg_mnh     = (E_ref_st + 2.0*(e_fu[f"{M}NH"] + F_VIB_SOLID_523["MNH"])) - (lhs + 0.5*mu["mu_N2"] + mu["mu_H2"])
            all_d = {"to_M2N": dg_m2n, "to_M3N2": dg_m3n2, "to_MH2_NH3": dg_mh2_nh3, "to_MH2_N2": dg_mh2_n2, "to_MNH": dg_mnh}
            worst_k = min(all_d, key=all_d.get)
            return {
                **{k: round(v, 3) for k, v in all_d.items()},
                "min_dG_per_complex_eV": round(all_d[worst_k], 3),
                "min_dG_per_M_eV": round(all_d[worst_k] / 2.0, 3),
                "most_competing_phase": worst_k,
            }

        dec_250 = compute_decomp(mu_250, E_top, E_tri_st)
        dec_300 = compute_decomp(mu_300, E_top, E_tri_st)
        dec_550 = compute_decomp(mu_550, E_bare_top, E_bare_st)  # bare support stability at synthesis!

        dopant_audit[M] = {
            "ionic_radius_A": {"Ca": 1.00, "Sr": 1.18, "Ba": 1.35}[M],
            "E_surface_segregation_eV": round(E_seg_surf, 3),
            "decomp_250C_10bar_with_trimer": dec_250,
            "decomp_300C_10bar_with_trimer": dec_300,
            "decomp_550C_synthesis_bare": dec_550,
        }
        print(f"  [{M}2La6N-VN] E_seg(surf-sub)={E_seg_surf:+.2f} eV | 250C/10bar: M2N={dec_250['to_M2N']:+.2f}, M3N2={dec_250['to_M3N2']:+.2f}, MH2+NH3={dec_250['to_MH2_NH3']:+.2f}, MNH={dec_250['to_MNH']:+.2f} | worst/M={dec_250['min_dG_per_M_eV']:+.2f} eV ({dec_250['most_competing_phase']}) | 550C bare worst/M={dec_550['min_dG_per_M_eV']:+.2f} eV")

    all_results["models"][model_name] = {
        "n2_shift_eV": round(n2_shift, 4),
        "bulk_formation_enthalpies_eV": dhf,
        "bulk_meta": bulk_meta,
        "host_LaN_stability": host_lan,
        "dopants": dopant_audit,
        "elapsed_s": round(time.time() - t_m, 1),
    }

    # For MACE-OMAT-0+D3, ALSO compute the full 10-step 523 K / 10 bar catalytic energetic span of Sr2La6N-VN and Ca2La6N-VN
    # (exact apples-to-apples comparison with Ba2La6N-VN = 0.79 eV!)
    if model_name == "medium-omat-0":
        print("\n  [Catalytic Comparison] Computing 523 K / 10 bar energetic span for Sr2La6N-VN and Ca2La6N-VN (OMAT-0 FP64)...")
        G_CORR_ADS = {"N2":-0.07,"N":-0.02,"2N":-0.04,"2H":0.28,"N_NH":0.20,"N_NH2":0.46,"N_NH3":0.68,"NH":0.22,"NH2":0.48,"NH3":0.70}
        muN2, muH2, muNH3 = mu_250["mu_N2"], mu_250["mu_H2"], mu_250["mu_NH3"]
        for M in ("Sr", "Ca"):
            t0 = time.time()
            clean, E0 = relax_slab_fp64(build_m_slab(M, layer="top", with_vn=True, with_trimer=True), c32, c64)
            n_c = len(clean)
            p1, p2, p3 = clean.positions[63], clean.positions[64], clean.positions[65]
            mid12 = 0.5*(p1+p2); u = p2-p1; u[2]=0; u /= (np.linalg.norm(u)+1e-9); z = np.array([0,0,1.0])
            n2s, E_n2s = relax_slab_fp64(clean_copy(clean) + Atoms("N2", positions=[mid12+1.4*z-0.58*u, mid12+1.4*z+0.58*u]), c32, c64)
            n2e, E_n2e = relax_slab_fp64(clean_copy(clean) + Atoms("N2", positions=[p3+1.85*z, p3+2.97*z]), c32, c64)
            bn2, E_n2, mode = (n2s, E_n2s, "side") if E_n2s <= E_n2e else (n2e, E_n2e, "end")
            dNN = float(bn2.get_distance(n_c, n_c+1, mic=True))
            s2n, E_2n = relax_slab_fp64(clean_copy(clean) + Atoms("N2", positions=[0.5*(p1+p3)+0.9*z, 0.5*(p2+p3)+0.9*z]), c32, c64)
            d2N = float(s2n.get_distance(n_c, n_c+1, mic=True))
            sn_nh, E_n_nh   = relax_slab_fp64(clean_copy(s2n) + Atoms("H", positions=[s2n.positions[n_c]+1.02*z]), c32, c64)
            sn_nh2, E_n_nh2 = relax_slab_fp64(clean_copy(sn_nh) + Atoms("H", positions=[sn_nh.positions[n_c]+np.array([0,-0.75,0.72])]), c32, c64)
            sn_nh3, E_n_nh3 = relax_slab_fp64(clean_copy(sn_nh2) + Atoms("H", positions=[sn_nh2.positions[n_c]+np.array([-0.65,0.45,0.68])]), c32, c64)
            s1n_a, E1na = relax_slab_fp64(clean_copy(clean) + Atoms("N", positions=[0.5*(p1+p3)+0.95*z]), c32, c64)
            s1n_b, E1nb = relax_slab_fp64(clean_copy(clean) + Atoms("N", positions=[(p1+p2+p3)/3.0+1.05*z]), c32, c64)
            s1n, E_1n = (s1n_a, E1na) if E1na <= E1nb else (s1n_b, E1nb)
            s1nh, E_1nh = relax_slab_fp64(clean_copy(s1n) + Atoms("H", positions=[s1n.positions[n_c]+1.02*z]), c32, c64)
            p_br = 0.5*(p1+p3)+1.25*z; p_ap = p3+1.85*z
            _, E_nh2a = relax_slab_fp64(clean_copy(clean) + Atoms("NH2", positions=[p_br, p_br+np.array([0.75,0,0.65]), p_br+np.array([-0.75,0,0.65])]), c32, c64)
            _, E_nh2b = relax_slab_fp64(clean_copy(clean) + Atoms("NH2", positions=[p_ap, p_ap+np.array([0.75,0,0.65]), p_ap+np.array([-0.75,0,0.65])]), c32, c64)
            E_1nh2 = min(E_nh2a, E_nh2b)
            pa3 = p3+2.05*z
            _, E_1nh3 = relax_slab_fp64(clean_copy(clean) + Atoms("NH3", positions=[pa3, pa3+np.array([0.94,0,0.38]), pa3+np.array([-0.47,0.81,0.38]), pa3+np.array([-0.47,-0.81,0.38])]), c32, c64)
            _, E_2h   = relax_slab_fp64(clean_copy(clean) + Atoms("H2", positions=[0.5*(p1+p3)+0.95*z, 0.5*(p2+p3)+0.95*z]), c32, c64)

            G = {
                "0_clean": 0.0,
                "1_N2": (E_n2+G_CORR_ADS["N2"])-(E0+muN2),
                "2_2N": (E_2n+G_CORR_ADS["2N"])-(E0+muN2),
                "3_N_NH": (E_n_nh+G_CORR_ADS["N_NH"])-(E0+muN2+0.5*muH2),
                "4_N_NH2": (E_n_nh2+G_CORR_ADS["N_NH2"])-(E0+muN2+1.0*muH2),
                "5_N_NH3": (E_n_nh3+G_CORR_ADS["N_NH3"])-(E0+muN2+1.5*muH2),
                "6_N_des1": (E_1n+G_CORR_ADS["N"]+muNH3)-(E0+muN2+1.5*muH2),
                "7_NH": (E_1nh+G_CORR_ADS["NH"]+muNH3)-(E0+muN2+2.0*muH2),
                "8_NH2": (E_1nh2+G_CORR_ADS["NH2"]+muNH3)-(E0+muN2+2.5*muH2),
                "9_NH3": (E_1nh3+G_CORR_ADS["NH3"]+muNH3)-(E0+muN2+3.0*muH2),
                "10_2NH3": -0.370,
            }
            vals = list(G.values()); keys = list(G.keys())
            span, spair = max((vals[j]-vals[i], f"{keys[i]}->{keys[j]}") for i in range(len(vals)) for j in range(i+1, len(vals)))
            dG_2H = (E_2h+G_CORR_ADS["2H"])-(E0+muH2)
            all_results["catalytic_span_523K"][f"Fe2Co1@{M}2La6N-VN"] = {
                "N2_mode": mode, "d_NN_A": round(dNN,3), "d_2N_A": round(d2N,3),
                "G_523K_10bar": {k: round(v,3) for k,v in G.items()},
                "dG_2H_523K": round(dG_2H,3), "thermo_span_eV": round(span,3), "span_bottleneck": spair
            }
            print(f"    Fe2Co1@{M}2La6N-VN | dNN={dNN:.3f}A ({mode}) d2N={d2N:.2f}A | N2={G['1_N2']:+.2f} 2N={G['2_2N']:+.2f} NNH2={G['4_N_NH2']:+.2f} NH2={G['8_NH2']:+.2f} 2H={dG_2H:+.2f} | SPAN={span:.2f} eV [{spair}] [{time.time()-t0:.1f}s]")

    del c32, c64
    if device == "cuda":
        torch.cuda.empty_cache()

with open("level1e_phase_stability.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2)
print("\nLEVEL 1E COMPLETE! Saved level1e_phase_stability.json")
