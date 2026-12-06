"""
GPU-accelerated high-throughput atomistic screening of de novo N2 fixation catalysts
using the MACE-OMAT-0 + DFT-D3 universal machine-learning interatomic potential on RTX 3050.
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms
from ase.build import bcc111, bcc110, hcp0001, fcc111, graphene_nanoribbon, molecule
from ase.constraints import FixAtoms
from ase.optimize import BFGS, FIRE
from ase.io import write
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Setup MACE-OMAT-0 + D3 on CUDA RTX 3050
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running MACE-OMAT-0 + D3 on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")
calc = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)

# Standard CHE free energy corrections (ZPE - TS, in eV at 298.15 K)
# From Montoya et al. ChemSusChem 2015 / Skulason et al. PCCP 2012 / NIST
G_CORR_GAS = {
    "N2":  0.146 - 0.592,   # ZPE=0.146, TS=0.592 -> -0.446 eV
    "H2":  0.270 - 0.404,   # ZPE=0.270, TS=0.404 -> -0.134 eV
    "NH3": 0.912 - 0.595,   # ZPE=0.912, TS=0.595 -> +0.317 eV
}
# Adsorbed species (ZPE - T*S_vib at 298.15 K, standard CHE values in eV)
G_CORR_ADS = {
    "N2":     0.19 - 0.14,  # +0.05
    "NNH":    0.46 - 0.13,  # +0.33
    "NNH2":   0.81 - 0.14,  # +0.67
    "NHNH":   0.78 - 0.14,  # +0.64
    "NHNH2":  1.12 - 0.15,  # +0.97
    "NH2NH2": 1.44 - 0.17,  # +1.27
    "N":      0.07 - 0.04,  # +0.03
    "NH":     0.35 - 0.06,  # +0.29
    "NH2":    0.66 - 0.09,  # +0.57
    "NH3":    0.99 - 0.15,  # +0.84
    "H":      0.17 - 0.01,  # +0.16 (gives +0.24 eV relative to 0.5 H2)
}

def relax(atoms, fmax=0.04, steps=140):
    atoms = atoms.copy()
    atoms.info.clear()
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    try:
        opt.run(fmax=fmax, steps=steps)
    except Exception:
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=fmax, steps=steps)
    e = float(atoms.get_potential_energy())
    f_max = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    return atoms, e, f_max

# Calibrate gas phase references
print("\n[Stage 1] Relaxing gas-phase references...")
gas_E = {}
for name in ["N2", "H2", "NH3"]:
    m = molecule(name)
    m.center(vacuum=8.0)
    m_rel, e_m, _ = relax(m, fmax=0.005, steps=80)
    gas_E[name] = e_m

# Compute NIST calibration offset for N2 so that G(2NH3) - G(N2) - 3G(H2) = -0.340 eV
raw_dG_rxn = (
    2 * (gas_E["NH3"] + G_CORR_GAS["NH3"])
    - (gas_E["N2"] + G_CORR_GAS["N2"])
    - 3 * (gas_E["H2"] + G_CORR_GAS["H2"])
)
NIST_dG_rxn = -0.340  # eV (exact -32.8 kJ/mol at 298.15 K)
N2_EMPIRICAL_CORR = raw_dG_rxn - NIST_dG_rxn  # shift applied to G_N2 so overall rxn matches NIST
G_N2 = gas_E["N2"] + G_CORR_GAS["N2"] + N2_EMPIRICAL_CORR
G_H2 = gas_E["H2"] + G_CORR_GAS["H2"]
G_NH3 = gas_E["NH3"] + G_CORR_GAS["NH3"]
print(f"  Raw MACE-OMAT-0+D3 dG_rxn = {raw_dG_rxn:+.4f} eV | NIST = {NIST_dG_rxn:+.4f} eV")
print(f"  Applied Christensen-Norskov N2 gas correction = {N2_EMPIRICAL_CORR:+.4f} eV")
print(f"  Calibrated dG_rxn(N2 + 3H2 -> 2NH3) = {2*G_NH3 - G_N2 - 3*G_H2:+.4f} eV")

# ---------------------------------------------------------------------------
# 2. Structure Builders for Benchmarks & De Novo Catalysts
# ---------------------------------------------------------------------------
def build_metal_benchmarks():
    models = {}
    # Fe(111) C7-active facet (bcc, a=2.866 A)
    fe = bcc111("Fe", size=(2, 2, 6), a=2.866, vacuum=7.5)
    zs = np.unique(np.round(fe.positions[:, 2], 2))
    fe.set_constraint(FixAtoms(mask=fe.positions[:, 2] <= zs[2] + 0.1))
    top_idx = int(np.argmax(fe.positions[:, 2]))
    models["Fe(111)"] = {
        "family": "Benchmark Metal",
        "atoms": fe,
        "site_xy": fe.positions[top_idx, :2].copy(),
        "site_z": float(fe.positions[top_idx, 2]),
        "bridge_vec": np.array([1.2, 0.7, 0.0]),
        "spring_pair": None,
    }

    # Ru(0001) hcp terrace (a=2.706, c=4.282 A)
    ru = hcp0001("Ru", size=(3, 3, 4), a=2.706, c=4.282, vacuum=7.5)
    zs = np.unique(np.round(ru.positions[:, 2], 2))
    ru.set_constraint(FixAtoms(mask=ru.positions[:, 2] <= zs[1] + 0.1))
    top_ru = np.where(ru.positions[:, 2] >= zs[-1] - 0.1)[0]
    p0, p1 = ru.positions[top_ru[4]], ru.positions[top_ru[5]]
    models["Ru(0001)"] = {
        "family": "Benchmark Metal",
        "atoms": ru,
        "site_xy": 0.5 * (p0[:2] + p1[:2]),
        "site_z": float(zs[-1]),
        "bridge_vec": p1 - p0,
        "spring_pair": None,
    }

    # Mo(110) bcc strong-binding benchmark (a=3.147 A)
    mo = bcc110("Mo", size=(3, 3, 4), a=3.147, vacuum=7.5)
    zs = np.unique(np.round(mo.positions[:, 2], 2))
    mo.set_constraint(FixAtoms(mask=mo.positions[:, 2] <= zs[1] + 0.1))
    top_mo = np.where(mo.positions[:, 2] >= zs[-1] - 0.1)[0]
    p0, p1 = mo.positions[top_mo[4]], mo.positions[top_mo[5]]
    models["Mo(110)"] = {
        "family": "Benchmark Metal",
        "atoms": mo,
        "site_xy": 0.5 * (p0[:2] + p1[:2]),
        "site_z": float(zs[-1]),
        "bridge_vec": p1 - p0,
        "spring_pair": None,
    }

    # Ni(111) fcc weak-binding benchmark (a=3.524 A)
    ni = fcc111("Ni", size=(3, 3, 4), a=3.524, vacuum=7.5)
    zs = np.unique(np.round(ni.positions[:, 2], 2))
    ni.set_constraint(FixAtoms(mask=ni.positions[:, 2] <= zs[1] + 0.1))
    top_ni = np.where(ni.positions[:, 2] >= zs[-1] - 0.1)[0]
    p0, p1 = ni.positions[top_ni[4]], ni.positions[top_ni[5]]
    models["Ni(111)"] = {
        "family": "Benchmark Metal",
        "atoms": ni,
        "site_xy": 0.5 * (p0[:2] + p1[:2]),
        "site_z": float(zs[-1]),
        "bridge_vec": p1 - p0,
        "spring_pair": None,
    }
    return models

def build_graphene_dac(m1, m2, with_boron=False):
    """
    Build periodic (5x5) hexagonal graphene with a C4 divacancy coordinated by
    6 N atoms (M1M2-N6@Gr) or 5 N + 1 hemilabile B atom (M1M2-BN5@Gr).
    """
    a_gr = 2.468
    a1 = np.array([a_gr, 0.0, 0.0])
    a2 = np.array([0.5 * a_gr, 0.5 * math.sqrt(3) * a_gr, 0.0])
    basis = [np.array([0.0, 0.0, 8.0]), (a1 + a2) / 3.0 + np.array([0.0, 0.0, 8.0])]
    nx, ny = 5, 5
    pos = []
    for i in range(nx):
        for j in range(ny):
            for b in basis:
                pos.append(i * a1 + j * a2 + b)
    cell = np.array([nx * a1, ny * a2, [0.0, 0.0, 16.0]])
    gr = Atoms("C" * len(pos), positions=pos, cell=cell, pbc=[True, True, True])
    # Center of supercell
    center = 0.5 * (nx * a1 + ny * a2) + np.array([0.0, 0.0, 8.0])
    # Find closest C-C pair to center and remove 4 C atoms forming a symmetric 2-ring divacancy (C4 vacancy)
    dists = np.linalg.norm(gr.positions - center, axis=1)
    idx_sorted = np.argsort(dists)
    # Pick 4 atoms: central C-C bond + 2 neighbors along armchair/zigzag to create 6-coord oval pocket
    c0 = idx_sorted[0]
    # Find nearest neighbor of c0
    d_c0 = np.linalg.norm(gr.positions - gr.positions[c0], axis=1)
    nns_c0 = np.argsort(d_c0)[1:4]
    c1 = nns_c0[0]
    # Find neighbors of c0 and c1 that lie along the axis
    d_c1 = np.linalg.norm(gr.positions - gr.positions[c1], axis=1)
    nns_c1 = [i for i in np.argsort(d_c1)[1:4] if i != c0]
    # Remove c0, c1, one neighbor of c0 (opposite side), one neighbor of c1 (opposite side)
    # Specifically pick a symmetric C4 chain: c2 - c0 - c1 - c3 (4 atoms -> leaves 6 undercoordinated C atoms!)
    v01 = gr.positions[c1] - gr.positions[c0]
    c2 = min([i for i in nns_c0 if i != c1], key=lambda i: np.dot(gr.positions[i] - gr.positions[c0], v01))
    c3 = max(nns_c1, key=lambda i: np.dot(gr.positions[i] - gr.positions[c1], v01))
    remove_set = {c0, c1, c2, c3}

    # Find the 6 undercoordinated edge atoms (neighbors of remove_set not in remove_set)
    edge_indices = []
    for i in range(len(gr)):
        if i in remove_set:
            continue
        min_d = min(np.linalg.norm(gr.positions[i] - gr.positions[r]) for r in remove_set)
        if min_d < 1.65:
            edge_indices.append(i)

    # Compute metal anchor positions (center of c0-c2 and center of c1-c3)
    p_m1 = 0.5 * (gr.positions[c0] + gr.positions[c2]) + np.array([0.0, 0.0, 0.15])
    p_m2 = 0.5 * (gr.positions[c1] + gr.positions[c3]) + np.array([0.0, 0.0, 0.15])

    # Build new Atoms object with N/B dopants
    symbols = list(gr.get_chemical_symbols())
    # Sort edge indices by distance to midpoint of m1-m2 (the 2 bridging edge sites are closest to midpoint!)
    mid_m = 0.5 * (p_m1 + p_m2)
    edge_sorted = sorted(edge_indices, key=lambda i: np.linalg.norm(gr.positions[i] - mid_m))
    for k, ei in enumerate(edge_sorted):
        if with_boron and k == 0:
            symbols[ei] = "B"   # Bridging Lewis-acidic/hemilabile boron right next to M1-M2!
        else:
            symbols[ei] = "N"

    keep_idx = [i for i in range(len(gr)) if i not in remove_set]
    new_pos = [gr.positions[i] for i in keep_idx] + [p_m1, p_m2]
    new_sym = [symbols[i] for i in keep_idx] + [m1, m2]
    dac = Atoms(new_sym, positions=new_pos, cell=cell, pbc=[True, True, True])
    # Fix outer graphene ring far from active site to prevent vertical drift
    r_from_mid = np.linalg.norm(dac.positions[:, :2] - mid_m[:2], axis=1)
    fix_mask = (r_from_mid > 4.8)
    dac.set_constraint(FixAtoms(mask=fix_mask))
    b_idx = [i for i, s in enumerate(new_sym) if s == "B"]
    m1_idx, m2_idx = len(new_sym) - 2, len(new_sym) - 1
    return {
        "family": "De Novo B,N-Graphene DAC" if with_boron else "Control N-Graphene DAC",
        "atoms": dac,
        "site_xy": mid_m[:2].copy(),
        "site_z": float(mid_m[2]),
        "bridge_vec": p_m2 - p_m1,
        "m_indices": (m1_idx, m2_idx),
        "spring_pair": (m1_idx, b_idx[0]) if b_idx else None,
    }

def build_mxene_dac(m1, m2, with_boron=False):
    """
    Build (3x3) 2D Ti3C2O2 MXene monolayer with an adjacent double O-vacancy
    anchoring heteronuclear dimer M1-M2, with optional interstitial sub-surface B
    replacing the bridging C atom beneath M1-M2 ("trans-boron electronic spring").
    """
    a = 3.04
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3) * a, 0.0])
    # Standard 2H/1T-Ti3C2O2 stacking (fcc O termination)
    # z-coordinates centered around z=7.0 A
    z0 = 7.0
    layer_defs = [
        ("O",  (2/3, 2/3), z0 - 3.35),
        ("Ti", (1/3, 1/3), z0 - 2.35),
        ("C",  (2/3, 2/3), z0 - 1.25),
        ("Ti", (0.0, 0.0), z0 + 0.00),
        ("C",  (1/3, 1/3), z0 + 1.25),
        ("Ti", (2/3, 2/3), z0 + 2.35),
        ("O",  (1/3, 1/3), z0 + 3.35),
    ]
    nx, ny = 3, 3
    syms, pos = [], []
    top_o_indices = []
    upper_c_indices = []
    for i in range(nx):
        for j in range(ny):
            for el, (fx, fy), z in layer_defs:
                p = (i + fx) * a1 + (j + fy) * a2 + np.array([0.0, 0.0, z])
                idx = len(syms)
                syms.append(el)
                pos.append(p)
                if el == "O" and z > z0 + 2.5:
                    top_o_indices.append((i, j, idx))
                if el == "C" and z > z0 + 0.5:
                    upper_c_indices.append((i, j, idx))

    cell = np.array([nx * a1, ny * a2, [0.0, 0.0, 20.0]])
    # Remove two adjacent top O atoms at (1,1) and (2,1) -> create dual-vacancy pocket
    o_map = {(i, j): idx for i, j, idx in top_o_indices}
    c_map = {(i, j): idx for i, j, idx in upper_c_indices}
    rem = {o_map[(1, 1)], o_map[(2, 1)]}
    p_o1 = pos[o_map[(1, 1)]]
    p_o2 = pos[o_map[(2, 1)]]
    # Place M1 and M2 above the two vacancies, slightly drawn together into a cooperative dimer
    mid_xy = 0.5 * (p_o1[:2] + p_o2[:2])
    vec = p_o2[:2] - p_o1[:2]
    vec_u = vec / np.linalg.norm(vec)
    p_m1 = np.array([mid_xy[0] - 1.22 * vec_u[0], mid_xy[1] - 1.22 * vec_u[1], z0 + 3.85])
    p_m2 = np.array([mid_xy[0] + 1.22 * vec_u[0], mid_xy[1] + 1.22 * vec_u[1], z0 + 3.85])

    # Optional interstitial B: replace the two upper C atoms directly beneath M1-M2 (or the central bridging one)
    b_targets = {c_map[(1, 1)]} if with_boron else set()
    new_sym, new_pos = [], []
    b_new_idx = None
    for idx, (s, p) in enumerate(zip(syms, pos)):
        if idx in rem:
            continue
        if idx in b_targets:
            b_new_idx = len(new_sym)
            new_sym.append("B")
        else:
            new_sym.append(s)
        new_pos.append(p)
    m1_idx = len(new_sym)
    new_sym.append(m1); new_pos.append(p_m1)
    m2_idx = len(new_sym)
    new_sym.append(m2); new_pos.append(p_m2)

    mx = Atoms(new_sym, positions=new_pos, cell=cell, pbc=[True, True, True])
    # Fix bottom O and bottom Ti layers
    mx.set_constraint(FixAtoms(mask=mx.positions[:, 2] < z0 - 1.8))
    return {
        "family": "De Novo MXene B-Spring DAC" if with_boron else "Control MXene DAC",
        "atoms": mx,
        "site_xy": mid_xy.copy(),
        "site_z": float(z0 + 3.85),
        "bridge_vec": p_m2 - p_m1,
        "m_indices": (m1_idx, m2_idx),
        "spring_pair": (m1_idx, b_new_idx) if b_new_idx is not None else None,
    }

def build_femoco_mini_cluster():
    """
    Minimal biomimetic trinuclear Fe2Mo(mu3-C)(mu2-S)3(PH3)3 cluster model
    preserving FeMo-co's Fe2-Mo face, central interstitial mu3-carbide, and belt sulfides.
    """
    # Equilateral-like Fe-Fe-Mo triangle in xy plane at z=0, mu3-C below at z=-0.95,
    # three mu2-S bridges around edges, three PH3 terminal capping ligands
    syms = []
    pos = []
    # 0: Fe1, 1: Fe2, 2: Mo, 3: C (interstitial carbide)
    r_m = 1.50
    p_fe1 = np.array([-1.30, -0.75, 0.0])
    p_fe2 = np.array([ 1.30, -0.75, 0.0])
    p_mo  = np.array([ 0.00,  1.55, 0.0])
    p_c   = np.array([ 0.00,  0.00, -1.05])
    syms += ["Fe", "Fe", "Mo", "C"]
    pos  += [p_fe1, p_fe2, p_mo, p_c]
    # Belt mu2-S bridges: Fe1-Mo, Fe2-Mo, and bottom-side Fe1-Fe2 (leaving top Fe1-Fe2 face open for N2!)
    s_fe1_mo = 0.5 * (p_fe1 + p_mo) + np.array([-0.85, 0.45, -0.55])
    s_fe2_mo = 0.5 * (p_fe2 + p_mo) + np.array([ 0.85, 0.45, -0.55])
    s_fe1_fe2 = 0.5 * (p_fe1 + p_fe2) + np.array([0.0, -1.05, -0.75])
    syms += ["S", "S", "S"]
    pos  += [s_fe1_mo, s_fe2_mo, s_fe1_fe2]
    # Terminal PH3 ligands on Mo, Fe1, Fe2 pointing outward/downward
    for m_p, direction in [
        (p_fe1, np.array([-1.0, -0.6, -0.4])),
        (p_fe2, np.array([ 1.0, -0.6, -0.4])),
        (p_mo,  np.array([ 0.0,  1.0, -0.3])),
    ]:
        u = direction / np.linalg.norm(direction)
        p_p = m_p + 2.25 * u
        syms.append("P"); pos.append(p_p)
        # 3 H atoms around P
        perp1 = np.cross(u, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(perp1) < 1e-3:
            perp1 = np.array([1.0, 0.0, 0.0])
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(u, perp1)
        for ang in [0, 2*math.pi/3, 4*math.pi/3]:
            h_p = p_p + 1.42 * (0.45 * u + 0.89 * (math.cos(ang)*perp1 + math.sin(ang)*perp2))
            syms.append("H"); pos.append(h_p)

    cl = Atoms(syms, positions=pos)
    cl.center(vacuum=8.0)
    fe1_p, fe2_p = cl.positions[0], cl.positions[1]
    mid = 0.5 * (fe1_p + fe2_p)
    return {
        "family": "De Novo Biomimetic Cluster",
        "atoms": cl,
        "site_xy": mid[:2].copy(),
        "site_z": float(mid[2]),
        "bridge_vec": fe2_p - fe1_p,
        "m_indices": (0, 1),
        "spring_pair": (0, 3),  # Fe1 - interstitial carbide C bond!
    }

def build_balan_fe2co():
    """
    De Novo Mild-Temperature Thermocatalyst model:
    Fe2Co1 trimer anchored adjacent to a surface nitrogen vacancy (V_N) on
    Ba-doped LaN(100) rocksalt surface (inspired by Hosono Ni/LaN & 2026 Co/Ba-oxynitride-hydride).
    """
    a = 5.30  # LaN rocksalt lattice parameter
    nx, ny, nz = 2, 2, 2  # 4 layers along z (each 0.5*a = 2.65 A)
    syms, pos = [], []
    # Conventional rocksalt cell: cations at (0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5), N shifted by (.5,0,0)
    for ix in range(2 * nx):
        for iy in range(2 * ny):
            for iz in range(2 * nz):
                p = np.array([ix * 0.5 * a, iy * 0.5 * a, iz * 0.5 * a + 2.0])
                if (ix + iy + iz) % 2 == 0:
                    # Cation: substitute 25% of top-layer La with Ba for aliovalent electron donation
                    if iz == 2 * nz - 1 and (ix % 2 == 0 and iy % 2 == 0):
                        syms.append("Ba")
                    else:
                        syms.append("La")
                else:
                    syms.append("N")
                pos.append(p)
    cell = np.array([[nx * a, 0, 0], [0, ny * a, 0], [0, 0, 22.0]])
    # Create a surface N vacancy at top layer near center (ix=2, iy=1, iz=3 -> sum=6? wait 2+1+3=6 even; use ix=2, iy=2, iz=3 -> sum=7 odd!)
    vn_idx = None
    for idx, (s, p) in enumerate(zip(syms, pos)):
        if s == "N" and abs(p[2] - (3 * 0.5 * a + 2.0)) < 0.1 and abs(p[0] - a) < 0.2 and abs(p[1] - a) < 0.2:
            vn_idx = idx
            break
    vn_pos = pos[vn_idx].copy()
    del syms[vn_idx]; del pos[vn_idx]

    # Place Fe2Co1 sub-nanometer trimer right at the rim of the V_N site
    z_top = vn_pos[2]
    p_fe1 = vn_pos + np.array([-1.45, -1.10, 1.85])
    p_fe2 = vn_pos + np.array([ 1.45, -1.10, 1.85])
    p_co  = vn_pos + np.array([ 0.00,  1.25, 2.05])
    m1_idx = len(syms); syms.append("Fe"); pos.append(p_fe1)
    m2_idx = len(syms); syms.append("Fe"); pos.append(p_fe2)
    co_idx = len(syms); syms.append("Co"); pos.append(p_co)

    slab = Atoms(syms, positions=pos, cell=cell, pbc=[True, True, True])
    slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < 2.0 + 0.6 * a))
    return {
        "family": "De Novo Low-T Interfacial",
        "atoms": slab,
        "site_xy": vn_pos[:2].copy(),
        "site_z": float(z_top + 1.85),
        "bridge_vec": p_fe2 - p_fe1,
        "m_indices": (m1_idx, m2_idx),
        "spring_pair": (m1_idx, co_idx),
    }

# ---------------------------------------------------------------------------
# 3. Adsorbate Placement Helpers (end-on & side-on/bridge)
# ---------------------------------------------------------------------------
def add_adsorbate(clean_atoms, species, xy, z_top, bvec, mode="bridge"):
    a = clean_atoms.copy()
    u = np.array([bvec[0], bvec[1], 0.0])
    nrm = np.linalg.norm(u)
    u = u / nrm if nrm > 1e-3 else np.array([1.0, 0.0, 0.0])
    v = np.array([-u[1], u[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    base = np.array([xy[0], xy[1], z_top])

    if species == "N2_side":
        # Side-on / bridging N2 across dual site
        p1 = base + 1.85 * z - 0.58 * u
        p2 = base + 1.85 * z + 0.58 * u
        a += Atoms("N2", positions=[p1, p2])
    elif species == "N2_end":
        # End-on N2 above site
        p1 = base + 1.90 * z
        p2 = base + 3.02 * z
        a += Atoms("N2", positions=[p1, p2])
    elif species == "NNH_side":
        p1 = base + 1.82 * z - 0.62 * u
        p2 = base + 1.82 * z + 0.62 * u
        ph = p2 + 0.60 * u + 0.85 * z
        a += Atoms("N2H", positions=[p1, p2, ph])
    elif species == "NNH_end":
        p1 = base + 1.85 * z
        p2 = base + 3.05 * z
        ph = p2 + 0.90 * u + 0.50 * z
        a += Atoms("N2H", positions=[p1, p2, ph])
    elif species == "NHNH":
        p1 = base + 1.82 * z - 0.65 * u
        p2 = base + 1.82 * z + 0.65 * u
        ph1 = p1 - 0.45 * u + 0.90 * z
        ph2 = p2 + 0.45 * u + 0.90 * z
        a += Atoms("N2H2", positions=[p1, p2, ph1, ph2])
    elif species == "NHNH2":
        p1 = base + 1.82 * z - 0.66 * u
        p2 = base + 1.86 * z + 0.66 * u
        ph1 = p1 - 0.45 * u + 0.90 * z
        ph2 = p2 + 0.45 * u + 0.65 * z + 0.60 * v
        ph3 = p2 + 0.45 * u + 0.65 * z - 0.60 * v
        a += Atoms("N2H3", positions=[p1, p2, ph1, ph2, ph3])
    elif species == "NH2NH2":
        p1 = base + 1.90 * z - 0.70 * u
        p2 = base + 1.90 * z + 0.70 * u
        ph1 = p1 - 0.45 * u + 0.65 * z + 0.60 * v
        ph2 = p1 - 0.45 * u + 0.65 * z - 0.60 * v
        ph3 = p2 + 0.45 * u + 0.65 * z + 0.60 * v
        ph4 = p2 + 0.45 * u + 0.65 * z - 0.60 * v
        a += Atoms("N2H4", positions=[p1, p2, ph1, ph2, ph3, ph4])
    elif species == "NNH2":
        p1 = base + 1.80 * z
        p2 = base + 3.08 * z
        ph1 = p2 + 0.85 * u + 0.55 * z
        ph2 = p2 - 0.85 * u + 0.55 * z
        a += Atoms("N2H2", positions=[p1, p2, ph1, ph2])
    elif species == "N":
        p1 = base + 1.72 * z
        a += Atoms("N", positions=[p1])
    elif species == "NH":
        p1 = base + 1.78 * z
        ph = p1 + 1.02 * z
        a += Atoms("NH", positions=[p1, ph])
    elif species == "NH2":
        p1 = base + 1.88 * z
        ph1 = p1 + 0.82 * u + 0.62 * z
        ph2 = p1 - 0.82 * u + 0.62 * z
        a += Atoms("NH2", positions=[p1, ph1, ph2])
    elif species == "NH3":
        p1 = base + 2.15 * z
        for ang in [0, 2*math.pi/3, 4*math.pi/3]:
            ph = p1 + 0.94 * (math.cos(ang)*u + math.sin(ang)*v) + 0.40 * z
            a += Atoms("H", positions=[ph])
        a += Atoms("N", positions=[p1])
        # Reorder so N is first of the added atoms
        # Actually N is last, doesn't matter for energy!
    elif species == "H":
        ph = base + 1.60 * z
        a += Atoms("H", positions=[ph])
    return a

# ---------------------------------------------------------------------------
# 4. Assemble Full Screening Matrix (13 Systems)
# ---------------------------------------------------------------------------
systems = {}
systems.update(build_metal_benchmarks())

# Family A: MXene DACs (Control without B vs 5 De Novo with B-spring)
systems["MoFe@Ti3C2O2"]   = build_mxene_dac("Mo", "Fe", with_boron=False)
systems["MoFe-B@Ti3C2O2"] = build_mxene_dac("Mo", "Fe", with_boron=True)
systems["VFe-B@Ti3C2O2"]  = build_mxene_dac("V",  "Fe", with_boron=True)
systems["WFe-B@Ti3C2O2"]  = build_mxene_dac("W",  "Fe", with_boron=True)
systems["MoCo-B@Ti3C2O2"] = build_mxene_dac("Mo", "Co", with_boron=True)

# Family B: B,N-Graphene DACs (Control N6 vs De Novo BN5) + Biomimetic Fe2MoCS3 Cluster
systems["MoFe-N6@Gr"]     = build_graphene_dac("Mo", "Fe", with_boron=False)
systems["MoFe-BN5@Gr"]    = build_graphene_dac("Mo", "Fe", with_boron=True)
systems["VFe-BN5@Gr"]     = build_graphene_dac("V",  "Fe", with_boron=True)
systems["Fe2MoCS3-mini"]  = build_femoco_mini_cluster()

# Family C: Low-T Interfacial Nitride-Alloy
systems["Fe2Co1@BaLaN-VN"] = build_balan_fe2co()

print(f"\n[Stage 2] Screening {len(systems)} catalyst systems on RTX 3050...")
results = {}
os.makedirs("structures", exist_ok=True)
t_all = time.time()

for name, spec in systems.items():
    t0 = time.time()
    clean_rel, E_clean, fmax_c = relax(spec["atoms"], fmax=0.04, steps=160)
    # Recompute exact relaxed active-site center & top z
    if "m_indices" in spec:
        i1, i2 = spec["m_indices"]
        p1, p2 = clean_rel.positions[i1], clean_rel.positions[i2]
        xy = 0.5 * (p1[:2] + p2[:2])
        z_top = float(max(p1[2], p2[2]))
        bvec = p2 - p1
        d_mm_clean = float(np.linalg.norm(p2 - p1))
    else:
        xy = spec["site_xy"]
        z_top = float(np.max(clean_rel.positions[:, 2]))
        bvec = spec["bridge_vec"]
        d_mm_clean = None

    d_spring_clean = None
    if spec["spring_pair"] is not None:
        sa, sb = spec["spring_pair"]
        d_spring_clean = float(clean_rel.get_distance(sa, sb, mic=True))

    write(f"structures/{name.replace('(', '_').replace(')', '').replace('@', '_')}_clean.xyz", clean_rel)

    # Relax all key intermediates
    n_clean = len(clean_rel)
    ads_E = {}
    ads_meta = {}
    for sp in ["N2_side", "N2_end", "NNH_side", "NNH_end", "NHNH", "NHNH2", "NH2NH2", "NNH2", "N", "NH", "NH2", "NH3", "H"]:
        a_init = add_adsorbate(clean_rel, sp, xy, z_top, bvec)
        a_rel, e_a, f_a = relax(a_init, fmax=0.045, steps=110)
        ads_E[sp] = e_a
        meta = {"fmax": round(f_a, 4)}
        if sp in ("N2_side", "N2_end", "NNH_side", "NNH_end", "NHNH", "NHNH2", "NH2NH2", "NNH2"):
            # First two added atoms are the two N atoms
            d_nn = float(a_rel.get_distance(n_clean, n_clean + 1, mic=True))
            meta["d_NN"] = round(d_nn, 4)
        if spec["spring_pair"] is not None:
            sa, sb = spec["spring_pair"]
            meta["d_spring"] = round(float(a_rel.get_distance(sa, sb, mic=True)), 4)
        ads_meta[sp] = meta
        if sp in ("N2_side", "NNH_side", "NH2"):
            write(f"structures/{name.replace('(', '_').replace(')', '').replace('@', '_')}_{sp}.xyz", a_rel)

    # Pick most stable configuration for *N2 and *NNH
    best_n2_mode = "N2_side" if ads_E["N2_side"] <= ads_E["N2_end"] else "N2_end"
    E_N2_ads = ads_E[best_n2_mode]
    d_NN_ads = ads_meta[best_n2_mode]["d_NN"]
    n2_dissociated = d_NN_ads > 1.80

    best_nnh_mode = "NNH_side" if ads_E["NNH_side"] <= ads_E["NNH_end"] else "NNH_end"
    E_NNH = ads_E[best_nnh_mode]
    d_NN_nnh = ads_meta[best_nnh_mode]["d_NN"]

    dG_N2     = (E_N2_ads + G_CORR_ADS["N2"]) - (E_clean + G_N2)
    dG_NNH    = (E_NNH + G_CORR_ADS["NNH"]) - (E_clean + G_N2 + 0.5 * G_H2)
    dG_NHNH   = (ads_E["NHNH"] + G_CORR_ADS["NHNH"]) - (E_clean + G_N2 + 1.0 * G_H2)
    dG_NHNH2  = (ads_E["NHNH2"] + G_CORR_ADS["NHNH2"]) - (E_clean + G_N2 + 1.5 * G_H2)
    dG_NH2NH2 = (ads_E["NH2NH2"] + G_CORR_ADS["NH2NH2"]) - (E_clean + G_N2 + 2.0 * G_H2)
    dG_NNH2   = (ads_E["NNH2"] + G_CORR_ADS["NNH2"]) - (E_clean + G_N2 + 1.0 * G_H2)
    G4_N   = (ads_E["N"]   + G_CORR_ADS["N"]   + G_NH3) - (E_clean + G_N2 + 1.5 * G_H2)
    G5_NH  = (ads_E["NH"]  + G_CORR_ADS["NH"]  + G_NH3) - (E_clean + G_N2 + 2.0 * G_H2)
    G6_NH2 = (ads_E["NH2"] + G_CORR_ADS["NH2"] + G_NH3) - (E_clean + G_N2 + 2.5 * G_H2)
    G7_NH3 = (ads_E["NH3"] + G_CORR_ADS["NH3"] + G_NH3) - (E_clean + G_N2 + 3.0 * G_H2)
    G8_end = 2 * G_NH3 - G_N2 - 3 * G_H2  # = -0.340 eV

    dG_NH2_ref = (ads_E["NH2"] + G_CORR_ADS["NH2"] + 0.5 * G_H2) - (E_clean + G_NH3)
    dG_N_ref   = (ads_E["N"] + G_CORR_ADS["N"]) - (E_clean + 0.5 * G_N2)
    dG_H       = (ads_E["H"] + G_CORR_ADS["H"]) - (E_clean + 0.5 * G_H2)

    G_start_N2 = min(0.0, dG_N2)
    distal_steps = {
        "N2->NNH":    dG_NNH - G_start_N2,
        "NNH->NNH2":  dG_NNH2 - dG_NNH,
        "NNH2->N":    G4_N - dG_NNH2,
        "N->NH":      G5_NH - G4_N,
        "NH->NH2":    G6_NH2 - G5_NH,
        "NH2->NH3g":  G8_end - G6_NH2,
    }
    alt_steps = {
        "N2->NNH":       dG_NNH - G_start_N2,
        "NNH->NHNH":     dG_NHNH - dG_NNH,
        "NHNH->NHNH2":   dG_NHNH2 - dG_NHNH,
        "NHNH2->NH2NH2": dG_NH2NH2 - dG_NHNH2,
        "NH2NH2->NH2":   G6_NH2 - dG_NH2NH2,
        "NH2->NH3g":     G8_end - G6_NH2,
    }
    pds_dist_name = max(distal_steps, key=lambda k: distal_steps[k])
    U_L_distal = -distal_steps[pds_dist_name]
    pds_alt_name = max(alt_steps, key=lambda k: alt_steps[k])
    U_L_alt = -alt_steps[pds_alt_name]
    if U_L_alt > U_L_distal:
        best_path, U_L_best, pds_best = "Alternating", U_L_alt, pds_alt_name
    else:
        best_path, U_L_best, pds_best = "Distal", U_L_distal, pds_dist_name

    U_L_2step = -max(dG_NNH - G_start_N2, G8_end - G6_NH2)
    scaling_C = dG_NNH - dG_NH2_ref
    dG_dissoc = 2 * dG_N_ref

    spring_breath = None
    if d_spring_clean is not None:
        spring_breath = {
            "clean": round(d_spring_clean, 4),
            "N2":    ads_meta[best_n2_mode].get("d_spring"),
            "NNH":   ads_meta[best_nnh_mode].get("d_spring"),
            "NH2":   ads_meta["NH2"].get("d_spring"),
            "delta_NH2_minus_N2": round(ads_meta["NH2"].get("d_spring", 0) - ads_meta[best_n2_mode].get("d_spring", 0), 4),
        }

    results[name] = {
        "family": spec["family"],
        "n_atoms": n_clean,
        "E_clean": round(E_clean, 4),
        "d_MM_clean": round(d_mm_clean, 3) if d_mm_clean else None,
        "best_N2_mode": best_n2_mode,
        "d_NN_ads": round(d_NN_ads, 4),
        "n2_dissociated": n2_dissociated,
        "d_NN_nnh": round(d_NN_nnh, 4),
        "dG_N2": round(dG_N2, 3),
        "dG_NNH": round(dG_NNH, 3),
        "dG_NHNH": round(dG_NHNH, 3),
        "dG_NHNH2": round(dG_NHNH2, 3),
        "dG_NH2NH2": round(dG_NH2NH2, 3),
        "dG_NNH2": round(dG_NNH2, 3),
        "G4_N": round(G4_N, 3),
        "G5_NH": round(G5_NH, 3),
        "G6_NH2": round(G6_NH2, 3),
        "G7_NH3": round(G7_NH3, 3),
        "dG_NH2_ref": round(dG_NH2_ref, 3),
        "dG_N_ref": round(dG_N_ref, 3),
        "dG_dissoc_2N": round(dG_dissoc, 3),
        "dG_H": round(dG_H, 3),
        "HER_selectivity_N2_vs_H": round(dG_N2 - dG_H, 3),
        "scaling_offset_C": round(scaling_C, 3),
        "best_path": best_path,
        "U_L_best": round(U_L_best, 3),
        "PDS_best": pds_best,
        "U_L_distal": round(U_L_distal, 3),
        "U_L_alt": round(U_L_alt, 3),
        "U_L_2step": round(U_L_2step, 3),
        "distal_steps": {k: round(v, 3) for k, v in distal_steps.items()},
        "alt_steps": {k: round(v, 3) for k, v in alt_steps.items()},
        "spring_breath": spring_breath,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("screening_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    sb_str = f" | spr={spring_breath['N2']}->{spring_breath['NH2']}A" if spring_breath else ""
    print(
        f"  {name:17s} | dNN={d_NN_ads:.3f}A ({best_n2_mode:7s}) | dG_N2={dG_N2:+.2f} | "
        f"NNH={dG_NNH:+.2f} | NH2*={dG_NH2_ref:+.2f} | C={scaling_C:+.2f} | "
        f"U_L={U_L_best:+.2f}V [{best_path[:4]}:{pds_best:13s}] | dG_H={dG_H:+.2f}{sb_str} [{time.time()-t0:.1f}s]"
    )

with open("screening_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nCompleted {len(systems)} full 11-intermediate GPU screenings in {time.time()-t_all:.1f}s! Saved to screening_results.json")
