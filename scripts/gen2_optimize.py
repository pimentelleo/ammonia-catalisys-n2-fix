"""
Generation 2 Rational Catalyst Optimization & Controlled Ablation Study on RTX 3050 CUDA.
Builds directly on Gen-1 discoveries:
  1. Tunes B,N-Graphene DACs rightward from VFe-BN5@Gr (C=+0.44 eV, U_L=-0.64 V)
     to lift *NH2 desorption toward the apex of the broken-scaling volcano.
  2. Performs controlled ablations on our Gen-1 champion Fe2Co1@BaLaN-VN (U_L=-0.36 V, C=-0.27 eV):
     - Fe2Co1@LaN-VN (no Ba doping)
     - Co3@BaLaN-VN  (pure Co3 control, no Fe-Co bifunctional relay)
     - Fe3@BaLaN-VN  (pure Fe3 control, no Co desorption site)
     - Fe2Mo1@BaLaN-VN (Fe-Mo nitride-interface hybrid!)
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import BFGS, FIRE
from ase.io import write
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Gen-2 Optimization on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")
calc = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)

G_CORR_GAS = {"N2": 0.146 - 0.592, "H2": 0.270 - 0.404, "NH3": 0.912 - 0.595}
G_CORR_ADS = {
    "N2": 0.05, "NNH": 0.33, "NNH2": 0.67, "NHNH": 0.64,
    "NHNH2": 0.97, "NH2NH2": 1.27, "N": 0.03, "NH": 0.29,
    "NH2": 0.57, "NH3": 0.84, "H": 0.16,
}

def relax(atoms, fmax=0.045, steps=110):
    atoms = atoms.copy()
    atoms.info.clear()
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    try:
        opt.run(fmax=fmax, steps=steps)
    except Exception:
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=fmax, steps=steps)
    return atoms, float(atoms.get_potential_energy()), float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))

from ase.build import molecule
gas_E = {}
for name in ["N2", "H2", "NH3"]:
    m = molecule(name); m.center(vacuum=8.0)
    _, gas_E[name], _ = relax(m, fmax=0.005, steps=80)

raw_dG = 2*(gas_E["NH3"]+G_CORR_GAS["NH3"]) - (gas_E["N2"]+G_CORR_GAS["N2"]) - 3*(gas_E["H2"]+G_CORR_GAS["H2"])
G_N2  = gas_E["N2"]  + G_CORR_GAS["N2"]  + (raw_dG - (-0.340))
G_H2  = gas_E["H2"]  + G_CORR_GAS["H2"]
G_NH3 = gas_E["NH3"] + G_CORR_GAS["NH3"]

def build_graphene_dac(m1, m2, n_boron=1):
    a_gr = 2.468
    a1 = np.array([a_gr, 0.0, 0.0])
    a2 = np.array([0.5 * a_gr, 0.5 * math.sqrt(3) * a_gr, 0.0])
    basis = [np.array([0.0, 0.0, 8.0]), (a1 + a2) / 3.0 + np.array([0.0, 0.0, 8.0])]
    nx, ny = 5, 5
    pos = [i * a1 + j * a2 + b for i in range(nx) for j in range(ny) for b in basis]
    cell = np.array([nx * a1, ny * a2, [0.0, 0.0, 16.0]])
    gr = Atoms("C" * len(pos), positions=pos, cell=cell, pbc=[True, True, True])
    center = 0.5 * (nx * a1 + ny * a2) + np.array([0.0, 0.0, 8.0])
    c0 = int(np.argmin(np.linalg.norm(gr.positions - center, axis=1)))
    d_c0 = np.linalg.norm(gr.positions - gr.positions[c0], axis=1)
    nns_c0 = np.argsort(d_c0)[1:4]
    c1 = nns_c0[0]
    d_c1 = np.linalg.norm(gr.positions - gr.positions[c1], axis=1)
    nns_c1 = [i for i in np.argsort(d_c1)[1:4] if i != c0]
    v01 = gr.positions[c1] - gr.positions[c0]
    c2 = min([i for i in nns_c0 if i != c1], key=lambda i: np.dot(gr.positions[i] - gr.positions[c0], v01))
    c3 = max(nns_c1, key=lambda i: np.dot(gr.positions[i] - gr.positions[c1], v01))
    remove_set = {c0, c1, c2, c3}
    edge_indices = [
        i for i in range(len(gr)) if i not in remove_set
        and min(np.linalg.norm(gr.positions[i] - gr.positions[r]) for r in remove_set) < 1.65
    ]
    p_m1 = 0.5 * (gr.positions[c0] + gr.positions[c2]) + np.array([0.0, 0.0, 0.15])
    p_m2 = 0.5 * (gr.positions[c1] + gr.positions[c3]) + np.array([0.0, 0.0, 0.15])
    mid_m = 0.5 * (p_m1 + p_m2)
    edge_sorted = sorted(edge_indices, key=lambda i: np.linalg.norm(gr.positions[i] - mid_m))
    symbols = list(gr.get_chemical_symbols())
    for k, ei in enumerate(edge_sorted):
        symbols[ei] = "B" if k < n_boron else "N"
    keep_idx = [i for i in range(len(gr)) if i not in remove_set]
    new_pos = [gr.positions[i] for i in keep_idx] + [p_m1, p_m2]
    new_sym = [symbols[i] for i in keep_idx] + [m1, m2]
    dac = Atoms(new_sym, positions=new_pos, cell=cell, pbc=[True, True, True])
    dac.set_constraint(FixAtoms(mask=np.linalg.norm(dac.positions[:, :2] - mid_m[:2], axis=1) > 4.8))
    b_idx = [i for i, s in enumerate(new_sym) if s == "B"]
    m1_idx, m2_idx = len(new_sym) - 2, len(new_sym) - 1
    return {
        "family": f"Gen-2 B{n_boron}N{6-n_boron}-Graphene DAC",
        "atoms": dac, "site_xy": mid_m[:2].copy(), "site_z": float(mid_m[2]),
        "bridge_vec": p_m2 - p_m1, "m_indices": (m1_idx, m2_idx),
        "spring_pair": (m1_idx, b_idx[0]) if b_idx else None,
    }

def build_nitride_trimer(m1, m2, m3, ba_doped=True):
    a = 5.30
    nx, ny, nz = 2, 2, 2
    syms, pos = [], []
    for ix in range(2 * nx):
        for iy in range(2 * ny):
            for iz in range(2 * nz):
                p = np.array([ix * 0.5 * a, iy * 0.5 * a, iz * 0.5 * a + 2.0])
                if (ix + iy + iz) % 2 == 0:
                    if ba_doped and iz == 2 * nz - 1 and (ix % 2 == 0 and iy % 2 == 0):
                        syms.append("Ba")
                    else:
                        syms.append("La")
                else:
                    syms.append("N")
                pos.append(p)
    cell = np.array([[nx * a, 0, 0], [0, ny * a, 0], [0, 0, 22.0]])
    vn_idx = next(
        idx for idx, (s, p) in enumerate(zip(syms, pos))
        if s == "N" and abs(p[2] - (3 * 0.5 * a + 2.0)) < 0.1 and abs(p[0] - a) < 0.2 and abs(p[1] - a) < 0.2
    )
    vn_pos = pos[vn_idx].copy()
    del syms[vn_idx]; del pos[vn_idx]
    p1 = vn_pos + np.array([-1.45, -1.10, 1.85])
    p2 = vn_pos + np.array([ 1.45, -1.10, 1.85])
    p3 = vn_pos + np.array([ 0.00,  1.25, 2.05])
    m1_idx = len(syms); syms.append(m1); pos.append(p1)
    m2_idx = len(syms); syms.append(m2); pos.append(p2)
    m3_idx = len(syms); syms.append(m3); pos.append(p3)
    slab = Atoms(syms, positions=pos, cell=cell, pbc=[True, True, True])
    slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < 2.0 + 0.6 * a))
    return {
        "family": "Gen-2 Interfacial Ablation/Variant",
        "atoms": slab, "site_xy": vn_pos[:2].copy(), "site_z": float(vn_pos[2] + 1.85),
        "bridge_vec": p2 - p1, "m_indices": (m1_idx, m2_idx), "spring_pair": (m1_idx, m3_idx),
    }

def add_adsorbate(clean_atoms, species, xy, z_top, bvec):
    a = clean_atoms.copy()
    u = np.array([bvec[0], bvec[1], 0.0])
    nrm = np.linalg.norm(u)
    u = u / nrm if nrm > 1e-3 else np.array([1.0, 0.0, 0.0])
    v = np.array([-u[1], u[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    base = np.array([xy[0], xy[1], z_top])
    if species == "N2_side":
        a += Atoms("N2", positions=[base + 1.85*z - 0.58*u, base + 1.85*z + 0.58*u])
    elif species == "N2_end":
        a += Atoms("N2", positions=[base + 1.90*z, base + 3.02*z])
    elif species == "NNH_side":
        p1, p2 = base + 1.82*z - 0.62*u, base + 1.82*z + 0.62*u
        a += Atoms("N2H", positions=[p1, p2, p2 + 0.60*u + 0.85*z])
    elif species == "NNH_end":
        p1, p2 = base + 1.85*z, base + 3.05*z
        a += Atoms("N2H", positions=[p1, p2, p2 + 0.90*u + 0.50*z])
    elif species == "NHNH":
        p1, p2 = base + 1.82*z - 0.65*u, base + 1.82*z + 0.65*u
        a += Atoms("N2H2", positions=[p1, p2, p1 - 0.45*u + 0.90*z, p2 + 0.45*u + 0.90*z])
    elif species == "NHNH2":
        p1, p2 = base + 1.82*z - 0.66*u, base + 1.86*z + 0.66*u
        a += Atoms("N2H3", positions=[p1, p2, p1 - 0.45*u + 0.90*z, p2 + 0.45*u + 0.65*z + 0.60*v, p2 + 0.45*u + 0.65*z - 0.60*v])
    elif species == "NH2NH2":
        p1, p2 = base + 1.90*z - 0.70*u, base + 1.90*z + 0.70*u
        a += Atoms("N2H4", positions=[
            p1, p2,
            p1 - 0.45*u + 0.65*z + 0.60*v, p1 - 0.45*u + 0.65*z - 0.60*v,
            p2 + 0.45*u + 0.65*z + 0.60*v, p2 + 0.45*u + 0.65*z - 0.60*v
        ])
    elif species == "NNH2":
        p1, p2 = base + 1.80*z, base + 3.08*z
        a += Atoms("N2H2", positions=[p1, p2, p2 + 0.85*u + 0.55*z, p2 - 0.85*u + 0.55*z])
    elif species == "N":
        a += Atoms("N", positions=[base + 1.72*z])
    elif species == "NH":
        p1 = base + 1.78*z
        a += Atoms("NH", positions=[p1, p1 + 1.02*z])
    elif species == "NH2":
        p1 = base + 1.88*z
        a += Atoms("NH2", positions=[p1, p1 + 0.82*u + 0.62*z, p1 - 0.82*u + 0.62*z])
    elif species == "NH3":
        p1 = base + 2.15*z
        for ang in [0, 2*math.pi/3, 4*math.pi/3]:
            a += Atoms("H", positions=[p1 + 0.94*(math.cos(ang)*u + math.sin(ang)*v) + 0.40*z])
        a += Atoms("N", positions=[p1])
    elif species == "H":
        a += Atoms("H", positions=[base + 1.60*z])
    return a

systems = {
    # Gen-2 B,N-Graphene DACs tuned rightward from VFe-BN5@Gr
    "VCo-BN5@Gr":       build_graphene_dac("V",  "Co", n_boron=1),
    "VNi-BN5@Gr":       build_graphene_dac("V",  "Ni", n_boron=1),
    "CrFe-BN5@Gr":      build_graphene_dac("Cr", "Fe", n_boron=1),
    "MnFe-BN5@Gr":      build_graphene_dac("Mn", "Fe", n_boron=1),
    "FeCo-BN5@Gr":      build_graphene_dac("Fe", "Co", n_boron=1),
    "VFe-B2N4@Gr":      build_graphene_dac("V",  "Fe", n_boron=2),
    # Gen-2 Ablations & Variants of Champion Fe2Co1@BaLaN-VN
    "Fe2Co1@LaN-VN":    build_nitride_trimer("Fe", "Fe", "Co", ba_doped=False),
    "Co3@BaLaN-VN":     build_nitride_trimer("Co", "Co", "Co", ba_doped=True),
    "Fe3@BaLaN-VN":     build_nitride_trimer("Fe", "Fe", "Fe", ba_doped=True),
    "Fe2Mo1@BaLaN-VN":  build_nitride_trimer("Fe", "Fe", "Mo", ba_doped=True),
}

results = {}
t_all = time.time()
for name, spec in systems.items():
    t0 = time.time()
    clean_rel, E_clean, _ = relax(spec["atoms"], fmax=0.04, steps=140)
    i1, i2 = spec["m_indices"]
    p1, p2 = clean_rel.positions[i1], clean_rel.positions[i2]
    xy = 0.5 * (p1[:2] + p2[:2])
    z_top = float(max(p1[2], p2[2]))
    bvec = p2 - p1
    n_clean = len(clean_rel)
    ads_E, ads_meta = {}, {}
    for sp in ["N2_side", "N2_end", "NNH_side", "NNH_end", "NHNH", "NHNH2", "NH2NH2", "NNH2", "N", "NH", "NH2", "NH3", "H"]:
        a_rel, e_a, f_a = relax(add_adsorbate(clean_rel, sp, xy, z_top, bvec), fmax=0.045, steps=110)
        ads_E[sp] = e_a
        meta = {"fmax": round(f_a, 4)}
        if sp in ("N2_side", "N2_end", "NNH_side", "NNH_end", "NHNH", "NHNH2", "NH2NH2", "NNH2"):
            meta["d_NN"] = round(float(a_rel.get_distance(n_clean, n_clean + 1, mic=True)), 4)
        if spec["spring_pair"] is not None:
            sa, sb = spec["spring_pair"]
            meta["d_spring"] = round(float(a_rel.get_distance(sa, sb, mic=True)), 4)
        ads_meta[sp] = meta
        if sp in ("N2_side", "NH2"):
            write(f"structures/{name.replace('@', '_')}_{sp}.xyz", a_rel)

    best_n2  = "N2_side"  if ads_E["N2_side"]  <= ads_E["N2_end"]  else "N2_end"
    best_nnh = "NNH_side" if ads_E["NNH_side"] <= ads_E["NNH_end"] else "NNH_end"
    d_NN_ads = ads_meta[best_n2]["d_NN"]
    dG_N2     = (ads_E[best_n2]   + G_CORR_ADS["N2"])     - (E_clean + G_N2)
    dG_NNH    = (ads_E[best_nnh]  + G_CORR_ADS["NNH"])    - (E_clean + G_N2 + 0.5*G_H2)
    dG_NHNH   = (ads_E["NHNH"]    + G_CORR_ADS["NHNH"])   - (E_clean + G_N2 + 1.0*G_H2)
    dG_NHNH2  = (ads_E["NHNH2"]   + G_CORR_ADS["NHNH2"])  - (E_clean + G_N2 + 1.5*G_H2)
    dG_NH2NH2 = (ads_E["NH2NH2"]  + G_CORR_ADS["NH2NH2"]) - (E_clean + G_N2 + 2.0*G_H2)
    dG_NNH2   = (ads_E["NNH2"]    + G_CORR_ADS["NNH2"])   - (E_clean + G_N2 + 1.0*G_H2)
    G4_N      = (ads_E["N"]   + G_CORR_ADS["N"]   + G_NH3) - (E_clean + G_N2 + 1.5*G_H2)
    G5_NH     = (ads_E["NH"]  + G_CORR_ADS["NH"]  + G_NH3) - (E_clean + G_N2 + 2.0*G_H2)
    G6_NH2    = (ads_E["NH2"] + G_CORR_ADS["NH2"] + G_NH3) - (E_clean + G_N2 + 2.5*G_H2)
    G7_NH3    = (ads_E["NH3"] + G_CORR_ADS["NH3"] + G_NH3) - (E_clean + G_N2 + 3.0*G_H2)
    G8_end    = -0.340
    dG_NH2_ref = (ads_E["NH2"] + G_CORR_ADS["NH2"] + 0.5*G_H2) - (E_clean + G_NH3)
    dG_N_ref   = (ads_E["N"] + G_CORR_ADS["N"]) - (E_clean + 0.5*G_N2)
    dG_H       = (ads_E["H"] + G_CORR_ADS["H"]) - (E_clean + 0.5*G_H2)

    G_start = min(0.0, dG_N2)
    distal_steps = {
        "N2->NNH": dG_NNH - G_start, "NNH->NNH2": dG_NNH2 - dG_NNH, "NNH2->N": G4_N - dG_NNH2,
        "N->NH": G5_NH - G4_N, "NH->NH2": G6_NH2 - G5_NH, "NH2->NH3g": G8_end - G6_NH2,
    }
    alt_steps = {
        "N2->NNH": dG_NNH - G_start, "NNH->NHNH": dG_NHNH - dG_NNH, "NHNH->NHNH2": dG_NHNH2 - dG_NHNH,
        "NHNH2->NH2NH2": dG_NH2NH2 - dG_NHNH2, "NH2NH2->NH2": G6_NH2 - dG_NH2NH2, "NH2->NH3g": G8_end - G6_NH2,
    }
    pds_d = max(distal_steps, key=lambda k: distal_steps[k]); U_d = -distal_steps[pds_d]
    pds_a = max(alt_steps,    key=lambda k: alt_steps[k]);    U_a = -alt_steps[pds_a]
    best_path, U_best, pds_best = ("Alternating", U_a, pds_a) if U_a > U_d else ("Distal", U_d, pds_d)
    scaling_C = dG_NNH - dG_NH2_ref
    sb = None
    if spec["spring_pair"] is not None:
        sb = {"N2": ads_meta[best_n2]["d_spring"], "NH2": ads_meta["NH2"]["d_spring"]}

    results[name] = {
        "family": spec["family"], "best_N2_mode": best_n2, "d_NN_ads": round(d_NN_ads, 4),
        "dG_N2": round(dG_N2, 3), "dG_NNH": round(dG_NNH, 3), "dG_NHNH": round(dG_NHNH, 3),
        "dG_NHNH2": round(dG_NHNH2, 3), "dG_NH2NH2": round(dG_NH2NH2, 3), "dG_NNH2": round(dG_NNH2, 3),
        "G4_N": round(G4_N, 3), "G5_NH": round(G5_NH, 3), "G6_NH2": round(G6_NH2, 3), "G7_NH3": round(G7_NH3, 3),
        "dG_NH2_ref": round(dG_NH2_ref, 3), "dG_dissoc_2N": round(2*dG_N_ref, 3), "dG_H": round(dG_H, 3),
        "HER_selectivity_N2_vs_H": round(dG_N2 - dG_H, 3), "scaling_offset_C": round(scaling_C, 3),
        "best_path": best_path, "U_L_best": round(U_best, 3), "PDS_best": pds_best,
        "distal_steps": {k: round(v, 3) for k, v in distal_steps.items()},
        "alt_steps": {k: round(v, 3) for k, v in alt_steps.items()}, "spring_breath": sb,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("gen2_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    sb_s = f" | spr={sb['N2']}->{sb['NH2']}A" if sb else ""
    print(
        f"  {name:16s} | dNN={d_NN_ads:.3f}A ({best_n2:7s}) | dG_N2={dG_N2:+.2f} | "
        f"NNH={dG_NNH:+.2f} | NH2*={dG_NH2_ref:+.2f} | C={scaling_C:+.2f} | "
        f"U_L={U_best:+.2f}V [{best_path[:4]}:{pds_best:13s}] | dG_H={dG_H:+.2f}{sb_s} [{time.time()-t0:.1f}s]"
    )

print(f"\nGen-2 completed 10 systems in {time.time()-t_all:.1f}s! Saved gen2_results.json")
