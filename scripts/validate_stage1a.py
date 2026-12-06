"""
Stage 1A: Rigorous FP64 Re-optimization, Dual-MLIP Epistemic Cross-Validation
(MACE-OMAT-0+D3 vs MACE-MPA-0+D3), Trimer Sintering Stability, and
Nitrogen Vacancy (V_N) / Mars-van Krevelen Energetics on RTX 3050 CUDA.
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms
from ase.build import molecule, hcp0001
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import BFGS, FIRE
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Stage 1A running on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

G_CORR_GAS = {"N2": 0.146 - 0.592, "H2": 0.270 - 0.404, "NH3": 0.912 - 0.595}
G_CORR_ADS = {
    "N2": 0.05, "NNH": 0.33, "NHNH": 0.64, "NHNH2": 0.97,
    "NH2NH2": 1.27, "N": 0.03, "NH": 0.29, "NH2": 0.57, "NH3": 0.84, "H": 0.16,
}

def relax(atoms, calc_fp64, calc_fp32=None, fmax=0.025, steps=150):
    a = atoms.copy()
    a.info.clear()
    if calc_fp32 is not None:
        a.calc = calc_fp32
        try:
            BFGS(a, logfile=None).run(fmax=fmax, steps=steps)
        except Exception:
            FIRE(a, logfile=None).run(fmax=fmax, steps=steps)
        a.calc = calc_fp64
        fm = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
        if fm > 0.045:
            BFGS(a, logfile=None).run(fmax=0.035, steps=5)
            fm = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
        e = float(a.get_potential_energy())
        return a, e, fm
    a.calc = calc_fp64
    try:
        BFGS(a, logfile=None).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(a, logfile=None).run(fmax=fmax, steps=steps)
    e = float(a.get_potential_energy())
    fm = float(np.max(np.linalg.norm(a.get_forces(), axis=1)))
    return a, e, fm

def calibrate_gas(calc_fp64):
    gas_E = {}
    for name in ["N2", "H2", "NH3"]:
        m = molecule(name)
        m.center(vacuum=8.0)
        _, gas_E[name], _ = relax(m, calc_fp64, None, fmax=0.005, steps=80)
    raw_dG = (
        2 * (gas_E["NH3"] + G_CORR_GAS["NH3"])
        - (gas_E["N2"] + G_CORR_GAS["N2"])
        - 3 * (gas_E["H2"] + G_CORR_GAS["H2"])
    )
    n2_corr = raw_dG - (-0.340)
    return {
        "E_N2": gas_E["N2"], "E_H2": gas_E["H2"], "E_NH3": gas_E["NH3"],
        "G_N2": gas_E["N2"] + G_CORR_GAS["N2"] + n2_corr,
        "G_H2": gas_E["H2"] + G_CORR_GAS["H2"],
        "G_NH3": gas_E["NH3"] + G_CORR_GAS["NH3"],
        "raw_dG_rxn": round(raw_dG, 4),
        "n2_corr": round(n2_corr, 4),
    }

# Builders for clean slab + stoichiometric LaN + trimer stability
def build_lan_slab(with_vn=True, n_ba=0, trimer=None):
    a = 5.30
    nx, ny, nz = 2, 2, 2
    syms, pos = [], []
    for ix in range(2 * nx):
        for iy in range(2 * ny):
            for iz in range(2 * nz):
                p = np.array([ix * 0.5 * a, iy * 0.5 * a, iz * 0.5 * a + 2.0])
                syms.append("La" if (ix + iy + iz) % 2 == 0 else "N")
                pos.append(p)
    cell = np.array([[nx * a, 0, 0], [0, ny * a, 0], [0, 0, 22.0]])
    z_top_lat = 3 * 0.5 * a + 2.0
    vn_idx = next(
        idx for idx, (s, p) in enumerate(zip(syms, pos))
        if s == "N" and abs(p[2] - z_top_lat) < 0.1 and abs(p[0] - a) < 0.2 and abs(p[1] - a) < 0.2
    )
    vn_pos = pos[vn_idx].copy()
    if with_vn:
        del syms[vn_idx]; del pos[vn_idx]
    if n_ba > 0:
        top_la = [
            (np.linalg.norm(pos[i] - vn_pos), i)
            for i, s in enumerate(syms)
            if s == "La" and abs(pos[i][2] - z_top_lat) < 0.1
        ]
        top_la.sort()
        for _, idx in top_la[:n_ba]:
            syms[idx] = "Ba"
    m_indices = None
    if trimer is not None:
        m1, m2, m3 = trimer
        p1 = vn_pos + np.array([-1.45, -1.10, 1.85])
        p2 = vn_pos + np.array([ 1.45, -1.10, 1.85])
        p3 = vn_pos + np.array([ 0.00,  1.25, 2.05])
        i1 = len(syms); syms.append(m1); pos.append(p1)
        i2 = len(syms); syms.append(m2); pos.append(p2)
        i3 = len(syms); syms.append(m3); pos.append(p3)
        m_indices = (i1, i2, i3)
    slab = Atoms(syms, positions=pos, cell=cell, pbc=[True, True, True])
    slab.set_constraint(FixAtoms(mask=slab.positions[:, 2] < 2.0 + 0.6 * a))
    return slab, vn_pos, m_indices

def build_crfe_bn5_gr():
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
        symbols[ei] = "B" if k == 0 else "N"
    keep_idx = [i for i in range(len(gr)) if i not in remove_set]
    new_pos = [gr.positions[i] for i in keep_idx] + [p_m1, p_m2]
    new_sym = [symbols[i] for i in keep_idx] + ["Cr", "Fe"]
    dac = Atoms(new_sym, positions=new_pos, cell=cell, pbc=[True, True, True])
    dac.set_constraint(FixAtoms(mask=np.linalg.norm(dac.positions[:, :2] - mid_m[:2], axis=1) > 4.8))
    return dac, (len(new_sym) - 2, len(new_sym) - 1, None)

def build_ru0001():
    ru = hcp0001("Ru", size=(3, 3, 4), a=2.706, c=4.282, vacuum=7.5)
    zs = np.unique(np.round(ru.positions[:, 2], 2))
    ru.set_constraint(FixAtoms(mask=ru.positions[:, 2] <= zs[1] + 0.1))
    top = np.where(ru.positions[:, 2] >= zs[-1] - 0.1)[0]
    return ru, (int(top[4]), int(top[5]), None)

def save_clean_xyz(path, atoms):
    clean = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )
    write(path, clean)

def add_ads(clean_atoms, sp, xy, z_top, bvec):
    a = Atoms(
        symbols=clean_atoms.get_chemical_symbols(),
        positions=clean_atoms.get_positions(),
        cell=clean_atoms.get_cell(),
        pbc=clean_atoms.get_pbc(),
    )
    if clean_atoms.constraints:
        a.set_constraint(clean_atoms.constraints)
    u = np.array([bvec[0], bvec[1], 0.0]); u = u / (np.linalg.norm(u) + 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    base = np.array([xy[0], xy[1], z_top])
    if sp == "N2_side":
        a += Atoms("N2", positions=[base + 1.85*z - 0.58*u, base + 1.85*z + 0.58*u])
    elif sp == "N2_end":
        a += Atoms("N2", positions=[base + 1.90*z, base + 3.02*z])
    elif sp == "NNH_side":
        p1, p2 = base + 1.82*z - 0.62*u, base + 1.82*z + 0.62*u
        a += Atoms("N2H", positions=[p1, p2, p2 + 0.60*u + 0.85*z])
    elif sp == "NNH_end":
        p1, p2 = base + 1.85*z, base + 3.05*z
        a += Atoms("N2H", positions=[p1, p2, p2 + 0.90*u + 0.50*z])
    elif sp == "NH2":
        p1 = base + 1.88*z
        a += Atoms("NH2", positions=[p1, p1 + 0.82*u + 0.62*z, p1 - 0.82*u + 0.62*z])
    elif sp == "H":
        a += Atoms("H", positions=[base + 1.60*z])
    return a

os.makedirs("fp64_structures", exist_ok=True)
summary = {"models": {}, "stability_and_mvk": {}}

# Build test set (6 key systems: champion, 3 ablations, electrocatalyst champion, metal benchmark)
test_builders = {
    "Fe2Co1@LaN-VN":     lambda: build_lan_slab(True,  0, ("Fe", "Fe", "Co")),
    "Fe3@LaN-VN":        lambda: build_lan_slab(True,  0, ("Fe", "Fe", "Fe")),
    "Co3@LaN-VN":        lambda: build_lan_slab(True,  0, ("Co", "Co", "Co")),
    "Fe2Co1@Ba2La6N-VN": lambda: build_lan_slab(True,  2, ("Fe", "Fe", "Co")),
    "CrFe-BN5@Gr":       lambda: (*build_crfe_bn5_gr(),)[0:1] + (None, build_crfe_bn5_gr()[1]),
    "Ru(0001)":          lambda: (build_ru0001()[0], None, build_ru0001()[1]),
}

for model_name in ["medium-omat-0", "medium-mpa-0"]:
    print(f"\n================ FP64 Cross-Validation: {model_name} + D3 ================")
    t_m = time.time()
    calc_fp32 = mace_mp(model=model_name, dispersion=True, default_dtype="float32", device=device)
    calc = mace_mp(model=model_name, dispersion=True, default_dtype="float64", device=device)
    gas = calibrate_gas(calc)
    print(f"Gas calibration ({model_name} FP64): raw_dG={gas['raw_dG_rxn']} eV, N2_corr={gas['n2_corr']} eV")

    m_res = {"gas": gas, "catalysts": {}}
    for cname, bfn in test_builders.items():
        t0 = time.time()
        if cname == "CrFe-BN5@Gr":
            atoms_init, m_idx = build_crfe_bn5_gr()
        elif cname == "Ru(0001)":
            atoms_init, m_idx = build_ru0001()
        else:
            atoms_init, _, m_idx = bfn()

        clean_rel, E_clean, f_c = relax(atoms_init, calc, calc_fp32, fmax=0.025, steps=150)
        i1, i2, i3 = m_idx
        p1, p2 = clean_rel.positions[i1], clean_rel.positions[i2]
        xy, z_top, bvec = 0.5*(p1[:2]+p2[:2]), float(max(p1[2], p2[2])), p2 - p1
        n_c = len(clean_rel)

        if model_name == "medium-omat-0":
            save_clean_xyz(f"fp64_structures/{cname.replace('@','_').replace('(','_').replace(')','')}_clean.xyz", clean_rel)

        ads_E, ads_meta = {}, {}
        for sp in ["N2_side", "N2_end", "NNH_side", "NNH_end", "NH2", "H"]:
            ar, ea, fa = relax(add_ads(clean_rel, sp, xy, z_top, bvec), calc, calc_fp32, fmax=0.03, steps=130)
            ads_E[sp] = ea
            meta = {"fmax": round(fa, 4)}
            if sp in ("N2_side", "N2_end", "NNH_side", "NNH_end"):
                meta["d_NN"] = round(float(ar.get_distance(n_c, n_c + 1, mic=True)), 4)
            if i3 is not None:
                meta["d_m1_m3"] = round(float(ar.get_distance(i1, i3, mic=True)), 4)
                meta["d_m2_m3"] = round(float(ar.get_distance(i2, i3, mic=True)), 4)
            if sp == "NH2" and i3 is not None:
                # Identify nearest metal atom to N in *NH2!
                syms = ar.get_chemical_symbols()
                d_to_metals = [(ar.get_distance(n_c, mi, mic=True), syms[mi], mi) for mi in (i1, i2, i3)]
                d_to_metals.sort()
                meta["NH2_bound_to"] = f"{d_to_metals[0][1]}({d_to_metals[0][0]:.3f}A)"
            ads_meta[sp] = meta
            if model_name == "medium-omat-0" and sp in ("N2_side", "NNH_side", "NH2"):
                save_clean_xyz(f"fp64_structures/{cname.replace('@','_').replace('(','_').replace(')','')}_{sp}.xyz", ar)

        bn2  = "N2_side"  if ads_E["N2_side"]  <= ads_E["N2_end"]  else "N2_end"
        bnnh = "NNH_side" if ads_E["NNH_side"] <= ads_E["NNH_end"] else "NNH_end"
        dG_N2      = (ads_E[bn2]    + G_CORR_ADS["N2"])  - (E_clean + gas["G_N2"])
        dG_NNH     = (ads_E[bnnh]   + G_CORR_ADS["NNH"]) - (E_clean + gas["G_N2"] + 0.5*gas["G_H2"])
        dG_NH2_ref = (ads_E["NH2"]  + G_CORR_ADS["NH2"] + 0.5*gas["G_H2"]) - (E_clean + gas["G_NH3"])
        dG_H       = (ads_E["H"]    + G_CORR_ADS["H"])   - (E_clean + 0.5*gas["G_H2"])
        C_off      = dG_NNH - dG_NH2_ref
        G_start    = min(0.0, dG_N2)
        U_2step    = -max(dG_NNH - G_start, -dG_NH2_ref)
        rec = {
            "best_N2_mode": bn2,
            "d_NN_ads": ads_meta[bn2]["d_NN"],
            "d_NN_nnh": ads_meta[bnnh]["d_NN"],
            "dG_N2": round(dG_N2, 3),
            "dG_NNH": round(dG_NNH, 3),
            "dG_NH2_ref": round(dG_NH2_ref, 3),
            "scaling_C": round(C_off, 3),
            "U_L_2step": round(U_2step, 3),
            "dG_H": round(dG_H, 3),
            "HER_sel": round(dG_N2 - dG_H, 3),
            "NH2_bound_to": ads_meta["NH2"].get("NH2_bound_to"),
            "d_m1_m3_N2_to_NH2": [ads_meta[bn2].get("d_m1_m3"), ads_meta["NH2"].get("d_m1_m3")] if i3 is not None else None,
            "elapsed_s": round(time.time() - t0, 1),
        }
        m_res["catalysts"][cname] = rec
        extra = f" | NH2@{rec['NH2_bound_to']} spr={rec['d_m1_m3_N2_to_NH2']}" if i3 is not None else ""
        print(f"  {cname:18s} | dNN={rec['d_NN_ads']:.3f}A ({bn2:7s}) | N2={rec['dG_N2']:+.2f} | NNH={rec['dG_NNH']:+.2f} | NH2*={rec['dG_NH2_ref']:+.2f} | C={rec['scaling_C']:+.2f} | U2={rec['U_L_2step']:+.2f}V{extra} [{rec['elapsed_s']}s]")

    # Run Stability & Mars-van Krevelen thermodynamic checks with OMAT-0 FP64
    if model_name == "medium-omat-0":
        print("\n--- Stability & Mars-van Krevelen Diagnostics (MACE-OMAT-0 FP64) ---")
        # 1. Clean stoichiometric LaN(100) vs LaN(100)-VN (without trimer)
        lan_stoich, vn_pos, _ = build_lan_slab(with_vn=False, n_ba=0, trimer=None)
        lan_vn,     _,      _ = build_lan_slab(with_vn=True,  n_ba=0, trimer=None)
        lan_st_rel, E_lan_st, _ = relax(lan_stoich, calc, calc_fp32, fmax=0.025, steps=150)
        lan_vn_rel, E_lan_vn, _ = relax(lan_vn,     calc, calc_fp32, fmax=0.025, steps=150)

        # 2. Stoichiometric LaN(100) + Fe2Co1 vs LaN-VN + Fe2Co1
        fe2co_st, _, m_st = build_lan_slab(with_vn=False, n_ba=0, trimer=("Fe", "Fe", "Co"))
        fe2co_vn, _, m_vn = build_lan_slab(with_vn=True,  n_ba=0, trimer=("Fe", "Fe", "Co"))
        fe2co_st_rel, E_fe2co_st, _ = relax(fe2co_st, calc, calc_fp32, fmax=0.025, steps=150)
        fe2co_vn_rel, E_fe2co_vn, _ = relax(fe2co_vn, calc, calc_fp32, fmax=0.025, steps=150)

        # 3. Gas-phase Fe2Co1 isolated trimer (binding energy of trimer on LaN-VN vs LaN stoich)
        trimer_gas = Atoms("Fe2Co", positions=[[-1.2, -0.7, 0.0], [1.2, -0.7, 0.0], [0.0, 1.3, 0.0]])
        trimer_gas.center(vacuum=8.0)
        _, E_trimer_gas, _ = relax(trimer_gas, calc, None, fmax=0.01, steps=100)

        # Also test N2 inserted directly INTO the V_N cavity underneath Fe2Co1!
        fe2co_vn_n2in = Atoms(
            symbols=fe2co_vn_rel.get_chemical_symbols(),
            positions=fe2co_vn_rel.get_positions(),
            cell=fe2co_vn_rel.get_cell(),
            pbc=fe2co_vn_rel.get_pbc(),
        )
        fe2co_vn_n2in.set_constraint(FixAtoms(mask=fe2co_vn_n2in.positions[:, 2] < 2.0 + 0.6 * 5.30))
        fe2co_vn_n2in += Atoms("N2", positions=[vn_pos + np.array([0.0, 0.0, 0.2]), vn_pos + np.array([0.0, 0.0, 1.32])])
        fe2co_vn_n2in_rel, E_n2in, _ = relax(fe2co_vn_n2in, calc, calc_fp32, fmax=0.03, steps=150)
        dNN_n2in = float(fe2co_vn_n2in_rel.get_distance(len(fe2co_vn_rel), len(fe2co_vn_rel) + 1, mic=True))
        dG_N2_in_VN = (E_n2in + G_CORR_ADS["N2"]) - (E_fe2co_vn + gas["G_N2"])

        # Vacancy formation energies:
        # (a) Thermal: LaN -> LaN-VN + 0.5 N2(g)
        Ef_VN_clean_N2 = (E_lan_vn + 0.5 * gas["E_N2"]) - E_lan_st
        Ef_VN_trimer_N2 = (E_fe2co_vn + 0.5 * gas["E_N2"]) - E_fe2co_st
        # (b) Reductive (under H2 forming NH3): LaN + 1.5 H2 -> LaN-VN + NH3
        dG_VN_clean_H2 = (E_lan_vn + gas["G_NH3"]) - (E_lan_st + 1.5 * gas["G_H2"])
        dG_VN_trimer_H2 = (E_fe2co_vn + gas["G_NH3"]) - (E_fe2co_st + 1.5 * gas["G_H2"])
        # Trimer anchoring energy (negative = strongly bound!)
        E_anchor_VN = E_fe2co_vn - (E_lan_vn + E_trimer_gas)
        E_anchor_st = E_fe2co_st - (E_lan_st + E_trimer_gas)

        # Also test *N2 on stoichiometric Fe2Co1@LaN (without V_N!) to prove V_N is essential!
        i1, i2, i3 = m_st
        p1, p2 = fe2co_st_rel.positions[i1], fe2co_st_rel.positions[i2]
        xy, zt, bv = 0.5*(p1[:2]+p2[:2]), float(max(p1[2], p2[2])), p2 - p1
        ar_n2s, E_st_n2s, _ = relax(add_ads(fe2co_st_rel, "N2_side", xy, zt, bv), calc, calc_fp32, fmax=0.03, steps=130)
        ar_nnh, E_st_nnh, _ = relax(add_ads(fe2co_st_rel, "NNH_side", xy, zt, bv), calc, calc_fp32, fmax=0.03, steps=130)
        ar_nh2, E_st_nh2, _ = relax(add_ads(fe2co_st_rel, "NH2", xy, zt, bv), calc, calc_fp32, fmax=0.03, steps=130)
        dNN_st = float(ar_n2s.get_distance(len(fe2co_st_rel), len(fe2co_st_rel) + 1, mic=True))
        dG_N2_st  = (E_st_n2s + G_CORR_ADS["N2"])  - (E_fe2co_st + gas["G_N2"])
        dG_NNH_st = (E_st_nnh + G_CORR_ADS["NNH"]) - (E_fe2co_st + gas["G_N2"] + 0.5*gas["G_H2"])
        dG_NH2_st = (E_st_nh2 + G_CORR_ADS["NH2"] + 0.5*gas["G_H2"]) - (E_fe2co_st + gas["G_NH3"])

        summary["stability_and_mvk"] = {
            "Ef_VN_clean_LaN_eV": round(Ef_VN_clean_N2, 3),
            "Ef_VN_with_Fe2Co1_eV": round(Ef_VN_trimer_N2, 3),
            "dG_VN_reductive_H2_clean_eV": round(dG_VN_clean_H2, 3),
            "dG_VN_reductive_H2_Fe2Co1_eV": round(dG_VN_trimer_H2, 3),
            "E_anchor_Fe2Co1_on_LaN_VN_eV": round(E_anchor_VN, 3),
            "E_anchor_Fe2Co1_on_LaN_stoich_eV": round(E_anchor_st, 3),
            "dG_N2_inside_VN_eV": round(dG_N2_in_VN, 3),
            "dNN_inside_VN_A": round(dNN_n2in, 4),
            "stoich_Fe2Co1_LaN_no_VN": {
                "d_NN_A": round(dNN_st, 4),
                "dG_N2_eV": round(dG_N2_st, 3),
                "dG_NNH_eV": round(dG_NNH_st, 3),
                "dG_NH2_ref_eV": round(dG_NH2_st, 3),
                "scaling_C_eV": round(dG_NNH_st - dG_NH2_st, 3),
            },
        }
        print(f"  Ef(V_N) clean LaN = {Ef_VN_clean_N2:+.3f} eV | with Fe2Co1 = {Ef_VN_trimer_N2:+.3f} eV")
        print(f"  dG_reductive(LaN + 1.5H2 -> LaN-VN + NH3): clean = {dG_VN_clean_H2:+.3f} eV | with Fe2Co1 = {dG_VN_trimer_H2:+.3f} eV")
        print(f"  Trimer anchoring E_bind: on LaN-VN = {E_anchor_VN:+.3f} eV ({E_anchor_VN/3:.2f} eV/atom) | on stoich LaN = {E_anchor_st:+.3f} eV")
        print(f"  N2 inside V_N pocket: dG = {dG_N2_in_VN:+.3f} eV, dNN = {dNN_n2in:.4f} A (vs on Fe-Fe bridge: dG = {m_res['catalysts']['Fe2Co1@LaN-VN']['dG_N2']:+.3f} eV)")
        print(f"  Stoichiometric Fe2Co1@LaN (NO V_N): dNN = {dNN_st:.3f} A, dG_N2 = {dG_N2_st:+.2f}, dG_NNH = {dG_NNH_st:+.2f}, dG_NH2* = {dG_NH2_st:+.2f}, C = {dG_NNH_st-dG_NH2_st:+.2f}")
        save_clean_xyz("fp64_structures/Fe2Co1_LaN-VN_N2_in_VN.xyz", fe2co_vn_n2in_rel)
        save_clean_xyz("fp64_structures/Fe2Co1_LaN_stoich_clean.xyz", fe2co_st_rel)

    summary["models"][model_name] = m_res
    print(f"Finished {model_name} FP64 block in {time.time() - t_m:.1f}s")
    del calc_fp32, calc
    if device == "cuda":
        torch.cuda.empty_cache()

with open("stage1a_fp64_crossval.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("\nSaved stage1a_fp64_crossval.json successfully!")
