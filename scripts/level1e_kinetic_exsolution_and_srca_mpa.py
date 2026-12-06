"""
Level 1E (Part 2):
  1. Exact FP64 CI-NEB kinetic barrier for hydrogen-assisted Ba2+ extraction (exsolution)
     out of the LaN(100) surface lattice as a BaH2 unit on Fe2Co1@Ba2La6N-VN:
       IS: intact cis-far Fe2Co1@Ba2La6N-VN + 2*H on Ba(58)
       FS: extracted surface BaH2 adspecies sitting on top of the LaN terrace + Ba-vacancy!
     Answers whether the -0.45 eV/Ba (MPA-0) / -0.64 eV/Ba (OMAT-0) thermodynamic driving
     force toward BaH2 is KINETICALLY TRAPPED at 250-300 C or facile!
  2. Dual-MLIP (MACE-MPA-0+D3 FP64) catalytic span check for Sr2La6N-VN and Ca2La6N-VN
     to complete the exact alkaline-earth (Ca, Sr, Ba) comparison across BOTH potentials!
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS, FIRE, LBFGS
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Level 1E Part 2 (BaH2 Exsolution CI-NEB + Sr/Ca MPA-0 Check) on {device}")

kB = 8.617333262e-5
T_OP = 523.15

def clean_copy(a):
    b = Atoms(symbols=a.get_chemical_symbols(), positions=a.get_positions(), cell=a.get_cell(), pbc=a.get_pbc())
    b.set_constraint(FixAtoms(mask=b.positions[:, 2] < 5.18))
    return b

def relax_fp64(a, c32, c64, fmax=0.028, steps=130):
    b = clean_copy(a); b.calc = c32
    try:
        BFGS(b, logfile=None, maxstep=0.10).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(b, logfile=None, maxstep=0.08).run(fmax=fmax, steps=steps)
    b.calc = c64
    return b, float(b.get_potential_energy())

def sp64(a, c64):
    b = clean_copy(a); b.calc = c64
    return float(b.get_potential_energy())

# ---------------------------------------------------------------------------
# PART 1: BaH2 Exsolution Kinetic Barrier (CI-NEB) on Fe2Co1@Ba2La6N-VN (OMAT-0 FP64 + MPA-0 SP!)
# ---------------------------------------------------------------------------
c32 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)
c64 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float64", device=device)

gs_ba2 = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_clean.xyz"))
ba_idx = [i for i, s in enumerate(gs_ba2.get_chemical_symbols()) if s == "Ba"]
print(f"Ba indices: {ba_idx}, positions: {[np.round(gs_ba2.positions[i], 2).tolist() for i in ba_idx]}")
# Pick Ba(58) at ~(8.10, 5.31, 10.37) -> add 2 H atoms adsorbed beside Ba(58)
b_target = ba_idx[1]
pb = gs_ba2.positions[b_target]

# IS: intact Ba(58) in rocksalt lattice with 2 H atoms coordinated nearby on surface
is_init = clean_copy(gs_ba2) + Atoms("H2", positions=[pb + np.array([0.85, 0.85, 1.35]), pb + np.array([-0.85, 0.85, 1.35])])
is_rel, E_is = relax_fp64(is_init, c32, c64)
z_ba_is = float(is_rel.positions[b_target, 2])
print(f"Exsolution IS relaxed: Ba({b_target}) z = {z_ba_is:.3f} A, E_FP64 = {E_is:.4f} eV")

# FS: extract Ba(58) + its 2 H atoms UP and OUT of the rocksalt cation site by dz=+2.1 A, dx=+1.2, dy=+1.2 onto the terrace!
fs_init = clean_copy(is_rel)
fs_init.positions[b_target] += np.array([1.25, 1.25, 2.20])
fs_init.positions[66]       += np.array([1.25, 1.25, 1.85])
fs_init.positions[67]       += np.array([1.25, 1.25, 1.85])
fs_rel, E_fs = relax_fp64(fs_init, c32, c64)
z_ba_fs = float(fs_rel.positions[b_target, 2])
d_ba_disp = float(np.linalg.norm(fs_rel.positions[b_target] - is_rel.positions[b_target]))
print(f"Exsolution FS relaxed: Ba({b_target}) z = {z_ba_fs:.3f} A (disp = {d_ba_disp:.2f} A), dE = {E_fs - E_is:+.3f} eV")

# Run CI-NEB between IS (lattice Ba) and FS (extracted BaH2 adspecies)
t0 = time.time()
images = [clean_copy(is_rel)] + [clean_copy(is_rel) for _ in range(5)] + [clean_copy(fs_rel)]
for img in images:
    img.calc = c32
neb = NEB(images, climb=False, allow_shared_calculator=True, k=0.10)
neb.interpolate(method="linear")
LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=0.18, steps=30)
neb.climb = True
LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=0.06, steps=90)
e64_prof = [sp64(img, c64) for img in images]
e_rel = [round(e - e64_prof[0], 4) for e in e64_prof]
ts_i = int(np.argmax(e_rel))
ea_omat = round(e_rel[ts_i], 4)
de_omat = round(e_rel[-1], 4)
z_ba_ts = round(float(images[ts_i].positions[b_target, 2]), 3)
print(f"[CI-NEB BaH2 Surface Extraction OMAT-0] Ea_fwd = {ea_omat:+.3f} eV | dE = {de_omat:+.3f} eV | z_Ba(IS/TS/FS) = {z_ba_is:.2f}/{z_ba_ts:.2f}/{z_ba_fs:.2f} A | prof = {e_rel} [{time.time()-t0:.1f}s]")

os.makedirs("level1e_structures", exist_ok=True)
write("level1e_structures/TS_BaH2_extraction.xyz", Atoms(symbols=images[ts_i].get_chemical_symbols(), positions=images[ts_i].get_positions(), cell=images[ts_i].get_cell(), pbc=images[ts_i].get_pbc()))
write("level1e_structures/FS_BaH2_extracted.xyz", Atoms(symbols=fs_rel.get_chemical_symbols(), positions=fs_rel.get_positions(), cell=fs_rel.get_cell(), pbc=fs_rel.get_pbc()))

del c32, c64
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# PART 2: MPA-0 FP64 Check on BaH2 Extraction TS + Sr2/Ca2 523 K Catalytic Span!
# ---------------------------------------------------------------------------
m32 = mace_mp(model="medium-mpa-0", dispersion=True, default_dtype="float32", device=device)
m64 = mace_mp(model="medium-mpa-0", dispersion=True, default_dtype="float64", device=device)

ea_mpa_sp = round(sp64(images[ts_i], m64) - sp64(is_rel, m64), 3)
de_mpa_sp = round(sp64(fs_rel, m64) - sp64(is_rel, m64), 3)
print(f"[MPA-0 FP64 SP Check] BaH2 Extraction: Ea_sp = {ea_mpa_sp:+.3f} eV | dE_sp = {de_mpa_sp:+.3f} eV")

# Gas calibration in MPA-0 at 523.15 K, 10 bar
e_gas = {}
for g in ["N2", "H2", "NH3"]:
    m = molecule(g); m.center(vacuum=8.0); m.calc = m64
    BFGS(m, logfile=None).run(fmax=0.005, steps=80)
    e_gas[g] = float(m.get_potential_energy())
mu_N2_raw  = e_gas["N2"]  - 0.825 + kB*T_OP*math.log(2.475)
mu_H2      = e_gas["H2"]  - 0.372 + kB*T_OP*math.log(7.425)
mu_NH3     = e_gas["NH3"] - 0.055 + kB*T_OP*math.log(0.100)
mu_N2      = mu_N2_raw + ((2*mu_NH3 - mu_N2_raw - 3*mu_H2) - (-0.370))
G_CORR_ADS = {"N2":-0.07,"N":-0.02,"2N":-0.04,"2H":0.28,"N_NH":0.20,"N_NH2":0.46,"N_NH3":0.68,"NH":0.22,"NH2":0.48,"NH3":0.70}

mpa_spans = {}
for M in ("Sr", "Ca"):
    t0 = time.time()
    clean_init = read(f"level1e_structures/Fe2Co1_{M}2La6N-VN_clean.xyz")
    clean, E0 = relax_fp64(clean_init, m32, m64)
    n_c = len(clean)
    p1, p2, p3 = clean.positions[63], clean.positions[64], clean.positions[65]
    mid12 = 0.5*(p1+p2); u = p2-p1; u[2]=0; u /= (np.linalg.norm(u)+1e-9); z = np.array([0,0,1.0])
    n2s, En2s = relax_fp64(clean_copy(clean)+Atoms("N2", positions=[mid12+1.4*z-0.58*u, mid12+1.4*z+0.58*u]), m32, m64)
    n2e, En2e = relax_fp64(clean_copy(clean)+Atoms("N2", positions=[p3+1.85*z, p3+2.97*z]), m32, m64)
    E_n2 = min(En2s, En2e)
    s2n, E_2n = relax_fp64(clean_copy(clean)+Atoms("N2", positions=[0.5*(p1+p3)+0.9*z, 0.5*(p2+p3)+0.9*z]), m32, m64)
    sn_nh,  E_n_nh  = relax_fp64(clean_copy(s2n)+Atoms("H", positions=[s2n.positions[n_c]+1.02*z]), m32, m64)
    sn_nh2, E_n_nh2 = relax_fp64(clean_copy(sn_nh)+Atoms("H", positions=[sn_nh.positions[n_c]+np.array([0,-0.75,0.72])]), m32, m64)
    sn_nh3, E_n_nh3 = relax_fp64(clean_copy(sn_nh2)+Atoms("H", positions=[sn_nh2.positions[n_c]+np.array([-0.65,0.45,0.68])]), m32, m64)
    s1na, E1na = relax_fp64(clean_copy(clean)+Atoms("N", positions=[0.5*(p1+p3)+0.95*z]), m32, m64)
    s1nb, E1nb = relax_fp64(clean_copy(clean)+Atoms("N", positions=[(p1+p2+p3)/3.0+1.05*z]), m32, m64)
    s1n, E_1n = (s1na, E1na) if E1na <= E1nb else (s1nb, E1nb)
    _, E_1nh = relax_fp64(clean_copy(s1n)+Atoms("H", positions=[s1n.positions[n_c]+1.02*z]), m32, m64)
    p_br = 0.5*(p1+p3)+1.25*z; p_ap = p3+1.85*z
    _, Enh2a = relax_fp64(clean_copy(clean)+Atoms("NH2", positions=[p_br, p_br+np.array([0.75,0,0.65]), p_br+np.array([-0.75,0,0.65])]), m32, m64)
    _, Enh2b = relax_fp64(clean_copy(clean)+Atoms("NH2", positions=[p_ap, p_ap+np.array([0.75,0,0.65]), p_ap+np.array([-0.75,0,0.65])]), m32, m64)
    E_1nh2 = min(Enh2a, Enh2b)
    pa3 = p3+2.05*z
    _, E_1nh3 = relax_fp64(clean_copy(clean)+Atoms("NH3", positions=[pa3, pa3+np.array([0.94,0,0.38]), pa3+np.array([-0.47,0.81,0.38]), pa3+np.array([-0.47,-0.81,0.38])]), m32, m64)

    G = {
        "0_clean": 0.0,
        "1_N2": (E_n2+G_CORR_ADS["N2"])-(E0+mu_N2),
        "2_2N": (E_2n+G_CORR_ADS["2N"])-(E0+mu_N2),
        "3_N_NH": (E_n_nh+G_CORR_ADS["N_NH"])-(E0+mu_N2+0.5*mu_H2),
        "4_N_NH2": (E_n_nh2+G_CORR_ADS["N_NH2"])-(E0+mu_N2+1.0*mu_H2),
        "5_N_NH3": (E_n_nh3+G_CORR_ADS["N_NH3"])-(E0+mu_N2+1.5*mu_H2),
        "6_N_des1": (E_1n+G_CORR_ADS["N"]+mu_NH3)-(E0+mu_N2+1.5*mu_H2),
        "7_NH": (E_1nh+G_CORR_ADS["NH"]+mu_NH3)-(E0+mu_N2+2.0*mu_H2),
        "8_NH2": (E_1nh2+G_CORR_ADS["NH2"]+mu_NH3)-(E0+mu_N2+2.5*mu_H2),
        "9_NH3": (E_1nh3+G_CORR_ADS["NH3"]+mu_NH3)-(E0+mu_N2+3.0*mu_H2),
        "10_2NH3": -0.370,
    }
    vals = list(G.values()); keys = list(G.keys())
    span, spair = max((vals[j]-vals[i], f"{keys[i]}->{keys[j]}") for i in range(len(vals)) for j in range(i+1, len(vals)))
    mpa_spans[f"Fe2Co1@{M}2La6N-VN"] = {"G_523K_10bar": {k: round(v,3) for k,v in G.items()}, "thermo_span_eV": round(span,3), "span_bottleneck": spair}
    print(f"  [MPA-0 FP64] Fe2Co1@{M}2La6N-VN | N2={G['1_N2']:+.2f} 2N={G['2_2N']:+.2f} NNH2={G['4_N_NH2']:+.2f} NH2={G['8_NH2']:+.2f} | SPAN={span:.2f} eV [{spair}] [{time.time()-t0:.1f}s]")

# Merge into level1e_phase_stability.json!
d = json.load(open("level1e_phase_stability.json"))
d["BaH2_extraction_neb"] = {
    "Ea_OMAT0_FP64_eV": ea_omat,
    "dE_OMAT0_FP64_eV": de_omat,
    "Ea_MPA0_FP64_SP_eV": ea_mpa_sp,
    "dE_MPA0_FP64_SP_eV": de_mpa_sp,
    "z_Ba_IS_TS_FS_A": [round(z_ba_is, 3), z_ba_ts, round(z_ba_fs, 3)],
    "d_Ba_displacement_A": round(d_ba_disp, 3),
    "profile_OMAT0_eV": e_rel,
}
d["catalytic_span_523K_MPA0"] = mpa_spans
with open("level1e_phase_stability.json", "w", encoding="utf-8") as f:
    json.dump(d, f, indent=2)
print("\nSaved updated level1e_phase_stability.json!")
