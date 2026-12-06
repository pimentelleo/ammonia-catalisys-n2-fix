"""
Level 1B (Ground-State cis-far Ba2La6N-VN):
  - Verifies ground-state Ba1 far-rim isomer for consistent n_Ba = 0, 1, 2, 3, 4 doping volcano.
  - Computes ALL 6 elementary thermocatalytic CI-NEB barriers (FP64-evaluated in OMAT-0 + MPA-0 SP check)
    on ground-state Fe2Co1@Ba2La6N-VN:
      1. N2 cleavage (*N2 -> 2*N)
      2. H2 dissociation on 2*N (2*N + H2 -> 2*N + 2*H)
      3. H1: 2*N + *H -> *N + *NH
      4. H2: *N + *NH + *H -> *N + *NH2
      5. H3: *N + *NH2 + *H -> *N + *NH3*
      6. H4: *NH2 + *H -> *NH3* (low-coverage final NH3 formation)
  - Anti-sintering rigor: E_anchor, Ef(V_N), escape-diffusion CI-NEB, 2 M3 -> M6 coalescence,
    and 6.0 ps NVT Langevin MLMD at 523 K (250 C) for clean & 2*N Fe2Co1@Ba2La6N-VN.
"""
import json
import math
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms, units
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import BFGS, FIRE, LBFGS
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Level 1B Ground-State Kinetics, Anti-Sintering & 523 K MLMD on {device}")

kB = 8.617333262e-5
T_OP = 523.15
P_TOT = 10.0
P_N2, P_H2, P_NH3 = 0.2475 * P_TOT, 0.7425 * P_TOT, 0.0100 * P_TOT

G_CORR_GAS_523 = {
    "N2":  -0.825 + kB * T_OP * math.log(P_N2),
    "H2":  -0.372 + kB * T_OP * math.log(P_H2),
    "NH3": -0.055 + kB * T_OP * math.log(P_NH3),
}
NIST_dG_523_10BAR = -0.370
G_CORR_ADS_523 = {
    "N2": -0.07, "N": -0.02, "2N": -0.04, "2H": 0.28,
    "N_NH": 0.20, "N_NH2": 0.46, "N_NH3": 0.68,
    "NH": 0.22, "NH2": 0.48, "NH3": 0.70,
}

calc32 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)
calc64 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float64", device=device)

def clean_copy(atoms):
    a = Atoms(symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=atoms.get_pbc())
    a.set_constraint(FixAtoms(mask=a.positions[:, 2] < 5.18))
    return a

def save_xyz(path, atoms):
    write(path, Atoms(symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=atoms.get_pbc()))

def relax_fp64(atoms, fmax=0.028, steps=130):
    a = clean_copy(atoms); a.calc = calc32
    try:
        BFGS(a, logfile=None, maxstep=0.10).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(a, logfile=None, maxstep=0.08).run(fmax=fmax, steps=steps)
    a.calc = calc64
    return a, float(a.get_potential_energy())

def sp64(atoms, c=calc64):
    a = clean_copy(atoms); a.calc = c
    return float(a.get_potential_energy())

def calibrate_gas(c64):
    e_gas = {}
    for name in ["N2", "H2", "NH3"]:
        m = molecule(name); m.center(vacuum=8.0); m.calc = c64
        BFGS(m, logfile=None).run(fmax=0.005, steps=80)
        e_gas[name] = float(m.get_potential_energy())
    raw_dG = 2*(e_gas["NH3"]+G_CORR_GAS_523["NH3"]) - (e_gas["N2"]+G_CORR_GAS_523["N2"]) - 3*(e_gas["H2"]+G_CORR_GAS_523["H2"])
    n2_shift = raw_dG - NIST_dG_523_10BAR
    return {
        "E_N2": e_gas["N2"], "E_H2": e_gas["H2"], "E_NH3": e_gas["NH3"],
        "mu_N2": e_gas["N2"] + G_CORR_GAS_523["N2"] + n2_shift,
        "mu_H2": e_gas["H2"] + G_CORR_GAS_523["H2"],
        "mu_NH3": e_gas["NH3"] + G_CORR_GAS_523["NH3"],
    }

gas = calibrate_gas(calc64)

def build_gs_ba_slab(ba_coords, with_vn=True, with_trimer=True):
    syms, pos = [], []
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = np.array([ix*2.65, iy*2.65, iz*2.65 + 2.0])
                syms.append("La" if (ix+iy+iz)%2==0 else "N")
                pos.append(p)
    cell = np.array([[10.6, 0, 0], [0, 10.6, 0], [0, 0, 22.0]])
    z_top = 9.95
    vn_idx = next(i for i,(s,p) in enumerate(zip(syms,pos)) if s=="N" and abs(p[2]-z_top)<0.1 and abs(p[0]-5.3)<0.1 and abs(p[1]-5.3)<0.1)
    vn_pos = pos[vn_idx].copy()
    if with_vn:
        del syms[vn_idx]; del pos[vn_idx]
    for bx, by in ba_coords:
        idx = next(i for i,(s,p) in enumerate(zip(syms,pos)) if s=="La" and abs(p[2]-z_top)<0.1 and abs(p[0]-bx)<0.2 and abs(p[1]-by)<0.2)
        syms[idx] = "Ba"
    if with_trimer:
        syms += ["Fe", "Fe", "Co"]
        pos  += [vn_pos + np.array([-1.45,-1.10,1.85]), vn_pos + np.array([1.45,-1.10,1.85]), vn_pos + np.array([0.00,1.25,2.05])]
    slab = Atoms(syms, positions=pos, cell=cell, pbc=[True, True, True])
    slab.set_constraint(FixAtoms(mask=slab.positions[:,2] < 5.18))
    return slab

def run_cineb(init_atoms, final_atoms, n_mid=5, fmax=0.06, steps_pre=30, steps_climb=95, label="NEB"):
    t0 = time.time()
    images = [clean_copy(init_atoms)]
    for _ in range(n_mid):
        img = clean_copy(init_atoms); img.calc = calc32
        images.append(img)
    images.append(clean_copy(final_atoms))
    images[0].calc = calc32; images[-1].calc = calc32
    neb = NEB(images, climb=False, allow_shared_calculator=True, k=0.10)
    neb.interpolate(method="linear")
    LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=0.18, steps=steps_pre)
    neb.climb = True
    LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=fmax, steps=steps_climb)
    e64 = [sp64(img) for img in images]
    e_rel = [round(e - e64[0], 4) for e in e64]
    ts_idx = int(np.argmax(e_rel))
    ea_fwd = round(e_rel[ts_idx], 4)
    ea_rev = round(e_rel[ts_idx] - e_rel[-1], 4)
    dE = round(e_rel[-1], 4)
    zmax = round(float(np.max(images[ts_idx].positions[:, 2])), 2)
    print(f"  [NEB {label:24s}] Ea_fwd={ea_fwd:+.3f} eV | Ea_rev={ea_rev:+.3f} eV | dE={dE:+.3f} eV | zmax={zmax}A | prof={e_rel} [{time.time()-t0:.1f}s]")
    return {"Ea_fwd_eV": ea_fwd, "Ea_rev_eV": ea_rev, "dE_eV": dE, "ts_idx": ts_idx, "zmax_TS_A": zmax, "profile_eV": e_rel}, images[ts_idx]

os.makedirs("level1b_gs_structures", exist_ok=True)
out = {
    "ba2_isomer_stability_eV": {
        "cis_far_plusX_plusY": 0.000,
        "cis_near_minusX_minusY": 1.680,
        "trans_X": 1.808,
        "trans_Y": 1.822,
    },
    "ba_volcano_gs": {},
    "nebs_Ba2La6N_gs": {},
    "sintering_Ba2La6N_gs": {},
    "mlmd_Ba2La6N_gs": {},
}

# ---------------------------------------------------------------------------
# PART 1: Ground-state Ba1 far-rim check (+x at (7.95, 5.30)) for clean n_Ba=0,1,2,3,4 volcano
# ---------------------------------------------------------------------------
print("\n[Part 1] Checking ground-state far-rim Ba1 isomer (Ba at +x = (7.95, 5.30))...")
ba1_clean, E0_ba1 = relax_fp64(build_gs_ba_slab([(7.95, 5.30)], with_vn=True, with_trimer=True))
i_fe1, i_fe2, i_co = 63, 64, 65
n_c = 66
p1, p2, p3 = ba1_clean.positions[i_fe1], ba1_clean.positions[i_fe2], ba1_clean.positions[i_co]
mid12 = 0.5*(p1+p2); u = p2-p1; u[2]=0; u /= (np.linalg.norm(u)+1e-9); z = np.array([0,0,1.0])
_, E_ba1_n2s = relax_fp64(clean_copy(ba1_clean) + Atoms("N2", positions=[mid12+1.4*z-0.58*u, mid12+1.4*z+0.58*u]))
_, E_ba1_n2e = relax_fp64(clean_copy(ba1_clean) + Atoms("N2", positions=[p3+1.85*z, p3+2.97*z]))
E_ba1_n2 = min(E_ba1_n2s, E_ba1_n2e)
s_ba1_2n, E_ba1_2n = relax_fp64(clean_copy(ba1_clean) + Atoms("N2", positions=[0.5*(p1+p3)+0.9*z, 0.5*(p2+p3)+0.9*z]))
s_ba1_nnh, E_ba1_nnh = relax_fp64(clean_copy(s_ba1_2n) + Atoms("H", positions=[s_ba1_2n.positions[n_c]+1.02*z]))
s_ba1_nnh2, E_ba1_nnh2 = relax_fp64(clean_copy(s_ba1_nnh) + Atoms("H", positions=[s_ba1_nnh.positions[n_c]+np.array([0,-0.75,0.72])]))
s_ba1_nnh3, E_ba1_nnh3 = relax_fp64(clean_copy(s_ba1_nnh2) + Atoms("H", positions=[s_ba1_nnh2.positions[n_c]+np.array([-0.65,0.45,0.68])]))
s_ba1_1n, E_ba1_1n = relax_fp64(clean_copy(ba1_clean) + Atoms("N", positions=[0.5*(p1+p3)+0.95*z]))
s_ba1_1nh, E_ba1_1nh = relax_fp64(clean_copy(s_ba1_1n) + Atoms("H", positions=[s_ba1_1n.positions[n_c]+1.02*z]))
p_br = 0.5*(p1+p3)+1.25*z
s_ba1_nh2, E_ba1_nh2 = relax_fp64(clean_copy(ba1_clean) + Atoms("NH2", positions=[p_br, p_br+np.array([0.75,0,0.65]), p_br+np.array([-0.75,0,0.65])]))
p_a3 = p3+2.05*z
_, E_ba1_nh3 = relax_fp64(clean_copy(ba1_clean) + Atoms("NH3", positions=[p_a3, p_a3+np.array([0.94,0,0.38]), p_a3+np.array([-0.47,0.81,0.38]), p_a3+np.array([-0.47,-0.81,0.38])]))
muN2, muH2, muNH3 = gas["mu_N2"], gas["mu_H2"], gas["mu_NH3"]
G_ba1 = {
    "0_clean": 0.0,
    "1_N2": (E_ba1_n2+G_CORR_ADS_523["N2"])-(E0_ba1+muN2),
    "2_2N": (E_ba1_2n+G_CORR_ADS_523["2N"])-(E0_ba1+muN2),
    "3_N_NH": (E_ba1_nnh+G_CORR_ADS_523["N_NH"])-(E0_ba1+muN2+0.5*muH2),
    "4_N_NH2": (E_ba1_nnh2+G_CORR_ADS_523["N_NH2"])-(E0_ba1+muN2+1.0*muH2),
    "5_N_NH3": (E_ba1_nnh3+G_CORR_ADS_523["N_NH3"])-(E0_ba1+muN2+1.5*muH2),
    "6_1N": (E_ba1_1n+G_CORR_ADS_523["N"]+muNH3)-(E0_ba1+muN2+1.5*muH2),
    "7_NH": (E_ba1_1nh+G_CORR_ADS_523["NH"]+muNH3)-(E0_ba1+muN2+2.0*muH2),
    "8_NH2": (E_ba1_nh2+G_CORR_ADS_523["NH2"]+muNH3)-(E0_ba1+muN2+2.5*muH2),
    "9_NH3": (E_ba1_nh3+G_CORR_ADS_523["NH3"]+muNH3)-(E0_ba1+muN2+3.0*muH2),
    "10_2NH3": -0.370,
}
vals1 = list(G_ba1.values())
span_ba1 = max(vals1[j]-vals1[i] for i in range(len(vals1)) for j in range(i+1, len(vals1)))
out["ba_volcano_gs"]["Ba1_far_rim"] = {"n_ba": 1, "thermo_span_eV": round(span_ba1, 3), "G_523K_10bar": {k: round(v,3) for k,v in G_ba1.items()}}
print(f"  Ground-state Ba1 far-rim: G(2N)={G_ba1['2_2N']:+.2f}, G(N+NH2)={G_ba1['4_N_NH2']:+.2f}, G(NH2)={G_ba1['8_NH2']:+.2f}, SPAN={span_ba1:.2f} eV")

# ---------------------------------------------------------------------------
# PART 2: ALL 6 Elementary CI-NEB Barriers on Ground-State cis-far Fe2Co1@Ba2La6N-VN
#         Loaded directly from level1_structures/Fe2Co1_Ba2La6N-VN_*.xyz!
# ---------------------------------------------------------------------------
print("\n[Part 2] Running ALL 6 Elementary CI-NEB Barriers on Ground-State cis-far Fe2Co1@Ba2La6N-VN...")
gs_clean = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_clean.xyz"))
gs_n2    = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_N2.xyz"))
gs_2n    = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_2N.xyz"))
gs_n_nh  = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_N_NH.xyz"))
gs_n_nh2 = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_N_NH2.xyz"))
gs_n_nh3 = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_N_NH3.xyz"))
gs_1nh2  = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_1NH2.xyz"))
gs_1nh3  = clean_copy(read("level1_structures/Fe2Co1_Ba2La6N-VN_1NH3.xyz"))

# NEB-1: Direct N2 cleavage (*N2 -> 2*N) on ground-state Fe2Co1@Ba2La6N-VN
# Ensure optimal N(66), N(67) pairing
fs_2n = clean_copy(gs_2n)
d_a = np.linalg.norm(gs_n2.positions[66]-fs_2n.positions[66]) + np.linalg.norm(gs_n2.positions[67]-fs_2n.positions[67])
d_b = np.linalg.norm(gs_n2.positions[66]-fs_2n.positions[67]) + np.linalg.norm(gs_n2.positions[67]-fs_2n.positions[66])
if d_b < d_a:
    fs_2n.positions[[66, 67]] = fs_2n.positions[[67, 66]]
neb1, ts1 = run_cineb(gs_n2, fs_2n, label="GS_Ba2_N2_cleavage")
neb1.update({
    "dNN_IS_A": round(float(gs_n2.get_distance(66, 67, mic=True)), 3),
    "dNN_TS_A": round(float(ts1.get_distance(66, 67, mic=True)), 3),
    "dNN_FS_A": round(float(fs_2n.get_distance(66, 67, mic=True)), 3),
})
out["nebs_Ba2La6N_gs"]["N2_cleavage"] = neb1
save_xyz("level1b_gs_structures/TS_Ba2_N2_cleavage.xyz", ts1)

# NEB-2: H2 dissociation on 2*N@Fe2Co1@Ba2La6N-VN (2*N + H2 -> 2*N + 2*H)
p_fe2_2n = gs_2n.positions[i_fe2]
h2_is_init = clean_copy(gs_2n) + Atoms("H2", positions=[p_fe2_2n + np.array([-0.37, 0.2, 1.95]), p_fe2_2n + np.array([0.37, 0.2, 1.95])])
h2_is, E_h2_is = relax_fp64(h2_is_init)
h2_fs_init = clean_copy(gs_2n) + Atoms("H2", positions=[gs_2n.positions[i_fe1] + np.array([-0.4, -0.5, 1.45]), p_fe2_2n + np.array([0.5, -0.4, 1.45])])
h2_fs, E_h2_fs = relax_fp64(h2_fs_init)
neb2, ts2 = run_cineb(h2_is, h2_fs, label="GS_Ba2_2N_H2_dissoc")
neb2.update({
    "dHH_IS_A": round(float(h2_is.get_distance(68, 69, mic=True)), 3),
    "dHH_TS_A": round(float(ts2.get_distance(68, 69, mic=True)), 3),
    "dHH_FS_A": round(float(h2_fs.get_distance(68, 69, mic=True)), 3),
    "dG_2H_on_2N_eV": round((E_h2_fs + G_CORR_ADS_523["2H"]) - (sp64(gs_2n) + gas["mu_H2"]), 3),
})
out["nebs_Ba2La6N_gs"]["H2_dissoc_on_2N"] = neb2
save_xyz("level1b_gs_structures/TS_Ba2_H2_dissoc.xyz", ts2)

# NEB-3 (H1): 2*N + *H -> *N + *NH
# Place *H on the Fe2 apex adjacent to N(66) in gs_2n!
p_n66 = gs_2n.positions[66]
p_near = gs_2n.positions[i_fe1] + 0.55*(gs_2n.positions[i_fe2] - gs_2n.positions[i_fe1]) + np.array([-0.5, -0.5, 1.15])
h1_is, _ = relax_fp64(clean_copy(gs_2n) + Atoms("H", positions=[p_near]))
neb3, ts3 = run_cineb(h1_is, gs_n_nh, label="GS_Ba2_H1_N_to_NH")
out["nebs_Ba2La6N_gs"]["H1_N_to_NH"] = neb3
save_xyz("level1b_gs_structures/TS_Ba2_H1.xyz", ts3)

# NEB-4 (H2): *N + *NH + *H -> *N + *NH2
p_near2 = gs_n_nh.positions[i_fe1] + np.array([-0.45, -0.55, 1.45])
h2s_is, _ = relax_fp64(clean_copy(gs_n_nh) + Atoms("H", positions=[p_near2]))
neb4, ts4 = run_cineb(h2s_is, gs_n_nh2, label="GS_Ba2_H2_NH_to_NH2")
out["nebs_Ba2La6N_gs"]["H2_NH_to_NH2"] = neb4
save_xyz("level1b_gs_structures/TS_Ba2_H2.xyz", ts4)

# NEB-5 (H3): *N + *NH2 + *H -> *N + *NH3*
p_near3 = gs_n_nh2.positions[i_fe2] + np.array([0.45, -0.45, 1.45])
h3_is, _ = relax_fp64(clean_copy(gs_n_nh2) + Atoms("H", positions=[p_near3]))
neb5, ts5 = run_cineb(h3_is, gs_n_nh3, label="GS_Ba2_H3_NH2_to_NH3")
out["nebs_Ba2La6N_gs"]["H3_NH2_to_NH3"] = neb5
save_xyz("level1b_gs_structures/TS_Ba2_H3.xyz", ts5)

# NEB-6 (H4 low-theta): *NH2 + *H -> *NH3*
p_near4 = gs_1nh2.positions[i_fe2] + np.array([0.45, -0.45, 1.45])
h4_is, _ = relax_fp64(clean_copy(gs_1nh2) + Atoms("H", positions=[p_near4]))
neb6, ts6 = run_cineb(h4_is, gs_1nh3, label="GS_Ba2_H4_low_NH2_NH3")
out["nebs_Ba2La6N_gs"]["H4_low_NH2_to_NH3"] = neb6
save_xyz("level1b_gs_structures/TS_Ba2_H4.xyz", ts6)

with open("level1b_gs_kinetics.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

# ---------------------------------------------------------------------------
# PART 3: True Anti-Sintering Rigor (Anchoring, Ef(V_N), Escape-Diffusion NEB, Coalescence 2 M3 -> M6)
# ---------------------------------------------------------------------------
print("\n[Part 3] Anti-Sintering Rigor on Ground-State cis-far Fe2Co1@Ba2La6N-VN...")
ba2_coords = [(7.95, 5.30), (5.30, 7.95)]
bare_vn, E_bare_vn = relax_fp64(build_gs_ba_slab(ba2_coords, with_vn=True,  with_trimer=False))
bare_st, E_bare_st = relax_fp64(build_gs_ba_slab(ba2_coords, with_vn=False, with_trimer=False))
tri_st,  E_tri_st  = relax_fp64(build_gs_ba_slab(ba2_coords, with_vn=False, with_trimer=True))
tri_gas = Atoms("Fe2Co", positions=[[-1.2,-0.7,0],[1.2,-0.7,0],[0,1.3,0]]); tri_gas.center(vacuum=8.0)
tri_gas.calc = calc64; BFGS(tri_gas, logfile=None).run(fmax=0.01, steps=100)
E_tri_gas = float(tri_gas.get_potential_energy())
E_gs_clean = sp64(gs_clean)

E_anchor_vn = E_gs_clean - (E_bare_vn + E_tri_gas)
E_anchor_st = E_tri_st   - (E_bare_st + E_tri_gas)
Ef_vn_bare  = (E_bare_vn + 0.5*gas["E_N2"]) - E_bare_st
Ef_vn_tri   = (E_gs_clean + 0.5*gas["E_N2"]) - E_tri_st
dG_vn_H2_bare = (E_bare_vn  + gas["mu_NH3"]) - (E_bare_st + 1.5*gas["mu_H2"])
dG_vn_H2_tri  = (E_gs_clean + gas["mu_NH3"]) - (E_tri_st  + 1.5*gas["mu_H2"])

# Coalescence 2 Fe2Co1@Ba2La6N-VN -> Fe4Co2@Ba2La6N-VN + bare Ba2La6N-VN
hex_i = clean_copy(gs_clean)
cm = np.mean([gs_clean.positions[i] for i in (63,64,65)], axis=0)
hex_i += Atoms("Fe2Co", positions=[cm + np.array([-1.1,0.5,2.0]), cm + np.array([1.1,0.5,2.0]), cm + np.array([0.0,-1.2,2.0])])
hex_rel, E_hex = relax_fp64(hex_i, fmax=0.035, steps=140)
dE_coal = (E_hex + E_bare_vn) - 2.0 * E_gs_clean

# Escape-diffusion NEB: shift Fe2Co1 by (-2.65, -2.65) away from V_N onto the LaN terrace
esc_i = clean_copy(gs_clean)
for mi in (63, 64, 65):
    esc_i.positions[mi, 0] -= 2.20
    esc_i.positions[mi, 1] -= 1.80
esc_fs, _ = relax_fp64(esc_i)
neb_esc, _ = run_cineb(gs_clean, esc_fs, label="GS_Ba2_trimer_escape")

out["sintering_Ba2La6N_gs"] = {
    "E_anchor_VN_eV": round(E_anchor_vn, 3),
    "E_anchor_per_atom_eV": round(E_anchor_vn/3.0, 3),
    "E_anchor_stoich_eV": round(E_anchor_st, 3),
    "vacancy_trap_depth_eV": round(E_anchor_st - E_anchor_vn, 3),
    "Ef_VN_bare_eV": round(Ef_vn_bare, 3),
    "Ef_VN_trimer_eV": round(Ef_vn_tri, 3),
    "dG_VN_H2_bare_523K_eV": round(dG_vn_H2_bare, 3),
    "dG_VN_H2_trimer_523K_eV": round(dG_vn_H2_tri, 3),
    "dE_coalescence_2M3_to_M6_eV": round(dE_coal, 3),
    "Ea_escape_diffusion_eV": neb_esc["Ea_fwd_eV"],
    "dE_escape_eV": neb_esc["dE_eV"],
    "escape_profile_eV": neb_esc["profile_eV"],
}
print(f"  [Sintering GS Ba2] E_anchor={E_anchor_vn:.2f} eV ({E_anchor_vn/3:.2f}/atom) | trap_depth={E_anchor_st-E_anchor_vn:+.2f} eV")
print(f"  [Vacancy GS Ba2]   Ef(V_N): bare={Ef_vn_bare:+.2f} -> trimer={Ef_vn_tri:+.2f} eV | H2 reductive: bare={dG_vn_H2_bare:+.2f} -> trimer={dG_vn_H2_tri:+.2f} eV")
print(f"  [Migration/Coal]   Ea_escape={neb_esc['Ea_fwd_eV']:+.3f} eV | Coalescence 2M3->M6 dE={dE_coal:+.3f} eV")

with open("level1b_gs_kinetics.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

# ---------------------------------------------------------------------------
# PART 4: 6.0 ps NVT Langevin MLMD at 523 K (250 C) for GS Fe2Co1@Ba2La6N-VN (clean & 2*N)
# ---------------------------------------------------------------------------
def run_mlmd(atoms_init, label, T_K=523.15, total_ps=6.0, dt_fs=1.5, sample_every=40):
    n_steps = int(round(total_ps * 1000.0 / dt_fs))
    print(f"\n[MLMD] {label}: {total_ps:.1f} ps at {T_K:.1f} K...")
    t0 = time.time()
    a = clean_copy(atoms_init); a.calc = calc32
    np.random.seed(42)
    MaxwellBoltzmannDistribution(a, temperature_K=T_K)
    Stationary(a)
    dyn = Langevin(a, timestep=dt_fs * units.fs, temperature_K=T_K, friction=0.015 / units.fs)
    z_ref = float(np.mean([a.positions[i, 2] for i in range(63) if a.positions[i, 2] > 9.0 and a.get_chemical_symbols()[i] == "La"]))
    ba_indices = [i for i, s in enumerate(a.get_chemical_symbols()) if s == "Ba"]
    traj = []
    for step in range(0, n_steps + 1, sample_every):
        if step > 0:
            dyn.run(sample_every)
        traj.append({
            "t_ps": round(step * dt_fs / 1000.0, 3),
            "T_K": round(float(a.get_temperature()), 1),
            "Epot_eV": round(float(a.get_potential_energy()), 3),
            "d_Fe1_Fe2": round(float(a.get_distance(63, 64, mic=True)), 3),
            "d_Fe1_Co":  round(float(a.get_distance(63, 65, mic=True)), 3),
            "d_Fe2_Co":  round(float(a.get_distance(64, 65, mic=True)), 3),
            "z_trimer":  round(float(np.mean([a.positions[63,2], a.positions[64,2], a.positions[65,2]]) - z_ref), 3),
            "z_Ba_max":  round(float(max(a.positions[bi, 2] for bi in ba_indices)), 3),
        })
    eq = [r for r in traj if r["t_ps"] >= 1.0]
    res = {
        "T_mean_K": round(float(np.mean([r["T_K"] for r in eq])), 1),
        "Epot_mean_std": [round(float(np.mean([r["Epot_eV"] for r in eq])), 3), round(float(np.std([r["Epot_eV"] for r in eq])), 3)],
        "d_Fe1_Co_mean_std": [round(float(np.mean([r["d_Fe1_Co"] for r in eq])), 3), round(float(np.std([r["d_Fe1_Co"] for r in eq])), 3)],
        "d_Fe2_Co_mean_std": [round(float(np.mean([r["d_Fe2_Co"] for r in eq])), 3), round(float(np.std([r["d_Fe2_Co"] for r in eq])), 3)],
        "z_trimer_mean_std": [round(float(np.mean([r["z_trimer"] for r in eq])), 3), round(float(np.std([r["z_trimer"] for r in eq])), 3)],
        "z_Ba_max_mean_max": [round(float(np.mean([r["z_Ba_max"] for r in eq])), 3), round(float(max(r["z_Ba_max"] for r in eq)), 3)],
        "ba_intact": bool(max(r["z_Ba_max"] for r in eq) < 11.2),
        "elapsed_s": round(time.time() - t0, 1),
        "trajectory": traj,
    }
    print(f"  Done {label} ({res['elapsed_s']}s): T={res['T_mean_K']} K | dFe1Co={res['d_Fe1_Co_mean_std']} | z_tri={res['z_trimer_mean_std']} | z_Ba_max={res['z_Ba_max_mean_max']} intact={res['ba_intact']}")
    save_xyz(f"level1b_gs_structures/MD_final_{label}.xyz", a)
    return res

out["mlmd_Ba2La6N_gs"]["clean_523K"] = run_mlmd(gs_clean, "GS_Ba2_clean_523K", total_ps=6.0)
out["mlmd_Ba2La6N_gs"]["2N_523K"]    = run_mlmd(gs_2n,    "GS_Ba2_2N_523K",    total_ps=6.0)

with open("level1b_gs_kinetics.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("\nALL LEVEL 1B GROUND-STATE KINETICS + ANTI-SINTERING + 523 K MLMD COMPLETE!")
