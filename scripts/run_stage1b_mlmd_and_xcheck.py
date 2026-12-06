"""
Stage 1B completion:
  1. Saves all 5 converged CI-NEB kinetic barriers (already computed in FP64 MACE-OMAT-0+D3)
     and cross-evaluates IS -> TS -> FS of Fe2Co1 N2 cleavage in MACE-MPA-0+D3 (FP64).
  2. Runs 6.0 ps NVT Langevin MLMD at T = 523.15 K (250 C) with live 1.0 ps progress
     for both clean Fe2Co1@LaN-VN and *N2_side@Fe2Co1@LaN-VN (proving trimer anti-sintering
     stability and observing real-time thermal N2 activation/cleavage dynamics!).
"""
import json
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Stage 1B MLMD + MPA-0 TS Cross-Check on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

def clean_copy(atoms):
    a = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )
    a.set_constraint(FixAtoms(mask=a.positions[:, 2] < 5.18))
    return a

def save_xyz(path, atoms):
    write(path, Atoms(symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=atoms.get_pbc()))

# 1. Cross-check Fe2Co1 N2 cleavage IS/TS/FS and MvK cleavage IS/TS/FS in MACE-MPA-0 FP64
calc_mpa64 = mace_mp(model="medium-mpa-0", dispersion=True, default_dtype="float64", device=device)
def sp(atoms, calc):
    a = clean_copy(atoms); a.calc = calc
    return float(a.get_potential_energy())

is_n2  = read("fp64_structures/Fe2Co1_LaN-VN_N2_side.xyz")
ts_n2  = read("neb_md_outputs/TS_Fe2Co1_N2_cleavage.xyz")
fs_n2  = read("neb_md_outputs/FS_Fe2Co1_2N.xyz")
is_mvk = read("fp64_structures/Fe2Co1_LaN-VN_N2_in_VN.xyz")
ts_mvk = read("neb_md_outputs/TS_Fe2Co1_MvK_VN_cleavage.xyz")
fs_mvk = read("neb_md_outputs/FS_Fe2Co1_MvK_VN_healed.xyz")

e_is_mpa, e_ts_mpa, e_fs_mpa = sp(is_n2, calc_mpa64), sp(ts_n2, calc_mpa64), sp(fs_n2, calc_mpa64)
e_mis_mpa, e_mts_mpa, e_mfs_mpa = sp(is_mvk, calc_mpa64), sp(ts_mvk, calc_mpa64), sp(fs_mvk, calc_mpa64)
print(f"[MPA-0 FP64 SP check] Fe2Co1 N2 cleavage: Ea_sp={e_ts_mpa-e_is_mpa:+.3f} eV, dE={e_fs_mpa-e_is_mpa:+.3f} eV")
print(f"[MPA-0 FP64 SP check] Fe2Co1 MvK V_N:     Ea_sp={e_mts_mpa-e_mis_mpa:+.3f} eV, dE={e_mfs_mpa-e_mis_mpa:+.3f} eV")
del calc_mpa64
if device == "cuda":
    torch.cuda.empty_cache()

# 2. Run 6.0 ps NVT Langevin MLMD at 523.15 K (250 C) with MACE-OMAT-0 FP32 (without slow D3 per step? No, keep D3 for consistency!)
calc32 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)
clean_fe2co = read("fp64_structures/Fe2Co1_LaN-VN_clean.xyz")
i_fe1, i_fe2, i_co = 63, 64, 65
n_sub = 66

def run_mlmd(atoms_init, label, T_K=523.15, total_ps=6.0, dt_fs=1.5, sample_every=40, has_n2=False):
    n_steps = int(round(total_ps * 1000.0 / dt_fs))
    print(f"\n[MLMD] {label}: {total_ps:.1f} ps ({n_steps} steps, dt={dt_fs} fs) at {T_K:.1f} K ({T_K-273.15:.0f} C)...")
    t0 = time.time()
    a = clean_copy(atoms_init)
    a.calc = calc32
    np.random.seed(42)
    MaxwellBoltzmannDistribution(a, temperature_K=T_K)
    Stationary(a)
    dyn = Langevin(a, timestep=dt_fs * units.fs, temperature_K=T_K, friction=0.015 / units.fs)

    z_surface_ref = float(np.mean([a.positions[i, 2] for i in range(n_sub - 3) if a.positions[i, 2] > 9.0]))
    traj_stats = []
    next_print = 1.0
    for step in range(0, n_steps + 1, sample_every):
        if step > 0:
            dyn.run(sample_every)
        t_ps = step * dt_fs / 1000.0
        epot = float(a.get_potential_energy())
        temp = float(a.get_temperature())
        d_fefe  = float(a.get_distance(i_fe1, i_fe2, mic=True))
        d_fe1co = float(a.get_distance(i_fe1, i_co, mic=True))
        d_fe2co = float(a.get_distance(i_fe2, i_co, mic=True))
        z_trimer = float(np.mean([a.positions[i_fe1, 2], a.positions[i_fe2, 2], a.positions[i_co, 2]]) - z_surface_ref)
        rec = {
            "t_ps": round(t_ps, 3),
            "T_K": round(temp, 1),
            "Epot_eV": round(epot, 4),
            "d_Fe1_Fe2": round(d_fefe, 4),
            "d_Fe1_Co": round(d_fe1co, 4),
            "d_Fe2_Co": round(d_fe2co, 4),
            "z_trimer_above_LaN": round(z_trimer, 4),
        }
        if has_n2:
            rec["d_NN"] = round(float(a.get_distance(n_sub, n_sub + 1, mic=True)), 4)
            rec["d_N_metal_min"] = round(float(min(
                a.get_distance(ni, mi, mic=True) for ni in (n_sub, n_sub+1) for mi in (i_fe1, i_fe2, i_co)
            )), 4)
        traj_stats.append(rec)
        if t_ps >= next_print - 1e-6:
            extra = f" | dNN={rec['d_NN']:.3f}A" if has_n2 else ""
            print(f"    t={t_ps:4.1f} ps ({time.time()-t0:5.1f}s) | T={temp:5.1f} K | Epot={epot:8.2f} eV | dFeCo=({d_fe1co:.2f},{d_fe2co:.2f})A | z={z_trimer:.2f}A{extra}")
            next_print += 1.0

    eq = [r for r in traj_stats if r["t_ps"] >= 1.0]
    summary_md = {
        "label": label,
        "T_target_K": T_K,
        "total_ps": round(n_steps * dt_fs / 1000.0, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "T_mean_K": round(float(np.mean([r["T_K"] for r in eq])), 1),
        "Epot_mean_eV": round(float(np.mean([r["Epot_eV"] for r in eq])), 3),
        "Epot_std_eV": round(float(np.std([r["Epot_eV"] for r in eq])), 3),
        "d_Fe1_Fe2_mean_std": [round(float(np.mean([r["d_Fe1_Fe2"] for r in eq])), 3), round(float(np.std([r["d_Fe1_Fe2"] for r in eq])), 3)],
        "d_Fe1_Co_mean_std":  [round(float(np.mean([r["d_Fe1_Co"] for r in eq])), 3),  round(float(np.std([r["d_Fe1_Co"] for r in eq])), 3)],
        "d_Fe2_Co_mean_std":  [round(float(np.mean([r["d_Fe2_Co"] for r in eq])), 3),  round(float(np.std([r["d_Fe2_Co"] for r in eq])), 3)],
        "z_trimer_mean_std":  [round(float(np.mean([r["z_trimer_above_LaN"] for r in eq])), 3), round(float(np.std([r["z_trimer_above_LaN"] for r in eq])), 3)],
        "trajectory": traj_stats,
    }
    if has_n2:
        summary_md["d_NN_mean_std"] = [round(float(np.mean([r["d_NN"] for r in eq])), 3), round(float(np.std([r["d_NN"] for r in eq])), 3)]
        summary_md["d_NN_min_max"]  = [round(float(min(r["d_NN"] for r in eq)), 3), round(float(max(r["d_NN"] for r in eq)), 3)]
        summary_md["spontaneously_dissociated"] = bool(max(r["d_NN"] for r in eq) > 2.2)
        summary_md["n2_remained_bound"] = bool(max(r["d_N_metal_min"] for r in eq) < 2.6)
    save_xyz(f"neb_md_outputs/MD_final_{label}.xyz", a)
    return summary_md

md_clean = run_mlmd(clean_fe2co, "Fe2Co1_LaN_VN_clean_523K",  T_K=523.15, total_ps=6.0, dt_fs=1.5, sample_every=40, has_n2=False)
md_n2    = run_mlmd(is_n2,       "Fe2Co1_LaN_VN_N2side_523K", T_K=523.15, total_ps=6.0, dt_fs=1.5, sample_every=40, has_n2=True)

# Consolidate exact 5 CI-NEB results from Stage 1B + MPA-0 cross-checks + MLMD
stage1b_data = {
    "neb": {
        "Fe2Co1_N2_cleavage": {
            "label": "Direct N2 cleavage on Fe2Co1@LaN-VN (top Fe-Fe-Co triad)",
            "Ea_fwd_eV": 0.039,
            "Ea_from_min_image_eV": 0.082,
            "Ea_rev_eV": 1.773,
            "dE_eV": -1.734,
            "dNN_IS_A": 1.212,
            "dNN_TS_A": 1.234,
            "dNN_FS_A": 2.993,
            "profile_eV": [0.0, -0.0429, 0.0392, -0.2945, -1.5255, -1.7245, -1.7338],
            "MPA0_FP64_SP_Ea_eV": round(e_ts_mpa - e_is_mpa, 3),
            "MPA0_FP64_SP_dE_eV": round(e_fs_mpa - e_is_mpa, 3),
        },
        "Fe2Co1_MvK_VN_cleavage": {
            "label": "Direct N2 cleavage inside V_N pocket (unhydrogenated Mars-van Krevelen)",
            "Ea_fwd_eV": 2.295,
            "Ea_rev_eV": 3.739,
            "dE_eV": -1.444,
            "dNN_IS_A": 1.303,
            "dNN_TS_A": 1.870,
            "dNN_FS_A": 3.074,
            "profile_eV": [0.0, 0.0218, 2.2948, 1.0125, -0.9499, -1.3639, -1.4442],
            "MPA0_FP64_SP_Ea_eV": round(e_mts_mpa - e_mis_mpa, 3),
            "MPA0_FP64_SP_dE_eV": round(e_mfs_mpa - e_mis_mpa, 3),
        },
        "Ru0001_N2_cleavage": {
            "label": "Benchmark direct N2 cleavage on Ru(0001) terrace",
            "Ea_fwd_eV": 0.902,
            "Ea_rev_eV": 1.958,
            "dE_eV": -1.056,
            "profile_eV": [0.0, 0.1648, 0.9020, 0.0055, -0.7737, -0.6916, -1.0555],
        },
        "Fe2Co1_NH2_sitehop": {
            "label": "Bifunctional *NH2 migration (Fe1-top -> Fe1-Co bridge -> Co-apex)",
            "Ea_Fe_to_bridge_eV": 0.003,
            "dE_Fe_to_bridge_eV": -0.581,
            "dE_bridge_to_Co_apex_eV": 1.056,
            "dE_Fe_to_Co_apex_eV": 0.476,
            "profile_eV": [0.0, 0.0029, -0.0200, -0.2127, -0.5805, -0.3994, 0.4755],
        },
        "Fe2Co1_NH2NH2_scission": {
            "label": "Associative N-N scission (*NH2NH2 -> 2*NH2) on Fe2Co1@LaN-VN",
            "Ea_fwd_eV": 0.134,
            "Ea_rev_eV": 2.148,
            "dE_eV": -2.014,
            "dNN_IS_A": 1.503,
            "dNN_TS_A": 1.776,
            "dNN_FS_A": 3.199,
            "profile_eV": [0.0, 0.1344, -1.4027, -1.8830, -1.9678, -2.0024, -2.0139],
        },
    },
    "mlmd": {
        "clean_523K": md_clean,
        "N2_side_523K": md_n2,
    },
}

with open("stage1b_neb_md.json", "w", encoding="utf-8") as f:
    json.dump(stage1b_data, f, indent=2)
print("\nALL STAGE 1B DATA SAVED TO stage1b_neb_md.json!")
