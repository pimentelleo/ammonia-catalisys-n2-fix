"""
Stage 1B: Safe Linear-Interpolated CI-NEB Kinetic Barriers (FP64-evaluated) &
15 ps NVT Langevin MLMD at 523 K (250 C) on RTX 3050 CUDA.
"""
import json
import os
import time
import warnings
import numpy as np
import torch
from ase import Atoms, units
from ase.build import hcp0001
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import BFGS, FIRE, LBFGS
from mace.calculators import mace_mp

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Stage 1B (CI-NEB + MLMD 523 K) on {device}: {torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}")

calc32 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float32", device=device)
calc64 = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float64", device=device)

def clean_copy(atoms):
    a = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )
    if atoms.constraints:
        a.set_constraint(atoms.constraints)
    return a

def save_xyz(path, atoms):
    write(path, Atoms(symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(), cell=atoms.get_cell(), pbc=atoms.get_pbc()))

def sp64(atoms):
    a = clean_copy(atoms)
    a.calc = calc64
    return float(a.get_potential_energy())

def relax32(atoms, fmax=0.025, steps=150):
    a = clean_copy(atoms)
    a.calc = calc32
    try:
        BFGS(a, logfile=None, maxstep=0.1).run(fmax=fmax, steps=steps)
    except Exception:
        FIRE(a, logfile=None, maxstep=0.08).run(fmax=fmax, steps=steps)
    return a, float(a.get_potential_energy())

def run_cineb(init_atoms, final_atoms, n_mid=5, fmax=0.06, steps_pre=35, steps_climb=95, label="NEB"):
    t0 = time.time()
    images = [clean_copy(init_atoms)]
    for _ in range(n_mid):
        img = clean_copy(init_atoms)
        img.calc = calc32
        images.append(img)
    images.append(clean_copy(final_atoms))
    images[0].calc = calc32
    images[-1].calc = calc32

    neb = NEB(images, climb=False, allow_shared_calculator=True, k=0.10)
    neb.interpolate(method="linear")

    LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=0.20, steps=steps_pre)
    neb.climb = True
    LBFGS(neb, logfile=None, maxstep=0.05).run(fmax=fmax, steps=steps_climb)

    e_fp64 = [sp64(img) for img in images]
    e_rel = [round(e - e_fp64[0], 4) for e in e_fp64]
    ts_idx = int(np.argmax(e_rel))
    ea_fwd = round(e_rel[ts_idx], 4)
    ea_rev = round(e_rel[ts_idx] - e_rel[-1], 4)
    dE_rxn = round(e_rel[-1], 4)
    z_max_ts = float(np.max(images[ts_idx].positions[:, 2]))
    print(f"  [{label:24s}] Ea_fwd={ea_fwd:+.3f} eV | Ea_rev={ea_rev:+.3f} eV | dE={dE_rxn:+.3f} eV | zmax(TS)={z_max_ts:.2f}A | prof={e_rel} [{time.time()-t0:.1f}s]")
    return {
        "label": label,
        "Ea_fwd_eV": ea_fwd,
        "Ea_rev_eV": ea_rev,
        "dE_eV": dE_rxn,
        "ts_image": ts_idx,
        "zmax_TS_A": round(z_max_ts, 2),
        "profile_eV": e_rel,
        "elapsed_s": round(time.time() - t0, 1),
    }, images[ts_idx]

os.makedirs("neb_md_outputs", exist_ok=True)
out = {"neb": {}, "mlmd": {}}

clean_fe2co = read("fp64_structures/Fe2Co1_LaN-VN_clean.xyz")
n2_fe2co    = read("fp64_structures/Fe2Co1_LaN-VN_N2_side.xyz")
n2_in_vn    = read("fp64_structures/Fe2Co1_LaN-VN_N2_in_VN.xyz")
nh2_fe2co   = read("fp64_structures/Fe2Co1_LaN-VN_NH2.xyz")

for st in (clean_fe2co, n2_fe2co, n2_in_vn, nh2_fe2co):
    st.set_constraint(FixAtoms(mask=st.positions[:, 2] < 5.18))

i_fe1, i_fe2, i_co = 63, 64, 65
n_sub = len(clean_fe2co)  # 66

# ---------------------------------------------------------------------------
# NEB 1A: Direct N2 cleavage (*N2_side -> 2*N on Fe1-Co & Fe2-Co bridges)
# ---------------------------------------------------------------------------
print("\n[NEB 1A] Direct N2 cleavage on Fe2Co1@LaN-VN (top Fe-Fe bridge)...")
init_n2, _ = relax32(n2_fe2co, fmax=0.025, steps=60)
fs_2n_init = clean_copy(init_n2)
fs_2n_init.positions[n_sub]     = np.array([3.80, 4.33, 11.75])
fs_2n_init.positions[n_sub + 1] = np.array([6.80, 4.33, 11.75])
fs_2n, _ = relax32(fs_2n_init, fmax=0.025, steps=120)
d_is = float(init_n2.get_distance(n_sub, n_sub + 1, mic=True))
d_fs = float(fs_2n.get_distance(n_sub, n_sub + 1, mic=True))
neb1a, ts1a = run_cineb(init_n2, fs_2n, n_mid=5, fmax=0.06, steps_pre=35, steps_climb=95, label="Fe2Co1_N2_cleavage")
neb1a.update({"dNN_IS_A": round(d_is, 3), "dNN_TS_A": round(float(ts1a.get_distance(n_sub, n_sub+1, mic=True)), 3), "dNN_FS_A": round(d_fs, 3)})
out["neb"]["Fe2Co1_N2_cleavage"] = neb1a
save_xyz("neb_md_outputs/TS_Fe2Co1_N2_cleavage.xyz", ts1a)
save_xyz("neb_md_outputs/FS_Fe2Co1_2N.xyz", fs_2n)

# ---------------------------------------------------------------------------
# NEB 1B: Interfacial Mars-van Krevelen N2 cleavage INSIDE V_N pocket (dNN=1.303 A!)
# ---------------------------------------------------------------------------
print("\n[NEB 1B] Interfacial Mars-van Krevelen N2 cleavage INSIDE V_N cavity...")
is_mvk, _ = relax32(n2_in_vn, fmax=0.025, steps=60)
fs_mvk_init = clean_copy(is_mvk)
fs_mvk_init.positions[n_sub]     = np.array([5.300, 5.300, 9.85])
fs_mvk_init.positions[n_sub + 1] = np.array([3.800, 4.300, 12.20])
fs_mvk, _ = relax32(fs_mvk_init, fmax=0.025, steps=140)
d_mis = float(is_mvk.get_distance(n_sub, n_sub + 1, mic=True))
d_mfs = float(fs_mvk.get_distance(n_sub, n_sub + 1, mic=True))
print(f"  MvK endpoints: dNN(IS)={d_mis:.3f} A -> dNN(FS)={d_mfs:.3f} A")
neb1b, ts1b = run_cineb(is_mvk, fs_mvk, n_mid=5, fmax=0.06, steps_pre=35, steps_climb=95, label="Fe2Co1_MvK_VN_cleavage")
neb1b.update({"dNN_IS_A": round(d_mis, 3), "dNN_TS_A": round(float(ts1b.get_distance(n_sub, n_sub+1, mic=True)), 3), "dNN_FS_A": round(d_mfs, 3)})
out["neb"]["Fe2Co1_MvK_VN_cleavage"] = neb1b
save_xyz("neb_md_outputs/TS_Fe2Co1_MvK_VN_cleavage.xyz", ts1b)
save_xyz("neb_md_outputs/FS_Fe2Co1_MvK_VN_healed.xyz", fs_mvk)

# ---------------------------------------------------------------------------
# NEB 1C: Benchmark N2 cleavage on Ru(0001) terrace
# ---------------------------------------------------------------------------
print("\n[NEB 1C] Benchmark direct N2 cleavage on Ru(0001) terrace...")
ru = hcp0001("Ru", size=(3, 3, 4), a=2.706, c=4.282, vacuum=7.5)
zs = np.unique(np.round(ru.positions[:, 2], 2))
ru.set_constraint(FixAtoms(mask=ru.positions[:, 2] <= zs[1] + 0.1))
ru_clean, _ = relax32(ru, fmax=0.025, steps=60)
top_ru = np.where(ru_clean.positions[:, 2] >= zs[-1] - 0.1)[0]
p0, p1 = ru_clean.positions[top_ru[4]], ru_clean.positions[top_ru[5]]
mid_ru = 0.5 * (p0 + p1)
u_ru = (p1 - p0) / np.linalg.norm(p1 - p0)
v_ru = np.array([-u_ru[1], u_ru[0], 0.0])
ru_n2_i = clean_copy(ru_clean)
ru_n2_i += Atoms("N2", positions=[mid_ru + np.array([0,0,1.95]) - 0.56*u_ru, mid_ru + np.array([0,0,1.95]) + 0.56*u_ru])
ru_n2, _ = relax32(ru_n2_i, fmax=0.025, steps=90)
ru_2n_i = clean_copy(ru_clean)
ru_2n_i += Atoms("N2", positions=[mid_ru + np.array([0,0,1.15]) - 1.35*u_ru + 0.78*v_ru, mid_ru + np.array([0,0,1.15]) + 1.35*u_ru - 0.78*v_ru])
ru_2n, _ = relax32(ru_2n_i, fmax=0.025, steps=90)
n_ru = len(ru_clean)
neb_ru, ts_ru = run_cineb(ru_n2, ru_2n, n_mid=5, fmax=0.06, steps_pre=35, steps_climb=95, label="Ru0001_N2_cleavage")
neb_ru.update({"dNN_IS_A": round(float(ru_n2.get_distance(n_ru, n_ru+1, mic=True)), 3), "dNN_TS_A": round(float(ts_ru.get_distance(n_ru, n_ru+1, mic=True)), 3), "dNN_FS_A": round(float(ru_2n.get_distance(n_ru, n_ru+1, mic=True)), 3)})
out["neb"]["Ru0001_N2_cleavage"] = neb_ru

# ---------------------------------------------------------------------------
# NEB 2: Bifunctional *NH2 site-hopping (Fe1 site -> Co apex) on Fe2Co1@LaN-VN
# ---------------------------------------------------------------------------
print("\n[NEB 2] Bifunctional *NH2 site-hopping (Fe1 site -> Co apex) on Fe2Co1@LaN-VN...")
nh2_co_fs, _ = relax32(nh2_fe2co, fmax=0.025, steps=60)
nh2_fe_i = clean_copy(clean_fe2co)
p_fe1c = clean_fe2co.positions[i_fe1]
p_n_fe = p_fe1c + np.array([-0.40, -0.55, 1.75])
nh2_fe_i += Atoms("NH2", positions=[p_n_fe, p_n_fe + np.array([0.80, -0.25, 0.55]), p_n_fe + np.array([-0.80, -0.25, 0.55])])
nh2_fe_is, _ = relax32(nh2_fe_i, fmax=0.025, steps=100)
d_fe_is = float(nh2_fe_is.get_distance(n_sub, i_fe1, mic=True))
d_co_is = float(nh2_fe_is.get_distance(n_sub, i_co, mic=True))
d_co_fs = float(nh2_co_fs.get_distance(n_sub, i_co, mic=True))
print(f"  *NH2 IS: d(N-Fe1)={d_fe_is:.3f} A, d(N-Co)={d_co_is:.3f} A | FS: d(N-Co)={d_co_fs:.3f} A")
neb2, ts2 = run_cineb(nh2_fe_is, nh2_co_fs, n_mid=5, fmax=0.05, steps_pre=30, steps_climb=85, label="Fe2Co1_NH2_sitehop")
neb2.update({"d_N_Fe1_IS_A": round(d_fe_is, 3), "d_N_Co_IS_A": round(d_co_is, 3), "d_N_Co_FS_A": round(d_co_fs, 3)})
out["neb"]["Fe2Co1_NH2_sitehop"] = neb2
save_xyz("neb_md_outputs/IS_Fe2Co1_NH2_on_Fe1.xyz", nh2_fe_is)
save_xyz("neb_md_outputs/TS_Fe2Co1_NH2_sitehop.xyz", ts2)

# ---------------------------------------------------------------------------
# NEB 3: Associative N-N scission (*NH2NH2 -> 2*NH2) on Fe2Co1@LaN-VN
# ---------------------------------------------------------------------------
print("\n[NEB 3] Associative N-N scission (*NH2NH2 -> 2*NH2) on Fe2Co1@LaN-VN...")
p_fe2c, p_coc = clean_fe2co.positions[i_fe2], clean_fe2co.positions[i_co]
mid_fe = 0.5 * (p_fe1c + p_fe2c)
hyd_i = clean_copy(clean_fe2co)
p1 = np.array([mid_fe[0] - 0.72, mid_fe[1], 13.05])
p2 = np.array([mid_fe[0] + 0.72, mid_fe[1], 13.05])
hyd_i += Atoms("N2H4", positions=[
    p1, p2,
    p1 + np.array([-0.45,  0.60, 0.65]), p1 + np.array([-0.45, -0.60, 0.65]),
    p2 + np.array([ 0.45,  0.60, 0.65]), p2 + np.array([ 0.45, -0.60, 0.65]),
])
hyd_is, _ = relax32(hyd_i, fmax=0.03, steps=110)
two_nh2_i = clean_copy(hyd_is)
s1 = np.array([3.60, 4.10, 12.80]) - two_nh2_i.positions[n_sub]
s2 = np.array([7.00, 4.10, 12.80]) - two_nh2_i.positions[n_sub + 1]
for idx in (n_sub, n_sub+2, n_sub+3): two_nh2_i.positions[idx] += s1
for idx in (n_sub+1, n_sub+4, n_sub+5): two_nh2_i.positions[idx] += s2
two_nh2_fs, _ = relax32(two_nh2_i, fmax=0.03, steps=120)
d_his = float(hyd_is.get_distance(n_sub, n_sub + 1, mic=True))
d_hfs = float(two_nh2_fs.get_distance(n_sub, n_sub + 1, mic=True))
print(f"  *NH2NH2 -> 2*NH2 endpoints: dNN(IS)={d_his:.3f} A -> dNN(FS)={d_hfs:.3f} A")
neb3, ts3 = run_cineb(hyd_is, two_nh2_fs, n_mid=5, fmax=0.06, steps_pre=30, steps_climb=90, label="Fe2Co1_NH2NH2_scission")
neb3.update({"dNN_IS_A": round(d_his, 3), "dNN_TS_A": round(float(ts3.get_distance(n_sub, n_sub+1, mic=True)), 3), "dNN_FS_A": round(d_hfs, 3)})
out["neb"]["Fe2Co1_NH2NH2_scission"] = neb3
save_xyz("neb_md_outputs/TS_Fe2Co1_NH2NH2_scission.xyz", ts3)

# ---------------------------------------------------------------------------
# MLMD: 15 ps NVT Langevin at T = 523 K (250 C)
# ---------------------------------------------------------------------------
def run_mlmd(atoms_init, label, T_K=523.15, n_steps=10000, dt_fs=1.5, sample_every=50, has_n2=False):
    print(f"\n[MLMD] Running {n_steps*dt_fs/1000:.1f} ps NVT Langevin ({T_K:.1f} K = {T_K-273.15:.0f} C) for {label}...")
    t0 = time.time()
    a = clean_copy(atoms_init)
    a.calc = calc32
    np.random.seed(42)
    MaxwellBoltzmannDistribution(a, temperature_K=T_K)
    Stationary(a)
    dyn = Langevin(a, timestep=dt_fs * units.fs, temperature_K=T_K, friction=0.01 / units.fs)

    z_surface_ref = float(np.mean([a.positions[i, 2] for i in range(n_sub - 3) if a.positions[i, 2] > 9.0]))
    traj_stats = []
    for step in range(0, n_steps + 1, sample_every):
        if step > 0:
            dyn.run(sample_every)
        epot = float(a.get_potential_energy())
        temp = float(a.get_temperature())
        d_fefe  = float(a.get_distance(i_fe1, i_fe2, mic=True))
        d_fe1co = float(a.get_distance(i_fe1, i_co, mic=True))
        d_fe2co = float(a.get_distance(i_fe2, i_co, mic=True))
        z_trimer = float(np.mean([a.positions[i_fe1, 2], a.positions[i_fe2, 2], a.positions[i_co, 2]]) - z_surface_ref)
        rec = {
            "t_ps": round(step * dt_fs / 1000.0, 3),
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

    eq = [r for r in traj_stats if r["t_ps"] >= 2.0]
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
        summary_md["d_NN_max"] = round(float(max(r["d_NN"] for r in eq)), 3)
        summary_md["n2_remained_bound"] = bool(max(r["d_N_metal_min"] for r in eq) < 2.6)
    save_xyz(f"neb_md_outputs/MD_final_{label}.xyz", a)
    extra = f" | d(N-N)={summary_md['d_NN_mean_std']} (max {summary_md['d_NN_max']}) bound={summary_md['n2_remained_bound']}" if has_n2 else ""
    print(f"  Done {label} in {summary_md['elapsed_s']}s | T={summary_md['T_mean_K']} K | d(Fe-Fe)={summary_md['d_Fe1_Fe2_mean_std']} | d(Fe1-Co)={summary_md['d_Fe1_Co_mean_std']} | z={summary_md['z_trimer_mean_std']}{extra}")
    return summary_md

out["mlmd"]["clean_523K"]   = run_mlmd(clean_fe2co, "Fe2Co1_LaN_VN_clean_523K",  T_K=523.15, n_steps=10000, dt_fs=1.5, sample_every=50, has_n2=False)
out["mlmd"]["N2_side_523K"] = run_mlmd(init_n2,     "Fe2Co1_LaN_VN_N2side_523K", T_K=523.15, n_steps=10000, dt_fs=1.5, sample_every=50, has_n2=True)
out["mlmd"]["N2_VN_523K"]   = run_mlmd(is_mvk,      "Fe2Co1_LaN_VN_N2inVN_523K", T_K=523.15, n_steps=6667,  dt_fs=1.5, sample_every=50, has_n2=True)

with open("stage1b_neb_md.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("\nSaved stage1b_neb_md.json successfully!")
