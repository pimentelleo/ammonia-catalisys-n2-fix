"""
Level 2B — Fast 4-Point Surgical Spin-Polarized Plane-Wave DFT Validation
(Quantum ESPRESSO 7.5 + 100% GBRV USPP + PBE-D3(BJ), 40/320 Ry, K=gamma, nspin=2)

Reuses exact converged gas references (N2, H2, NH3) and clean GS Fe2Co1@Ba2La6N-VN slab
from dft_pilot/gbrv_pilot_results.json, then runs SCF + projwfc.exe (PDOS + atomic spin
moments + Löwdin charges) sequentially for the 4 decisive points:
  1. *N2         (level1_structures/Fe2Co1_Ba2La6N-VN_N2.xyz)
  2. TS(N2->2*N) (level1b_gs_structures/TS_Ba2_N2_cleavage.xyz)
  3. 2*N         (level1_structures/Fe2Co1_Ba2La6N-VN_2N.xyz)
  4. *N + *NH2   (level1_structures/Fe2Co1_Ba2La6N-VN_N_NH2.xyz)

Saves incrementally after every point to dft_pilot/gbrv_batch4_results.json and removes
scratch wfc files after projwfc completes (keeping all .pdos files and logs).
"""
import json
import math
import os
import re
import shutil
import subprocess
import time
import numpy as np
from ase.io import read

RY_TO_EV    = 13.605693122994
kB          = 8.617333262e-5
T_OP        = 523.15
PW_EXE      = os.path.abspath(r"qe_win\bin\pw.exe")
PROJWFC_EXE = os.path.abspath(r"qe_win\bin\projwfc.exe")
MPI_EXE     = os.path.abspath(r"qe_win\bin\mpiexec.exe")
PSEUDO_DIR  = os.path.abspath(r"dft_pilot\pseudos").replace(os.sep, "/")
WORK_DIR    = os.path.abspath(r"dft_pilot\gbrv_runs")
OUT_JSON    = os.path.abspath(r"dft_pilot\gbrv_batch4_results.json")

MASSES = {"La": 138.9055, "Ba": 137.3270, "Fe": 55.845, "Co": 58.9332, "N": 14.0067, "H": 1.00784}
UPFS = {
    "La": "la_pbe_v1.uspp.F.UPF",
    "Ba": "ba_pbe_v1.uspp.F.UPF",
    "Fe": "fe_pbe_v1.5.uspp.F.UPF",
    "Co": "Co_pbe_v1.2.uspp.F.UPF",
    "N":  "n_pbe_v1.2.uspp.F.UPF",
    "H":  "h_pbe_v1.4.uspp.F.UPF",
}
ZVAL = {"La": 11, "Ba": 10, "Fe": 16, "Co": 17, "N": 5, "H": 1}
INIT_MAG = {"La": 0.0, "Ba": 0.0, "Fe": 0.50, "Co": 0.40, "N": 0.0, "H": 0.0}

# Same exact 523.15 K / 10 bar thermodynamic corrections used in Level 1A/1B/1C!
G_CORR_GAS_523 = {
    "N2":  -0.825 + kB * T_OP * math.log(2.475),
    "H2":  -0.372 + kB * T_OP * math.log(7.425),
    "NH3": -0.055 + kB * T_OP * math.log(0.100),
}
G_CORR_ADS_523 = {"N2": -0.07, "2N": -0.04, "N_NH2": 0.46}
NIST_dG_523_10BAR = -0.370

def write_qe_scf(atoms, prefix, run_dir, ecutwfc=40.0, ecutrho=320.0):
    os.makedirs(os.path.join(run_dir, "tmp"), exist_ok=True)
    a = atoms.copy()
    zmin, zmax = a.positions[:, 2].min(), a.positions[:, 2].max()
    Lz = a.get_cell()[2, 2]
    a.positions[:, 2] += 0.5 * Lz - 0.5 * (zmin + zmax)

    syms = a.get_chemical_symbols()
    species = list(dict.fromkeys(syms))
    nelec = sum(ZVAL[s] for s in syms)
    nbnd = int(round(nelec / 2.0 * 1.12)) + 6

    mag_lines = [f"  starting_magnetization({i}) = {INIT_MAG[el]:.3f}" for i, el in enumerate(species, 1)]
    cell = a.get_cell()
    pos_lines = [f"  {s:2s}  {p[0]:13.8f}  {p[1]:13.8f}  {p[2]:13.8f}" for s, p in zip(syms, a.get_positions())]
    sp_lines  = [f"  {el:2s}  {MASSES[el]:9.4f}  {UPFS[el]}" for el in species]

    inp = f"""&CONTROL
  calculation   = 'scf'
  prefix        = '{prefix}'
  outdir        = './tmp'
  pseudo_dir    = '{PSEUDO_DIR}'
  disk_io       = 'low'
  verbosity     = 'low'
/
&SYSTEM
  ibrav         = 0
  nat           = {len(a)}
  ntyp          = {len(species)}
  nbnd          = {nbnd}
  ecutwfc       = {ecutwfc:.1f}
  ecutrho       = {ecutrho:.1f}
  nspin         = 2
{chr(10).join(mag_lines)}
  occupations   = 'smearing'
  smearing      = 'mv'
  degauss       = 0.020
  vdw_corr      = 'dft-d3'
  dftd3_version = 4
/
&ELECTRONS
  electron_maxstep = 150
  conv_thr         = 2.0d-6
  mixing_mode      = 'plain'
  mixing_beta      = 0.15
  mixing_ndim      = 10
  diagonalization  = 'david'
  diago_david_ndim = 2
/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS angstrom
  {cell[0,0]:13.8f}  {cell[0,1]:13.8f}  {cell[0,2]:13.8f}
  {cell[1,0]:13.8f}  {cell[1,1]:13.8f}  {cell[1,2]:13.8f}
  {cell[2,0]:13.8f}  {cell[2,1]:13.8f}  {cell[2,2]:13.8f}
K_POINTS gamma
ATOMIC_POSITIONS angstrom
{chr(10).join(pos_lines)}
"""
    in_path = os.path.join(run_dir, f"{prefix}.in")
    open(in_path, "w", encoding="utf-8").write(inp)
    return in_path, nelec, nbnd

def run_pw(in_path, out_path, n_mpi=2, n_omp=5):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_omp)
    env["MKL_NUM_THREADS"] = str(n_omp)
    env["OMP_STACKSIZE"] = "256M"
    run_dir = os.path.dirname(in_path)
    cmd = [MPI_EXE, "-n", str(n_mpi), PW_EXE, "-in", os.path.basename(in_path)]
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as fout:
        proc = subprocess.Popen(cmd, stdout=fout, stderr=subprocess.STDOUT, cwd=run_dir, env=env)
        last_it = 0
        while proc.poll() is None:
            time.sleep(10)
            if os.path.exists(out_path):
                txt = open(out_path, errors="ignore").read()
                iters = re.findall(r"iteration #\s*(\d+).*?accuracy\s*<\s*([0-9.E+-]+)", txt, flags=re.S)
                if iters and int(iters[-1][0]) > last_it:
                    last_it = int(iters[-1][0])
                    m_tot = re.findall(r"total magnetization\s*=\s*([-0-9.]+)", txt)
                    m_abs = re.findall(r"absolute magnetization\s*=\s*([-0-9.]+)", txt)
                    m_e   = re.findall(r"total energy\s*=\s*([-0-9.]+)\s+Ry", txt)
                    ms = f" | E={m_e[-1]} Ry | M={m_tot[-1]}/{m_abs[-1]} uB" if (m_tot and m_e) else ""
                    print(f"    [{time.time()-t0:6.1f}s] iter #{last_it:3d} | acc < {iters[-1][1]} Ry{ms}", flush=True)
        rc = proc.wait()
    elapsed = time.time() - t0
    txt = open(out_path, errors="ignore").read()
    conv = "convergence has been achieved" in txt
    m_e   = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    e_ry  = float(m_e[-1]) if m_e else None
    m_tot = re.findall(r"total magnetization\s*=\s*([-0-9.]+)\s+Bohr", txt)
    m_abs = re.findall(r"absolute magnetization\s*=\s*([-0-9.]+)\s+Bohr", txt)
    m_it  = re.search(r"convergence has been achieved in\s+(\d+)\s+iterations", txt)
    m_ef  = re.search(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)
    return {
        "rc": rc, "converged": conv, "elapsed_s": round(elapsed, 1),
        "n_iter": int(m_it.group(1)) if m_it else None,
        "E_Ry": round(e_ry, 6) if e_ry else None,
        "E_eV": round(e_ry * RY_TO_EV, 4) if e_ry else None,
        "E_Fermi_eV": float(m_ef.group(1)) if m_ef else None,
        "M_tot_uB": float(m_tot[-1]) if m_tot else None,
        "M_abs_uB": float(m_abs[-1]) if m_abs else None,
    }

def run_projwfc(prefix, run_dir, syms, n_omp=8):
    inp = f"""&PROJWFC
  prefix = '{prefix}'
  outdir = './tmp'
  ngauss = 0
  degauss = 0.015
  Emin = -15.0
  Emax = 15.0
  DeltaE = 0.05
  filpdos = '{prefix}.pdos'
/
"""
    open(os.path.join(run_dir, "projwfc.in"), "w").write(inp)
    out_p = os.path.join(run_dir, "projwfc.out")
    env = os.environ.copy(); env["OMP_NUM_THREADS"] = str(n_omp); env["MKL_NUM_THREADS"] = str(n_omp)
    t0 = time.time()
    with open(out_p, "w") as fout:
        subprocess.run([PROJWFC_EXE, "-in", "projwfc.in"], stdout=fout, stderr=subprocess.STDOUT, cwd=run_dir, env=env)
    txt = open(out_p, errors="ignore").read()
    low = {}
    for m in re.finditer(r"Atom #\s*(\d+):\s*total charge\s*=\s*([0-9.]+).*?polarization\s*=\s*([-0-9.]+)", txt, flags=re.S):
        idx = int(m.group(1))
        el = syms[idx - 1]
        q = float(m.group(2))
        low[f"{el}{idx}"] = {"q": round(q, 4), "dq": round(q - ZVAL[el], 4), "spin_uB": round(float(m.group(3)), 4)}
    m_sp = re.search(r"Spilling Parameter\s*:\s*([0-9.]+)", txt)
    spilling = float(m_sp.group(1)) if m_sp else None
    # Select active atoms: Ba(47,59), Fe(64,65), Co(66), and all adsorbates (>=67)
    active = {k: v for k, v in low.items() if int(re.search(r"\d+", k).group()) in (47, 59, 64, 65, 66) or int(re.search(r"\d+", k).group()) >= 67}
    print(f"  [projwfc.exe] Done in {time.time()-t0:.1f}s (spilling={spilling}) | active = {active}", flush=True)
    # Remove large tmp scratch directory to keep disk lean while preserving all .pdos files!
    shutil.rmtree(os.path.join(run_dir, "tmp"), ignore_errors=True)
    return active, spilling

# Load existing pilot results (or resume existing batch4 JSON if restarting)
if os.path.exists(OUT_JSON):
    data = json.load(open(OUT_JSON))
else:
    data = json.load(open("dft_pilot/gbrv_pilot_results.json"))

# Clean up pilot tmp folder if still present (PDOS already extracted!)
shutil.rmtree(os.path.join(WORK_DIR, "GS_Ba2La6N_clean", "tmp"), ignore_errors=True)

batch = [
    ("GS_Ba2La6N_N2",     "gs_ba2_n2",    "level1_structures/Fe2Co1_Ba2La6N-VN_N2.xyz"),
    ("GS_Ba2La6N_TS_N2",  "gs_ba2_ts_n2", "level1b_gs_structures/TS_Ba2_N2_cleavage.xyz"),
    ("GS_Ba2La6N_2N",     "gs_ba2_2n",    "level1_structures/Fe2Co1_Ba2La6N-VN_2N.xyz"),
    ("GS_Ba2La6N_N_NH2",  "gs_ba2_n_nh2", "level1_structures/Fe2Co1_Ba2La6N-VN_N_NH2.xyz"),
]

t_batch = time.time()
for key, prefix, xyz_path in batch:
    if key in data["slabs"] and data["slabs"][key].get("converged"):
        print(f"\n[SKIP] {key} already converged (E={data['slabs'][key]['E_eV']} eV)", flush=True)
        continue
    atoms = read(xyz_path)
    rdir = os.path.join(WORK_DIR, key)
    in_p, ne, nb = write_qe_scf(atoms, prefix, rdir)
    out_p = os.path.join(rdir, f"{prefix}.out")
    print(f"\n=== [DFT Batch] {key} ({xyz_path}) | nat={len(atoms)}, nelec={ne}, nbnd={nb} ===", flush=True)
    res = run_pw(in_p, out_p, n_mpi=2, n_omp=5)
    print(f"  >>> {key}: conv={res['converged']} ({res['n_iter']} it, {res['elapsed_s']}s) | E={res['E_eV']} eV | M={res['M_tot_uB']}/{res['M_abs_uB']} uB", flush=True)
    if res["converged"]:
        act, spill = run_projwfc(prefix, rdir, atoms.get_chemical_symbols(), n_omp=8)
        res["lowdin_active"] = act
        res["spilling"] = spill
    data["slabs"][key] = res
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# ---------------------------------------------------------------------------
# Compute exact 523.15 K / 10 bar Real DFT Thermochemistry & MLIP Benchmark!
# ---------------------------------------------------------------------------
g_n2  = data["gas"]["N2"]["E_eV"]
g_h2  = data["gas"]["H2"]["E_eV"]
g_nh3 = data["gas"]["NH3"]["E_eV"]
raw_dG = 2*(g_nh3 + G_CORR_GAS_523["NH3"]) - (g_n2 + G_CORR_GAS_523["N2"]) - 3*(g_h2 + G_CORR_GAS_523["H2"])
n2_shift = raw_dG - NIST_dG_523_10BAR
mu_N2  = g_n2  + G_CORR_GAS_523["N2"]  + n2_shift
mu_H2  = g_h2  + G_CORR_GAS_523["H2"]
mu_NH3 = g_nh3 + G_CORR_GAS_523["NH3"]

sl = data["slabs"]
if all(k in sl and sl[k].get("converged") for k in ("GS_Ba2La6N_clean", "GS_Ba2La6N_N2", "GS_Ba2La6N_TS_N2", "GS_Ba2La6N_2N", "GS_Ba2La6N_N_NH2")):
    E0   = sl["GS_Ba2La6N_clean"]["E_eV"]
    En2  = sl["GS_Ba2La6N_N2"]["E_eV"]
    Ets  = sl["GS_Ba2La6N_TS_N2"]["E_eV"]
    E2n  = sl["GS_Ba2La6N_2N"]["E_eV"]
    Enh2 = sl["GS_Ba2La6N_N_NH2"]["E_eV"]

    G_N2_dft    = (En2  + G_CORR_ADS_523["N2"])    - (E0 + mu_N2)
    G_2N_dft    = (E2n  + G_CORR_ADS_523["2N"])    - (E0 + mu_N2)
    G_NNH2_dft  = (Enh2 + G_CORR_ADS_523["N_NH2"]) - (E0 + mu_N2 + 1.0 * mu_H2)
    Ea_N2_dft   = Ets - En2
    dE_cleav    = E2n - En2

    # Unshifted raw PBE-D3(BJ) values as well (for full transparency!)
    mu_N2_raw = g_n2 + G_CORR_GAS_523["N2"]
    summary = {
        "n2_nist_shift_eV": round(n2_shift, 4),
        "calibrated_523K_10bar_eV": {
            "G_N2":     round(G_N2_dft, 3),
            "G_2N":     round(G_2N_dft, 3),
            "G_N_NH2":  round(G_NNH2_dft, 3),
            "Ea_N2_cleavage_eV": round(Ea_N2_dft, 3),
            "dE_N2_cleavage_eV": round(dE_cleav, 3),
        },
        "raw_unshifted_523K_10bar_eV": {
            "G_N2":     round((En2  + G_CORR_ADS_523["N2"])    - (E0 + mu_N2_raw), 3),
            "G_2N":     round((E2n  + G_CORR_ADS_523["2N"])    - (E0 + mu_N2_raw), 3),
            "G_N_NH2":  round((Enh2 + G_CORR_ADS_523["N_NH2"]) - (E0 + mu_N2_raw + mu_H2), 3),
        },
        "spin_evolution_uB": {
            "clean":    [sl["GS_Ba2La6N_clean"]["M_tot_uB"], sl["GS_Ba2La6N_clean"]["M_abs_uB"]],
            "N2":       [sl["GS_Ba2La6N_N2"]["M_tot_uB"],    sl["GS_Ba2La6N_N2"]["M_abs_uB"]],
            "TS_N2":    [sl["GS_Ba2La6N_TS_N2"]["M_tot_uB"], sl["GS_Ba2La6N_TS_N2"]["M_abs_uB"]],
            "2N":       [sl["GS_Ba2La6N_2N"]["M_tot_uB"],    sl["GS_Ba2La6N_2N"]["M_abs_uB"]],
            "N_NH2":    [sl["GS_Ba2La6N_N_NH2"]["M_tot_uB"], sl["GS_Ba2La6N_N_NH2"]["M_abs_uB"]],
        },
        "comparison_table_523K_eV": {
            "G_N2":            {"QE_DFT_PBE_D3": round(G_N2_dft, 3),   "MACE_OMAT0": -0.21, "MACE_MPA0": -0.03},
            "G_2N":            {"QE_DFT_PBE_D3": round(G_2N_dft, 3),   "MACE_OMAT0": -0.81, "MACE_MPA0": +0.28},
            "G_N_NH2":         {"QE_DFT_PBE_D3": round(G_NNH2_dft, 3), "MACE_OMAT0": -0.86, "MACE_MPA0": -1.31},
            "Ea_N2_cleavage":  {"QE_DFT_PBE_D3": round(Ea_N2_dft, 3),  "MACE_OMAT0": +1.05, "MACE_MPA0": +0.81},
            "dE_N2_cleavage":  {"QE_DFT_PBE_D3": round(dE_cleav, 3),   "MACE_OMAT0": -0.63, "MACE_MPA0": -0.98},
        },
        "total_batch_elapsed_min": round((time.time() - t_batch) / 60.0, 1),
    }
    data["dft_vs_mlip_summary"] = summary
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("\n================ REAL SPIN-POLARIZED DFT vs MLIP SUMMARY (523 K, 10 bar) ================")
    for metric, vals in summary["comparison_table_523K_eV"].items():
        print(f"  {metric:16s} | REAL DFT (QE PBE-D3) = {vals['QE_DFT_PBE_D3']:+6.3f} eV | OMAT-0 = {vals['MACE_OMAT0']:+6.2f} eV | MPA-0 = {vals['MACE_MPA0']:+6.2f} eV")
    print("  Spin trajectory (M_tot / M_abs uB):", summary["spin_evolution_uB"])
    print(f"Saved complete results to {OUT_JSON} in {summary['total_batch_elapsed_min']} min!", flush=True)
