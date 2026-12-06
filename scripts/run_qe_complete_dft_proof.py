"""
Level 2C — Completing the Full 8-Point Spin-Polarized Plane-Wave DFT Proof
(Quantum ESPRESSO 7.5 + 100% GBRV USPP + PBE-D3(BJ), 40/320 Ry, K=gamma, nspin=2)

Reuses the 4 already-converged slabs (GS_Ba2La6N_clean, _N2, _TS_N2, _N_NH2) and
3 gases (N2, H2, NH3) from dft_pilot/gbrv_batch4_results.json, then runs SCF + projwfc.exe
for the remaining 4 critical slabs:
  1. GS_Ba2La6N_2N      (damped mixing_beta=0.07, mixing_ndim=12, Fe=0.35/Co=0.08 -> stops spin sloshing!)
  2. Undoped_LaN_clean  (Fe2Co1@LaN-VN clean — direct electronic/PDOS comparison vs Ba2La6N-VN!)
  3. Undoped_LaN_2N     (Fe2Co1@LaN-VN 2*N   — damped beta=0.10, direct nitride depth comparison!)
  4. Undoped_LaN_N_NH2  (Fe2Co1@LaN-VN *N+*NH2 — decisive real-DFT proof of Ba2+ de-poisoning!)

Saves incrementally after EVERY point to dft_pilot/gbrv_full_dft_results.json and cleans
large tmp/ wfc scratch after projwfc.exe finishes (preserving all .pdos files and logs).
"""
import json
import math
import os
import re
import shutil
import subprocess
import time
from ase.io import read

RY_TO_EV    = 13.605693122994
kB          = 8.617333262e-5
T_OP        = 523.15
PW_EXE      = os.path.abspath(r"qe_win\bin\pw.exe")
PROJWFC_EXE = os.path.abspath(r"qe_win\bin\projwfc.exe")
MPI_EXE     = os.path.abspath(r"qe_win\bin\mpiexec.exe")
PSEUDO_DIR  = os.path.abspath(r"dft_pilot\pseudos").replace(os.sep, "/")
WORK_DIR    = os.path.abspath(r"dft_pilot\gbrv_runs")
OUT_JSON    = os.path.abspath(r"dft_pilot\gbrv_full_dft_results.json")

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

G_CORR_GAS_523 = {
    "N2":  -0.825 + kB * T_OP * math.log(2.475),
    "H2":  -0.372 + kB * T_OP * math.log(7.425),
    "NH3": -0.055 + kB * T_OP * math.log(0.100),
}
G_CORR_ADS_523 = {"N2": -0.07, "2N": -0.04, "N_NH2": 0.46}
NIST_dG_523_10BAR = -0.370

def write_qe_scf(atoms, prefix, run_dir, mix_beta=0.12, mix_ndim=12, init_fe=0.50, init_co=0.40, maxstep=180):
    tmp_p = os.path.join(run_dir, "tmp")
    shutil.rmtree(tmp_p, ignore_errors=True)
    os.makedirs(tmp_p, exist_ok=True)
    a = atoms.copy()
    zmin, zmax = a.positions[:, 2].min(), a.positions[:, 2].max()
    Lz = a.get_cell()[2, 2]
    a.positions[:, 2] += 0.5 * Lz - 0.5 * (zmin + zmax)

    syms = a.get_chemical_symbols()
    species = list(dict.fromkeys(syms))
    nelec = sum(ZVAL[s] for s in syms)
    nbnd = int(round(nelec / 2.0 * 1.12)) + 6

    init_mag = {"La": 0.0, "Ba": 0.0, "Fe": init_fe, "Co": init_co, "N": 0.0, "H": 0.0}
    mag_lines = [f"  starting_magnetization({i}) = {init_mag[el]:.3f}" for i, el in enumerate(species, 1)]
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
  ecutwfc       = 40.0
  ecutrho       = 320.0
  nspin         = 2
{chr(10).join(mag_lines)}
  occupations   = 'smearing'
  smearing      = 'mv'
  degauss       = 0.020
  vdw_corr      = 'dft-d3'
  dftd3_version = 4
/
&ELECTRONS
  electron_maxstep = {maxstep}
  conv_thr         = 2.0d-6
  mixing_mode      = 'plain'
  mixing_beta      = {mix_beta:.3f}
  mixing_ndim      = {mix_ndim}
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
    active = {k: v for k, v in low.items() if int(re.search(r"\d+", k).group()) in (40, 47, 59, 64, 65, 66) or int(re.search(r"\d+", k).group()) >= 67}
    print(f"  [projwfc.exe] Done in {time.time()-t0:.1f}s (spilling={spilling}) | active = {active}", flush=True)
    shutil.rmtree(os.path.join(run_dir, "tmp"), ignore_errors=True)
    return active, spilling

# Initialize from existing batch4 JSON (or resume full JSON)
if os.path.exists(OUT_JSON):
    data = json.load(open(OUT_JSON))
else:
    data = json.load(open("dft_pilot/gbrv_batch4_results.json"))

# Remaining 4 jobs: damped GS_Ba2La6N_2N + 3 undoped LaN-VN controls!
jobs = [
    ("GS_Ba2La6N_2N",     "gs_ba2_2n",     "level1_structures/Fe2Co1_Ba2La6N-VN_2N.xyz",   0.07, 12, 0.35, 0.08, 180),
    ("Undoped_LaN_clean", "und_lan_clean", "level1_structures/Fe2Co1_LaN-VN_clean.xyz",    0.12, 12, 0.50, 0.40, 160),
    ("Undoped_LaN_2N",    "und_lan_2n",    "level1_structures/Fe2Co1_LaN-VN_2N.xyz",       0.09, 12, 0.35, 0.10, 180),
    ("Undoped_LaN_N_NH2", "und_lan_n_nh2", "level1_structures/Fe2Co1_LaN-VN_N_NH2.xyz",    0.12, 12, 0.45, 0.20, 160),
]

t_all = time.time()
for key, prefix, xyz_path, beta, ndim, mfe, mco, maxst in jobs:
    if key in data["slabs"] and data["slabs"][key].get("converged"):
        print(f"\n[SKIP] {key} already converged (E={data['slabs'][key]['E_eV']} eV)", flush=True)
        continue
    atoms = read(xyz_path)
    rdir = os.path.join(WORK_DIR, key)
    in_p, ne, nb = write_qe_scf(atoms, prefix, rdir, mix_beta=beta, mix_ndim=ndim, init_fe=mfe, init_co=mco, maxstep=maxst)
    out_p = os.path.join(rdir, f"{prefix}.out")
    print(f"\n=== [DFT Proof] {key} ({xyz_path}) | nat={len(atoms)}, nelec={ne}, nbnd={nb}, beta={beta} ===", flush=True)
    res = run_pw(in_p, out_p, n_mpi=2, n_omp=5)
    print(f"  >>> {key}: conv={res['converged']} ({res['n_iter']} it, {res['elapsed_s']}s) | E={res['E_eV']} eV | M={res['M_tot_uB']}/{res['M_abs_uB']} uB", flush=True)
    if res["converged"]:
        act, spill = run_projwfc(prefix, rdir, atoms.get_chemical_symbols(), n_omp=8)
        res["lowdin_active"] = act
        res["spilling"] = spill
    else:
        # Clean scratch even if failed to keep disk safe
        shutil.rmtree(os.path.join(rdir, "tmp"), ignore_errors=True)
    data["slabs"][key] = res
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# ---------------------------------------------------------------------------
# Compute Complete Side-by-Side Real Spin-Polarized DFT Comparison!
# ---------------------------------------------------------------------------
g_n2  = data["gas"]["N2"]["E_eV"]
g_h2  = data["gas"]["H2"]["E_eV"]
g_nh3 = data["gas"]["NH3"]["E_eV"]
raw_dG = 2*(g_nh3 + G_CORR_GAS_523["NH3"]) - (g_n2 + G_CORR_GAS_523["N2"]) - 3*(g_h2 + G_CORR_GAS_523["H2"])
n2_shift = raw_dG - NIST_dG_523_10BAR
mu_N2  = g_n2  + G_CORR_GAS_523["N2"]  + n2_shift
mu_H2  = g_h2  + G_CORR_GAS_523["H2"]
mu_N2_raw = g_n2 + G_CORR_GAS_523["N2"]

sl = data["slabs"]
def get_e(k):
    return sl[k]["E_eV"] if (k in sl and sl[k].get("converged")) else None

E_ba_cl, E_ba_n2, E_ba_ts, E_ba_2n, E_ba_nh2 = [get_e(k) for k in ("GS_Ba2La6N_clean", "GS_Ba2La6N_N2", "GS_Ba2La6N_TS_N2", "GS_Ba2La6N_2N", "GS_Ba2La6N_N_NH2")]
E_un_cl, E_un_2n, E_un_nh2 = [get_e(k) for k in ("Undoped_LaN_clean", "Undoped_LaN_2N", "Undoped_LaN_N_NH2")]

summary = {"n2_nist_shift_eV": round(n2_shift, 4), "Ba2La6N_VN": {}, "Undoped_LaN_VN": {}, "Ba_depoisoning_shift_eV": {}, "elapsed_min": round((time.time()-t_all)/60.0, 1)}
if E_ba_cl and E_ba_n2:
    summary["Ba2La6N_VN"]["G_N2"] = round((E_ba_n2 + G_CORR_ADS_523["N2"]) - (E_ba_cl + mu_N2), 3)
if E_ba_n2 and E_ba_ts:
    summary["Ba2La6N_VN"]["Ea_N2_cleavage"] = round(E_ba_ts - E_ba_n2, 3)
if E_ba_cl and E_ba_2n:
    summary["Ba2La6N_VN"]["G_2N"] = round((E_ba_2n + G_CORR_ADS_523["2N"]) - (E_ba_cl + mu_N2), 3)
    if E_ba_n2:
        summary["Ba2La6N_VN"]["dE_N2_cleavage"] = round(E_ba_2n - E_ba_n2, 3)
if E_ba_cl and E_ba_nh2:
    summary["Ba2La6N_VN"]["G_N_NH2"] = round((E_ba_nh2 + G_CORR_ADS_523["N_NH2"]) - (E_ba_cl + mu_N2 + mu_H2), 3)

if E_un_cl and E_un_2n:
    summary["Undoped_LaN_VN"]["G_2N"] = round((E_un_2n + G_CORR_ADS_523["2N"]) - (E_un_cl + mu_N2), 3)
if E_un_cl and E_un_nh2:
    summary["Undoped_LaN_VN"]["G_N_NH2"] = round((E_un_nh2 + G_CORR_ADS_523["N_NH2"]) - (E_un_cl + mu_N2 + mu_H2), 3)

if "G_2N" in summary["Ba2La6N_VN"] and "G_2N" in summary["Undoped_LaN_VN"]:
    summary["Ba_depoisoning_shift_eV"]["dG_2N_Ba_minus_Undoped"] = round(summary["Ba2La6N_VN"]["G_2N"] - summary["Undoped_LaN_VN"]["G_2N"], 3)
if "G_N_NH2" in summary["Ba2La6N_VN"] and "G_N_NH2" in summary["Undoped_LaN_VN"]:
    summary["Ba_depoisoning_shift_eV"]["dG_N_NH2_Ba_minus_Undoped"] = round(summary["Ba2La6N_VN"]["G_N_NH2"] - summary["Undoped_LaN_VN"]["G_N_NH2"], 3)

data["full_dft_summary"] = summary
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print("\n================ COMPLETE 8-POINT REAL SPIN-POLARIZED DFT SUMMARY ================")
print("  Ba2La6N-VN (523 K, 10 bar):", summary["Ba2La6N_VN"])
print("  Undoped LaN-VN (523 K):    ", summary["Undoped_LaN_VN"])
print("  EXACT DFT Ba2+ DE-POISONING SHIFT (shift-independent!):", summary["Ba_depoisoning_shift_eV"])
print(f"Saved complete results to {OUT_JSON} in {summary['elapsed_min']} min!", flush=True)
