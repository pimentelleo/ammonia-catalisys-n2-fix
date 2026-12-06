"""
Level 2A (Optimized Production Pilot):
100% Unified GBRV Ultrasoft Pseudopotentials (Garrity-Bennett-Rabe-Vanderbilt, Comput. Mater. Sci. 2014)
+ Quantum ESPRESSO 7.5 (Intel MKL + MS-MPI: 2 MPI x 5 OpenMP = 10 cores, ~3.2 GB RAM total!)
+ Spin-Polarized PBE-D3(BJ) (ecutwfc = 40 Ry, ecutrho = 320 Ry, K_POINTS gamma, nspin = 2).

Runs:
  1. Gas-phase calibration (N2, H2, NH3) at 40/320 Ry
  2. Full SCF convergence of GS Fe2Co1@Ba2La6N-VN (clean, 66 atoms, 554 e-, nspin=2)
     WITH disk_io='low' so we can IMMEDIATELY extract per-atom Löwdin charges,
     exact atomic magnetic moments (Fe1, Fe2, Co, Ba, La, N), and orbital-resolved PDOS via projwfc.exe!
"""
import json
import os
import re
import subprocess
import time
import numpy as np
from ase.build import molecule
from ase.io import read

RY_TO_EV = 13.605693122994
PW_EXE      = os.path.abspath(r"qe_win\bin\pw.exe")
PROJWFC_EXE = os.path.abspath(r"qe_win\bin\projwfc.exe")
MPI_EXE     = os.path.abspath(r"qe_win\bin\mpiexec.exe")
PSEUDO_DIR  = os.path.abspath(r"dft_pilot\pseudos").replace(os.sep, "/")
WORK_DIR    = os.path.abspath(r"dft_pilot\gbrv_runs")
os.makedirs(WORK_DIR, exist_ok=True)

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

def write_qe_scf(atoms, prefix, run_dir, is_slab=True, ecutwfc=40.0, ecutrho=320.0, nspin=2, disk_io="none"):
    os.makedirs(os.path.join(run_dir, "tmp"), exist_ok=True)
    a = atoms.copy()
    if is_slab:
        # Center slab cleanly in z within Lz = 22.0 A
        zmin, zmax = a.positions[:, 2].min(), a.positions[:, 2].max()
        Lz = a.get_cell()[2, 2]
        a.positions[:, 2] += 0.5 * Lz - 0.5 * (zmin + zmax)

    syms = a.get_chemical_symbols()
    species = list(dict.fromkeys(syms))
    nelec = sum(ZVAL[s] for s in syms)
    nbnd = int(round(nelec / 2.0 * 1.12)) + 6 if is_slab else int(nelec // 2 + 6)

    mag_lines = [f"  starting_magnetization({i}) = {INIT_MAG[el]:.3f}" for i, el in enumerate(species, 1)] if nspin == 2 else []
    occ_sys = "  occupations = 'smearing'\n  smearing = 'mv'\n  degauss = 0.020" if is_slab else "  occupations = 'smearing'\n  smearing = 'gauss'\n  degauss = 0.005"
    mix_beta = 0.15 if is_slab else 0.40

    cell = a.get_cell()
    pos_lines = [f"  {s:2s}  {p[0]:13.8f}  {p[1]:13.8f}  {p[2]:13.8f}" for s, p in zip(syms, a.get_positions())]
    sp_lines  = [f"  {el:2s}  {MASSES[el]:9.4f}  {UPFS[el]}" for el in species]

    inp = f"""&CONTROL
  calculation   = 'scf'
  prefix        = '{prefix}'
  outdir        = './tmp'
  pseudo_dir    = '{PSEUDO_DIR}'
  disk_io       = '{disk_io}'
  verbosity     = 'low'
/
&SYSTEM
  ibrav         = 0
  nat           = {len(a)}
  ntyp          = {len(species)}
  nbnd          = {nbnd}
  ecutwfc       = {ecutwfc:.1f}
  ecutrho       = {ecutrho:.1f}
  nspin         = {nspin}
{chr(10).join(mag_lines)}
{occ_sys}
  vdw_corr      = 'dft-d3'
  dftd3_version = 4
/
&ELECTRONS
  electron_maxstep = 150
  conv_thr         = 1.0d-6
  mixing_mode      = 'plain'
  mixing_beta      = {mix_beta}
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

def run_pw(in_path, out_path, n_mpi=2, n_omp=5, verbose_progress=False):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_omp)
    env["MKL_NUM_THREADS"] = str(n_omp)
    env["OMP_STACKSIZE"] = "256M"
    run_dir = os.path.dirname(in_path)
    cmd = [MPI_EXE, "-n", str(n_mpi), PW_EXE, "-in", os.path.basename(in_path)] if n_mpi > 1 else [PW_EXE, "-in", os.path.basename(in_path)]
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as fout:
        proc = subprocess.Popen(cmd, stdout=fout, stderr=subprocess.STDOUT, cwd=run_dir, env=env)
        last_it = 0
        while proc.poll() is None:
            time.sleep(6 if verbose_progress else 0.5)
            if verbose_progress and os.path.exists(out_path):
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
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    e_ry = float(m_e[-1]) if m_e else None
    m_ram = re.search(r"Estimated total dynamical RAM\s*>\s*([0-9.]+\s*\w+)", txt) or re.search(r"Estimated max dynamical RAM per process\s*>\s*([0-9.]+\s*\w+)", txt)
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
        "est_RAM": m_ram.group(1) if m_ram else None,
        "M_tot_uB": float(m_tot[-1]) if m_tot else None,
        "M_abs_uB": float(m_abs[-1]) if m_abs else None,
    }

def run_projwfc(prefix, run_dir, n_omp=8):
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
    in_p = os.path.join(run_dir, "projwfc.in")
    out_p = os.path.join(run_dir, "projwfc.out")
    open(in_p, "w").write(inp)
    env = os.environ.copy(); env["OMP_NUM_THREADS"] = str(n_omp); env["MKL_NUM_THREADS"] = str(n_omp)
    t0 = time.time()
    with open(out_p, "w") as fout:
        subprocess.run([PROJWFC_EXE, "-in", "projwfc.in"], stdout=fout, stderr=subprocess.STDOUT, cwd=run_dir, env=env)
    txt = open(out_p, errors="ignore").read()
    # Parse Löwdin charges & spin polarization for the active atoms (Fe1=64, Fe2=65, Co=66, Ba=47,59 in 1-based QE!)
    lowdin = {}
    for m in re.finditer(r"Atom #\s*(\d+):\s*total charge\s*=\s*([0-9.]+).*?polarization\s*=\s*([-0-9.]+)", txt, flags=re.S):
        lowdin[int(m.group(1))] = {"q": float(m.group(2)), "spin_uB": float(m.group(3))}
    print(f"  [projwfc.exe] Done in {time.time()-t0:.1f}s! Parsed {len(lowdin)} atoms.", flush=True)
    return lowdin

res_all = {"settings": {"xc": "PBE-D3(BJ)", "pp": "100% GBRV USPP", "ecutwfc_Ry": 40.0, "ecutrho_Ry": 320.0, "kpoints": "gamma"}, "gas": {}, "slabs": {}}

print("=== [1] Gas-phase GBRV PBE-D3(BJ) (40/320 Ry) ===", flush=True)
for gname in ["N2", "H2", "NH3"]:
    m = molecule(gname); m.set_cell([12.0, 12.0, 12.0]); m.center(); m.set_pbc([True, True, True])
    rd = os.path.join(WORK_DIR, f"gas_{gname}")
    inp, _, _ = write_qe_scf(m, f"gas_{gname}", rd, is_slab=False, nspin=1, disk_io="none")
    r = run_pw(inp, os.path.join(rd, f"gas_{gname}.out"), n_mpi=1, n_omp=8, verbose_progress=False)
    res_all["gas"][gname] = r
    print(f"  {gname:4s} | conv={r['converged']} ({r['n_iter']} it) | E={r['E_eV']:10.4f} eV | t={r['elapsed_s']}s", flush=True)

dE_g = 2*res_all["gas"]["NH3"]["E_eV"] - res_all["gas"]["N2"]["E_eV"] - 3*res_all["gas"]["H2"]["E_eV"]
res_all["gas"]["dE_rxn_eV"] = round(dE_g, 4)
print(f"  >>> GBRV PBE-D3(BJ) dE_elec(N2+3H2->2NH3) = {dE_g:+.4f} eV", flush=True)

print("\n=== [2] Pilot Slab #1: GS Fe2Co1@Ba2La6N-VN (clean, 66 atoms, 100% GBRV, 2 MPI x 5 OMP) ===", flush=True)
slab = read("level1_structures/Fe2Co1_Ba2La6N-VN_clean.xyz")
rd = os.path.join(WORK_DIR, "GS_Ba2La6N_clean")
inp, ne, nb = write_qe_scf(slab, "gs_ba2_clean", rd, is_slab=True, nspin=2, disk_io="low")
print(f"  nat={len(slab)}, nelec={ne}, nbnd={nb}, 40/320 Ry, mixing='plain' beta=0.15, 2 MPI x 5 OMP", flush=True)
r_s = run_pw(inp, os.path.join(rd, "gs_ba2_clean.out"), n_mpi=2, n_omp=5, verbose_progress=True)
res_all["slabs"]["GS_Ba2La6N_clean"] = r_s
print(f"  >>> CONVERGED={r_s['converged']} ({r_s['n_iter']} it, {r_s['elapsed_s']}s) | E={r_s['E_eV']} eV | M_tot={r_s['M_tot_uB']} uB, M_abs={r_s['M_abs_uB']} uB | RAM={r_s['est_RAM']}", flush=True)

if r_s["converged"]:
    low = run_projwfc("gs_ba2_clean", rd, n_omp=8)
    # 1-based indices: 47=Ba1, 59=Ba2, 64=Fe1, 65=Fe2, 66=Co
    syms = slab.get_chemical_symbols()
    key_atoms = {f"{syms[i-1]}{i}": low[i] for i in (47, 59, 64, 65, 66) if i in low}
    res_all["slabs"]["GS_Ba2La6N_clean"]["lowdin_key_atoms"] = key_atoms
    print("  >>> REAL DFT Atomic Magnetic Moments & Löwdin Charges:", key_atoms, flush=True)

with open("dft_pilot/gbrv_pilot_results.json", "w", encoding="utf-8") as f:
    json.dump(res_all, f, indent=2)
print("Saved dft_pilot/gbrv_pilot_results.json!", flush=True)
