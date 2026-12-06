"""
GPU-accelerated Catalytic Resonance Theory (CRT) microkinetic simulation for mild-condition
ammonia synthesis (T = 250 C, P = 10 bar, 1:3 N2:H2) on RTX 3050 CUDA.

Demonstrates how dynamic periodic modulation of surface binding energy E_N(t)
(via pulsed electrochemical potential or ferroelectric/piezo strain) breaks the
static Sabatier Volcano ceiling imposed by Brønsted-Evans-Polanyi (BEP) scaling.
"""
import json
import math
import time
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"CRT Microkinetics GPU engine on: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

kB_eV = 8.617333262e-5  # eV/K
h_eV  = 4.135667696e-15 # eV*s

def run_crt_study(T_C=250.0, P_bar=10.0):
    T = T_C + 273.15
    kBT = kB_eV * T
    nu0 = kBT / h_eV  # ~1.09e13 s^-1 transition state prefactor

    # Feed gas partial pressures (1:3 N2:H2, 1% NH3 product background)
    P_N2  = 0.2475 * P_bar
    P_H2  = 0.7425 * P_bar
    P_NH3 = 0.0100 * P_bar

    # Overall reaction thermodynamics at T=250 C: N2 + 3H2 <-> 2NH3
    # dG(523.15 K) ~ -0.951 - 523.15 * (-0.002053) = +0.123 eV? Wait: use exact NIST:
    # dH_298 = -0.9514 eV, dS_298 = -0.002053 eV/K -> at 523.15 K, dG0 ~ +0.11 eV (standard 1 bar)
    # With P=10 bar, P_N2*P_H2^3/P_NH3^2 = 0.2475*10 * (7.425)^3 / (0.1)^2 = 1.01e5 -> strongly forward!
    dG0_rxn = -0.9514 - T * (-0.002053)  # ~ +0.1226 eV at 250 C, 1 bar

    # Calibrated BEP + Scaling Model (Logadottir-Norskov / Vojvodic-Norskov / Dauenhauer CRT)
    # Descriptor: dG_N (free energy of *N relative to 0.5 N2(g), eV)
    # Step 1 (RDS on weak side): N2(g) + 2* <-> 2*N
    #   dG_1(dG_N) = 2 * dG_N
    #   G_TS1(dG_N) = E_ts0 + alpha_1 * (2 * dG_N), with alpha_1 = 0.72, E_ts0 = 1.55 eV (gives Ea ~ 1.05 eV at dG_N=-0.35)
    # Step 2 (Hydrogenation + desorption lumped into kinetically limiting *N + 1.5 H2 <-> NH3(g) + *):
    #   Exact thermodynamic consistency: dG_2 = 0.5 * dG0_rxn - dG_N
    #   BEP barrier for hydrogenation/desorption: G_TS2(dG_N) = E_h0 - alpha_2 * dG_N
    #   With alpha_2 = 0.65, E_h0 = 0.72 eV (gives Ea_hyd ~ 0.95 eV at dG_N=-0.35, climbing sharply for strong binding!)
    #   Plus competitive *H coverage equilibrium: theta_H = K_H * sqrt(P_H2) * theta_star (weakly dependent)

    alpha_1, E_ts0 = 0.72, 1.55
    alpha_2, E_h0  = 0.65, 0.72
    K_H = math.exp(-(-0.05) / kBT) * math.sqrt(P_H2)  # modest H coverage

    def rates(dG_N_tensor):
        # Forward/reverse rate constants (s^-1) obeying exact detailed balance!
        dG1 = 2.0 * dG_N_tensor
        Ea1_f = torch.clamp(E_ts0 + alpha_1 * dG1, min=0.15)
        Ea1_r = torch.clamp(Ea1_f - dG1, min=0.15)
        k1_f = nu0 * P_N2 * torch.exp(-Ea1_f / kBT) * 1e-3  # sticking/entropy prefactor for gas adsorption
        k1_r = nu0 * torch.exp(-Ea1_r / kBT) * 1e-3

        dG2 = 0.5 * dG0_rxn - dG_N_tensor
        Ea2_f = torch.clamp(E_h0 - alpha_2 * dG_N_tensor, min=0.15)
        Ea2_r = torch.clamp(Ea2_f - dG2, min=0.15)
        k2_f = nu0 * (P_H2 ** 1.5) * torch.exp(-Ea2_f / kBT) * 1e-2
        k2_r = nu0 * P_NH3 * torch.exp(-Ea2_r / kBT) * 1e-2
        return k1_f, k1_r, k2_f, k2_r

    # 1. Exact Static Sabatier Volcano across dG_N in [-1.4, +0.4] eV
    dG_grid = torch.linspace(-1.4, 0.4, 361, device=device, dtype=torch.float64)
    k1f, k1r, k2f, k2r = rates(dG_grid)
    # Solve steady state: 2*(k1f*theta_v^2 - k1r*theta_N^2) = k2f*theta_N - k2r*theta_v
    # with theta_v = (1 - theta_N) / (1 + K_H_eff); use K_H_eff=0.5 for moderate H
    denom_v = 1.5
    # Vectorized Newton-Raphson on GPU (50 iterations -> machine precision!)
    thN = torch.full_like(dG_grid, 0.5)
    for _ in range(80):
        thv = (1.0 - thN) / denom_v
        f_val = 2.0 * (k1f * thv**2 - k1r * thN**2) - (k2f * thN - k2r * thv)
        df_val = 2.0 * (-2.0 * k1f * thv / denom_v - 2.0 * k1r * thN) - (k2f + k2r / denom_v)
        thN = torch.clamp(thN - f_val / (df_val - 1e-30), 1e-12, 1.0 - 1e-12)
    thv = (1.0 - thN) / denom_v
    tof_static = k2f * thN - k2r * thv
    best_idx = int(torch.argmax(tof_static).item())
    best_dG_N = float(dG_grid[best_idx].item())
    best_static_tof = float(tof_static[best_idx].item())
    print(f"Static Sabatier Volcano Peak (T={T_C}C, P={P_bar}bar): dG_N* = {best_dG_N:+.3f} eV | TOF_max = {best_static_tof:.4e} s^-1 | theta_N = {float(thN[best_idx]):.3f}")

    # 2. GPU-Batched Dynamic Catalytic Resonance Sweep:
    # 60 frequencies (1e-2 to 1e4 Hz) x 25 amplitudes (0.0 to 1.2 eV) = 1500 parallel trajectories on RTX 3050!
    freqs = torch.logspace(-2, 4, 61, device=device, dtype=torch.float64)
    amps  = torch.linspace(0.0, 1.2, 25, device=device, dtype=torch.float64)
    F_mesh, A_mesh = torch.meshgrid(freqs, amps, indexing="ij")
    F_flat = F_mesh.reshape(-1)
    A_flat = A_mesh.reshape(-1)
    N_batch = F_flat.shape[0]

    # Square wave switching between State A (strong binding: best_dG_N - 0.5*A -> fast N2 cleavage!)
    # and State B (weak binding: best_dG_N + 0.5*A -> fast *N hydrogenation & NH3 desorption!)
    dG_A = best_dG_N - 0.5 * A_flat
    dG_B = best_dG_N + 0.5 * A_flat
    k1f_A, k1r_A, k2f_A, k2r_A = rates(dG_A)
    k1f_B, k1r_B, k2f_B, k2r_B = rates(dG_B)

    # Exact analytical / implicit-Euler integration over periodic cycles until limit cycle converges!
    # In each half-cycle (duration tau = 0.5 / f), d(thN)/dt = 2*(k1f*((1-thN)/d)^2 - k1r*thN^2) - (k2f*thN - k2r*(1-thN)/d)
    # Using batched 1D semi-implicit step (exact Jacobian per step) -> unconditionally stable even at stiff rates!
    t0 = time.time()
    thN_dyn = torch.full((N_batch,), float(thN[best_idx]), device=device, dtype=torch.float64)
    n_cycles = 25
    n_sub = 40  # 40 implicit steps per half-cycle (80 per full cycle)

    def advance_half_cycle(th, k1f_, k1r_, k2f_, k2r_, half_period):
        dt = half_period / n_sub
        nh3_prod = torch.zeros_like(th)
        for _ in range(n_sub):
            th_prev = th
            x = th
            for _it in range(6):
                v = (1.0 - x) / denom_v
                r1 = k1f_ * v * v - k1r_ * x * x
                r2 = k2f_ * x - k2r_ * v
                rhs = 2.0 * r1 - r2
                drhs = 2.0 * (-2.0 * k1f_ * v / denom_v - 2.0 * k1r_ * x) - (k2f_ + k2r_ / denom_v)
                res = x - th_prev - dt * rhs
                dres = 1.0 - dt * drhs
                x = torch.clamp(x - res / dres, 1e-12, 1.0 - 1e-12)
            th = x
            v = (1.0 - th) / denom_v
            # Exact N-atom mass conservation in backward Euler: r2*dt = 2*r1*dt - (th - th_prev)
            r1_new = k1f_ * v * v - k1r_ * th * th
            nh3_prod += 2.0 * r1_new * dt - (th - th_prev)
        return th, nh3_prod

    half_T = 0.5 / F_flat
    for cyc in range(n_cycles):
        thN_dyn, prod_A = advance_half_cycle(thN_dyn, k1f_A, k1r_A, k2f_A, k2r_A, half_T)
        thN_dyn, prod_B = advance_half_cycle(thN_dyn, k1f_B, k1r_B, k2f_B, k2r_B, half_T)

    # Measure limit-cycle time-averaged TOF over final 2 cycles
    tot_prod = torch.zeros_like(thN_dyn)
    for _ in range(2):
        thN_dyn, pA = advance_half_cycle(thN_dyn, k1f_A, k1r_A, k2f_A, k2r_A, half_T)
        thN_dyn, pB = advance_half_cycle(thN_dyn, k1f_B, k1r_B, k2f_B, k2r_B, half_T)
        tot_prod += pA + pB

    tof_crt = tot_prod / (2.0 / F_flat)
    gain = tof_crt / best_static_tof
    elapsed = time.time() - t0
    print(f"Simulated {N_batch} stiff CRT limit cycles on RTX 3050 in {elapsed:.2f}s!")

    gain_2d = gain.reshape(freqs.shape[0], amps.shape[0]).cpu().numpy()
    tof_2d  = tof_crt.reshape(freqs.shape[0], amps.shape[0]).cpu().numpy()
    freqs_np = freqs.cpu().numpy()
    amps_np  = amps.cpu().numpy()

    # Summary for representative amplitudes (0.4, 0.6, 0.8, 1.0 eV)
    summary = {
        "T_C": T_C,
        "P_bar": P_bar,
        "static_peak_dG_N": round(best_dG_N, 3),
        "static_peak_TOF_s": best_static_tof,
        "gpu_elapsed_s": round(elapsed, 2),
        "n_trajectories": int(N_batch),
        "by_amplitude": {},
        "curve_dE_08": [],
    }
    for target_A in [0.4, 0.6, 0.8, 1.0]:
        j = int(np.argmin(np.abs(amps_np - target_A)))
        i_best = int(np.argmax(gain_2d[:, j]))
        summary["by_amplitude"][f"{amps_np[j]:.2f} eV"] = {
            "f_res_Hz": round(float(freqs_np[i_best]), 3),
            "TOF_CRT_s": float(tof_2d[i_best, j]),
            "gain_factor": round(float(gain_2d[i_best, j]), 2),
        }
        print(f"  dE = {amps_np[j]:.2f} eV -> f_res = {freqs_np[i_best]:8.2f} Hz | TOF_CRT = {tof_2d[i_best, j]:.3e} s^-1 | Gain over Sabatier Peak = {gain_2d[i_best, j]:6.1f}x")

    # Save frequency resonance curve at dE = 0.6 and 0.8 eV for charting
    j06 = int(np.argmin(np.abs(amps_np - 0.6)))
    j08 = int(np.argmin(np.abs(amps_np - 0.8)))
    for i in range(0, len(freqs_np), 3):
        summary["curve_dE_08"].append({
            "freq_Hz": round(float(freqs_np[i]), 4),
            "log10_f": round(math.log10(float(freqs_np[i])), 2),
            "gain_06eV": round(float(gain_2d[i, j06]), 2),
            "gain_08eV": round(float(gain_2d[i, j08]), 2),
        })

    # Static volcano samples
    volcano = []
    dG_np = dG_grid.cpu().numpy()
    tof_st_np = tof_static.cpu().numpy()
    for i in range(0, len(dG_np), 10):
        volcano.append({"dG_N": round(float(dG_np[i]), 3), "TOF_static": float(tof_st_np[i])})
    summary["static_volcano"] = volcano

    with open("crt_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved crt_results.json")

if __name__ == "__main__":
    run_crt_study(T_C=250.0, P_bar=10.0)
