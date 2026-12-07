# Aliovalent Kröger–Vink Ba²⁺ Modulation De-Poisons Sub-Nanometer Fe₂Co₁/LaN Catalysts for Mild-Condition Ammonia Synthesis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24945197.svg)](https://doi.org/10.5281/zenodo.24945197)
[![License: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Paper-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Release-v3.0%20Spin--DFT%20Validated-007A78.svg)](https://github.com/pimentelleo/ammonia-catalisys-n2-fix/releases)

> **v3.0 (Spin-Polarized Plane-Wave DFT Validated)** — Open FAIR Computational Dataset, ChemRxiv Preprint (`PDF`/`DOCX`/`LaTeX`), 12-Slide Collaboration Deck (`PPTX`), Quantum ESPRESSO 7.5 Spin-DFT & PDOS Logs, Coupled Microkinetics, and Ready-to-Run HPC VASP/QE Suites.

**Author & Correspondence:** Leonardo Pimentel ([@pimentelleo](https://github.com/pimentelleo), `leonardociberxon@gmail.com`)  
**Zenodo Permanent DOI:** [10.5281/zenodo.24945197](https://doi.org/10.5281/zenodo.24945197) (latest version) · [10.5281/zenodo.24945198](https://doi.org/10.5281/zenodo.24945198) (`v3.0.1-zenodo`)  
**Quick Downloads:** [Preprint PDF](manuscript/manuscript_chemrxiv.pdf) · [Preprint Word (.docx)](manuscript/manuscript_chemrxiv.docx) · [Preprint LaTeX (.tex)](manuscript/manuscript_chemrxiv.tex) · [12-Slide Scientific Deck (.pptx)](presentation/Fe2Co1_Ba2La6N_Ammonia_Catalysis_Deck_v3.pptx) · [Master Spin-DFT JSON](data/gbrv_full_dft_results.json)

---

![Real Spin-Polarized DFT Validation, Co 3d PDOS & Spin Quenching](figures/fig6_real_dft_pdos_and_spin.png)

## Scientific Highlights (v3.0 — Dual-MLIP + Real Spin-Polarized DFT Closure)

This v3.0 release pairs double-precision (`FP64`) dual-MLIP screening (`MACE-OMAT-0+D3` & `MACE-MPA-0+D3`) at true dry thermocatalytic conditions (**523.15 K / 250 °C, 10 bar, 1:3 N₂:H₂, 1% NH₃**) with **direct spin-polarized plane-wave DFT verification (`Quantum ESPRESSO 7.5`, `PBE-D3(BJ)`, unified `GBRV USPP`, 40/320 Ry, Γ-point, `nspin=2`, orbital-resolved `projwfc.exe` PDOS & Löwdin spin/charge projections)**:

1. **Methodological Discovery (Why 298 K CHE Misleads Thermocatalysis):** Under 298 K electrocatalytic CHE descriptors, undoped $\mathrm{Fe_2Co_1@LaN\text{-}V_N}$ looked optimal ($U_L = -0.36\text{ V}$). Under true 523 K / 10 bar high-coverage dissociative catalysis, however, the super-reducing F-center plunges $2*\mathrm{N}$ (**$-1.63\text{ eV}$ real DFT**; $-1.96/-1.60\text{ eV}$ MLIPs) and $*\mathrm{N}+*\mathrm{NH_2}$ (**$-1.77\text{ eV}$ real DFT**; $-2.22/-2.21\text{ eV}$ MLIPs) into a fatal poisoning sink ($\delta G_{\mathrm{span}} = 1.85\text{ eV}$ `OMAT-0` / $1.88\text{ eV}$ `MPA-0`).
2. **Kröger–Vink Aliovalent $\mathrm{Ba^{2+}}$ Doping Volcano & Real Spin-DFT Confirmation (+1.59 eV De-Poisoning):** Substituting two surface $\mathrm{La}^{3+}$ cations with $\mathrm{Ba}^{2+}$ (ground-state *cis*-far $\mathrm{Fe_2Co_1@Ba_2La_6N\text{-}V_N}$, **1.68 eV below all other isomers**) slashes $E_f(V_{\mathrm{N}})$ ($+1.43 \to +0.33\text{ eV}$), downshifts the active **$\mathrm{Co}\;3d$-band center by $-0.33\text{ eV}$** ($-1.06 \to -1.39\text{ eV}$ in real `projwfc.exe` PDOS), and lifts $*\mathrm{N}+*\mathrm{NH_2}$ by an exact, gas-reference-independent **$+1.59\text{ eV}$ in real spin-polarized DFT** (to $-0.18\text{ eV}$, stronger than `OMAT-0`'s $+1.36\text{ eV}$ and `MPA-0`'s $+0.90\text{ eV}$).
3. **Open-Shell Co Spin Quenching (Key Quantum Insight Beyond MLIPs):** Clean $\mathrm{Ba_2La_6N\text{-}V_N}$ is a high-spin ferromagnet ($M_{\mathrm{tot}} = 8.74\,\mu_{\mathrm{B}}$; $\mathrm{Fe_1} = +2.94, \mathrm{Fe_2} = +3.38, \mathrm{Co} = +1.96\,\mu_{\mathrm{B}}$, $\Delta E_{\mathrm{ex}}(\mathrm{Co}) = 1.71\text{ eV}$). At $\mathrm{TS(N_2\to 2*N)}$, anionic $\mathrm{Co}$ undergoes strong **spin quenching** ($+1.96 \to +0.17\,\mu_{\mathrm{B}}$, $\Delta E_{\mathrm{ex}} \to 0.12\text{ eV}$), introducing a real exchange-energy penalty that raises the unrelaxed single-point DFT cleavage barrier to **$1.47\text{ eV}$** (upper bound pending full DFT TS relaxation, vs. $1.05\text{ eV}$ `OMAT-0` / $0.81\text{ eV}$ `MPA-0`). Both MLIP- and DFT-calibrated coupled MKM preserve the exact Campbell DRC flip ($\mathrm{DRC(N_2)}: 0.00 \to 0.96\text{--}0.99$, $n_{\mathrm{N_2}}: 0.00 \to +0.96$) and predict a **$380\text{--}6.5\times 10^5\times$ activity boost** at 250–300 °C.
4. **Solid-State Phase Stability & Kinetic Locking (22 Bulk Phases):** Only $\mathrm{Ba^{2+}}$ spontaneously self-enriches $\mathrm{LaN(100)}$ ($E_{\mathrm{seg}}=-1.21 / -1.36\text{ eV}$ vs. $\ge 0$ for $\mathrm{Sr^{2+}}/\mathrm{Ca^{2+}}$), is stable at $550\,^\circ\mathrm{C}$ synthesis ($+0.07\text{ eV/Ba}$ `MPA-0`), resists nitride exsolution, and—though metastable vs. bulk $\mathrm{BaH_2+NH_3}$ at $250\,^\circ\mathrm{C}/10\text{ bar}$ ($-0.45\text{ eV/Ba}$)—is **kinetically locked against monomeric $\mathrm{BaH_2}$ leaching by a $1.91\text{--}2.09\text{ eV}$ pull-out barrier**.

### Benchmark Summary at 523.15 K / 10 bar (eV)

| Observable (523 K, 10 bar) | Real Spin-DFT (QE 7.5 PBE-D3) | MACE-OMAT-0+D3 (FP64) | MACE-MPA-0+D3 (FP64) |
| :--- | :---: | :---: | :---: |
| Undoped $\mathrm{Fe_2Co_1@LaN\text{-}V_N}$: $G(2*\mathrm{N})$ | $-1.63$ | $-1.96$ | $-1.60$ |
| Undoped $\mathrm{Fe_2Co_1@LaN\text{-}V_N}$: $G(*\mathrm{N}+*\mathrm{NH_2})$ | $-1.77$ | $-2.22$ | $-2.21$ |
| $\mathrm{Ba^{2+}}$-doped $\mathrm{Fe_2Co_1@Ba_2La_6N\text{-}V_N}$: $G(*\mathrm{N_2})$ | $-0.20$ | $-0.21$ | $-0.03$ |
| $\mathrm{Ba^{2+}}$-doped $\mathrm{Fe_2Co_1@Ba_2La_6N\text{-}V_N}$: $G(*\mathrm{N}+*\mathrm{NH_2})$ | **$-0.18$** | $-0.86$ | $-1.31$ |
| **Exact $\mathrm{Ba^{2+}}$ De-Poisoning Shift $\Delta G(*\mathrm{N}+*\mathrm{NH_2})$** | **$+1.59$** | $+1.36$ | $+0.90$ |
| $\mathrm{Ba_2La_6N\text{-}V_N}$: $E_a(\mathrm{N_2 \to 2*N})$ | $+1.47$ *(SP upper bound)* | $+1.05$ | $+0.81$ |
| Active $\mathrm{Co}\;3d$-band center shift ($\Delta \varepsilon_d$) | **$-0.33$** ($-1.06 \to -1.39$) | — | — |
| Active $\mathrm{Co}$ spin moment ($\mathrm{Clean \to TS(N_2)}$) | **$+1.96 \to +0.17\,\mu_{\mathrm{B}}$** | — | — |

## Open Call for HPC & Experimental Collaborators

We openly invite computational and experimental catalysis groups to verify, falsify, or co-author follow-up studies:
- **HPC DFT Refinement (~1,500–3,000 CPU core-hours):** Full DFT geometry & CI-NEB relaxation of $\mathrm{TS(N_2\to 2*N)}$ (to quantify how much the $1.47\text{ eV}$ single-point upper bound drops upon DFT TS optimization), $3\times 3\times 1$ $k$-mesh check, and `r2SCAN+rVV10` / Hubbard $+U$ verification. Ready-to-run inputs are in `dft_validation/vasp/` and `dft_validation/quantum_espresso/`.
- **Experimental Anhydrous Synthesis & Falsifiable $^{15}\mathrm{N_2}$ Test:** Side-by-side anhydrous fixed-bed comparison of undoped $\mathrm{Fe_2Co_1/LaN}$ vs. $\mathrm{Ba}$-doped $\mathrm{Fe_2Co_1/Ba_2La_6N}$ at $250\text{--}300\,^\circ\mathrm{C}$ to directly test the predicted reaction-order flip ($n_{\mathrm{N_2}} \approx 0 \to +1$) with scrubbed $^{15}\mathrm{N_2}$ and quantitative $^{1}\mathrm{H}$-NMR ($>10\times$ lattice-N turnover).

Contact: **Leonardo Pimentel** (`leonardociberxon@gmail.com`) or open an Issue / Discussion in this repository.

## Repository Contents

- `manuscript/` — ChemRxiv / ACS Catalysis v3.0 preprint in ready-to-upload PDF (`manuscript_chemrxiv.pdf`), OOXML-validated Word (`manuscript_chemrxiv.docx`), and LaTeX (`manuscript_chemrxiv.tex`).
- `presentation/` — Visually verified 12-slide Scientific Collaboration Deck (`Fe2Co1_Ba2La6N_Ammonia_Catalysis_Deck_v3.pptx`).
- `figures/` — Six visually verified 300 DPI PNG + vector SVG multi-panel figures (`fig1_volcano_and_doping` through `fig6_real_dft_pdos_and_spin`).
- `data/` — `gbrv_full_dft_results.json` (real QE 7.5 spin-DFT + Löwdin charges/spins + PDOS centers), `level1a_thermal_volcano.json`, `level1b_gs_kinetics.json`, `level1c_mkm_results.json`, `level1e_phase_stability.json`, plus archived Gen 1–3 CHE screening.
- `structures/xyz/` & `structures/poscar/` — Exact FP64 ground-state *cis*-far $\mathrm{Fe_2Co_1@Ba_2La_6N\text{-}V_N}$ intermediates, all 6 CI-NEB transition states, Sr/Ca structures, and $\mathrm{BaH_2}$ extraction states.
- `dft_validation/vasp/` & `dft_validation/quantum_espresso/` — Ready-to-run HPC spin-polarized `PBE-D3(BJ)`, `r2SCAN+rVV10`, `PDOS/Bader/LOBSTER`, and `pw.x` decks, plus `local_gbrv_results/` containing all converged QE 7.5 `.in`/`.out` logs and active-site PDOS files.
- `scripts/` — Full reproducibility scripts (`run_qe_*.py`, `generate_fig*.py`, `level1*.py`, `level1c_coupled_mkm.py`).

## AI Transparency & Citation

Following ACS, RSC, and Nature Portfolio policies, AI coding and scientific reasoning assistants (GitHub Copilot / Gemini) assisted with scripting, figure generation, and manuscript drafting; all atomistic MLIP, microkinetic, and Quantum ESPRESSO plane-wave spin-DFT calculations ran deterministically on local hardware under full human author accountability. See [`CITATION.cff`](CITATION.cff) for BibTeX/CFF citation metadata.
