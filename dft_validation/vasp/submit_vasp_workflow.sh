#!/bin/bash
#SBATCH --job-name=Fe2Co1_LaN_DFT
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --time=24:00:00
#SBATCH --partition=standard

module load vasp/6.4.2
# Recommended PAW_PBE POTCAR order (alphabetical matching ASE sort=True):
# Co, Fe_pv, La, N (and Ba_sv for Ba2La6N, H for NH2/NNH)
set -euo pipefail

for sys in Fe2Co1_LaN_VN_clean Fe2Co1_LaN_VN_N2_side Fe2Co1_LaN_VN_N2_in_VN Fe2Co1_LaN_VN_NNH_side Fe2Co1_LaN_VN_NH2 Fe2Co1_LaN_stoich_clean Fe2Co1_Ba2La6N_VN_N2_side; do
    mkdir -p runs/${sys}
    cp ../../structures/poscar/POSCAR_${sys} runs/${sys}/POSCAR
    cp INCAR_relax_pbe_d3 runs/${sys}/INCAR
    cp KPOINTS runs/${sys}/KPOINTS
    echo "Prepared runs/${sys} (attach matching POTCAR before launching srun vasp_std)"
done
