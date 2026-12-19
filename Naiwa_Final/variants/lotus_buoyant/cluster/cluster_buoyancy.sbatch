#!/bin/bash
#SBATCH --job-name=acg-float
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.log
set -eu
cd "${SLURM_SUBMIT_DIR:?}"
project=$(pwd)
python_bin=${LOTUS_PYTHON:-"$project/env/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd Naiwa_Final/variants/lotus_buoyant
"$python_bin" benchmarks/calibrate_buoyant_water.py --job rise --seconds 3.5
"$python_bin" - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("results/buoyancy_rise.json").read_text())
assert data["markers"] > 2_900_000
assert data["peak_submerged"] >= .99
assert data["final_z"] > data["min_z"] + .1
assert .1 < data["final_fraction"] < .99
print("Full immersion and resurfacing verified", data["device"], data["wall_seconds"])
PY
