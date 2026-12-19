#!/bin/bash
#SBATCH --job-name=acg-cycles
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=cycles-%j.log
set -eu
cd "${SLURM_SUBMIT_DIR:?}"
root=$(pwd)
blender="$root/tools/blender-5.2.2-linux-x64/blender"
if [ -d "$root/tools/compat/usr/lib/x86_64-linux-gnu" ]; then
    export LD_LIBRARY_PATH="$root/tools/compat/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NAIWA_FIXED_SIDE_WORK="$root/cluster-render-test/$SLURM_JOB_ID"
export OPTIX_CACHE_PATH="$root/tools/optix-cache" CUDA_CACHE_PATH="$root/tools/cuda-cache"
mkdir -p "$NAIWA_FIXED_SIDE_WORK" "$OPTIX_CACHE_PATH" "$CUDA_CACHE_PATH"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$blender" --version | head -4
cd Naiwa_Final/variants/lotus_buoyant
"$blender" -b --factory-startup --python-exit-code 1 -P rendering/render_fixed_side.py -- --section entry --frames 34 70 143
"$root/env-offline/bin/python" - <<'PY'
import hashlib, json, os, struct
from pathlib import Path
from rendering.fixed_side_camera import camera_pose
from film.entry_inputs import entry_files

work = Path(os.environ["NAIWA_FIXED_SIDE_WORK"])/"entry"
rows = json.loads((work/"lotus-render.json").read_text())
water = entry_files(Path("cache/entry_water"))
eye, target, lens = camera_pose()
for i in (34, 70, 143):
    image = work/f"frame_{i:04d}.png"
    raw = image.read_bytes()
    row = rows[image.name]
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", raw[16:24]) == (1280, 720)
    assert raw[-12:] == bytes.fromhex("0000000049454e44ae426082")
    assert row["png_sha256"] == hashlib.sha256(raw).hexdigest()
    assert row["water_sha256"] == hashlib.sha256(water[i].read_bytes()).hexdigest()
    assert (row["renderer"],row["samples"],row["denoiser"]) == ("Cycles",40,"OPENIMAGEDENOISE_GPU")
    assert (row["camera"],row["focus"],row["lens"]) == (list(eye), list(target), lens)
    print("Verified Cycles PNG",i,len(raw),row["png_sha256"])
PY
