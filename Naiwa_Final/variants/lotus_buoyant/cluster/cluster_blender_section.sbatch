#!/bin/bash
#SBATCH --job-name=acg-lotus
#SBATCH --array=0-3%4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=render-%A-%a.log
set -eu
root=${NAIWA_CLUSTER_ROOT:-${SLURM_SUBMIT_DIR:?}}
cd "$root"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$root/tools/compat/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPTIX_CACHE_PATH="$root/tools/optix-cache" CUDA_CACHE_PATH="$root/tools/cuda-cache"
python="$root/env-offline/bin/python"
blender="$root/tools/blender-5.2.2-linux-x64/blender"
cd canonical/Naiwa_Final/variants/lotus_buoyant
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Each array task writes its own validated frames and manifest. Join with
# rendering/render_fixed_side.py --merge-shards N after both sections finish.
exec "$python" rendering/render_fixed_side.py --only "${1:?section required}" \
    --shard "${SLURM_ARRAY_TASK_ID:?}" "${SLURM_ARRAY_TASK_COUNT:?}" --blender "$blender"
