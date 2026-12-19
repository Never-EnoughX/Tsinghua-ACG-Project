#!/bin/bash
#SBATCH --job-name=lotus-overhead
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=00:45:00
#SBATCH --output=overhead-%j.log
set -eu
root=${NAIWA_CLUSTER_ROOT:-${SLURM_SUBMIT_DIR:?}}
variant="$root/canonical/Naiwa_Final/variants/lotus_buoyant"
export LD_LIBRARY_PATH="$root/tools/compat/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPTIX_CACHE_PATH="$root/tools/optix-cache" CUDA_CACHE_PATH="$root/tools/cuda-cache"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$variant"
python="$root/env-offline/bin/python"
blender="$root/tools/blender-5.2.2-linux-x64/blender"
case "${1:?Specify render or encode}" in
    render)
        nvidia-smi --query-gpu=name --format=csv,noheader
        exec "$python" cluster/cluster_overhead.py render --lane "${SLURM_ARRAY_TASK_ID:?}" --lanes "${2:-4}" --blender "$blender" ;;
    encode)
        exec "$python" cluster/cluster_overhead.py encode --lanes "${2:-4}" --blender "$blender" --package "$root/overhead-verified.zip" ;;
    *) exit 2 ;;
esac
