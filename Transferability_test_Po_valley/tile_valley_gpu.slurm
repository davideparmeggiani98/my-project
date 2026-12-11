#!/bin/bash
# Valley-wide tiled inference (tile_transfer_valley.py) on a GPU, then tables/figures (transfer_report.py).
# GPU counterpart of tile_valley_cpu.slurm. Extra args are passed through.
# MC progress is checkpointed: if the job hits the time limit, resubmit the same command to resume.
# Examples:  sbatch tile_valley_gpu.slurm --no_mc                                   (deterministic only)
#            sbatch tile_valley_gpu.slurm --no_mc --stride 2 2 --tag _stride2x2     (denser tiling, own folder)
#            sbatch tile_valley_gpu.slurm                                           (T=50 MC passes)
#SBATCH --job-name=tile_valley_gpu
#SBATCH --output=logs/tile_valley_gpu_%j.txt
#SBATCH --error=logs/tile_valley_gpu_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# The host RAM holds all stacked tiles (n_tiles x time steps), not the GPU: same request as the CPU job
#SBATCH --mem=48G   # the thesis run needed about 40 GB of RAM
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# The thesis runs used one 20 GB GPU partition (--gres=gpu:1g.20gb:1, MIG slice of an A100); any GPU with
# >= 20 GB works. --mem is system RAM, not GPU memory.
# EDIT for your cluster: uncomment the lines below and set partition, QoS, account and e-mail.
##SBATCH --partition=<partition>
##SBATCH --qos=<qos>
##SBATCH --account=<account>
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=<your_email>

mkdir -p logs

# EDIT if conda is not installed in ~/miniconda3 (or export CONDA_BASE)
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate srdrn

# Use the env's libstdc++, not the node's older /usr/lib64 one (job 142886 on fnode03:
# "GLIBCXX_3.4.29 not found" broke pandas -> shap/xarray, and libgeos -> cartopy)
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if ! grep -aq GLIBCXX_3.4.29 "${CONDA_PREFIX}/lib/libstdc++.so.6" 2>/dev/null; then
    echo "[FATAL] ${CONDA_PREFIX}/lib/libstdc++.so.6 missing or lacks GLIBCXX_3.4.29;" \
         "run: conda install -n srdrn -c conda-forge 'libstdcxx-ng>=11'"
    exit 1
fi
# Submit from inside Transferability_test_Po_valley/
cd "${SLURM_SUBMIT_DIR}"

echo "host: $(hostname)  start: $(date)"
nvidia-smi
# What Slurm actually allocated (needed to diagnose MIG allocation problems)
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
scontrol show job -d "${SLURM_JOB_ID}" | grep -iE "gres|tres"
nvidia-smi -L
echo "python: $(which python)"
echo "CONDA_PREFIX: ${CONDA_PREFIX}"
# Fail fast if the env is wrong (job 141015 silently got TF 2.6.2 with no shap/cartopy
# and a MIG-enabled GPU with no MIG instance, instead of TF 2.17 + a MIG slice)
python - <<'EOF' || { echo "[FATAL] Environment check failed — not running tile_transfer_valley.py"; exit 1; }
import sys
print("Python", sys.version)
if sys.version_info < (3, 9):
    sys.exit("Python %d.%d is too old (need >= 3.9)" % sys.version_info[:2])
import tensorflow as tf
print("TF", tf.__version__, "built_with_cuda", tf.test.is_built_with_cuda())
major, minor = (int(v) for v in tf.__version__.split(".")[:2])
if (major, minor) < (2, 16):
    sys.exit(f"TensorFlow {tf.__version__} is too old (need >= 2.16 / Keras 3 for the saved .keras model)")
missing = []
for mod in ("keras", "shap", "cartopy", "xarray", "netCDF4", "h5netcdf"):
    try:
        __import__(mod)
    except ImportError as e:
        missing.append(f"{mod} ({e})")
if missing:
    sys.exit("Missing packages: " + ", ".join(missing))
gpus = tf.config.list_physical_devices("GPU")
print("TF GPUs:", gpus)
if not gpus:
    sys.exit("TensorFlow sees no GPU (check 'MIG devices' above: MIG on but no instance = unusable GPU)")
EOF

# transfer_report.py reads the default valley_tiles_<years> folder, so it is skipped for a --tag run
if [[ "$*" == *--tag* ]]; then
    srun python -u tile_transfer_valley.py "$@"
    status=$?
else
    srun python -u tile_transfer_valley.py "$@" && python -u transfer_report.py
    status=$?
fi
echo "end: $(date)  exit: ${status}"
exit ${status}
