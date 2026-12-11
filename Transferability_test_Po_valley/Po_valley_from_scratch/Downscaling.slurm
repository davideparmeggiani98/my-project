#!/bin/bash
#SBATCH --job-name=downscaling_po
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# The thesis runs used one 20 GB GPU partition (--gres=gpu:1g.20gb:1, MIG slice of an A100); any GPU with
# >= 20 GB works. --mem is system RAM, not GPU memory.
# Po Valley: ~2-4 h training + ~4 h tiled validation MC (for QM) + ~9 h tiled test MC (T=50). If the time
# limit is hit, resubmit: the saved model, mc_mean/mc_std and the validation predictions are reused.
# EDIT for your cluster: uncomment the lines below and set partition, QoS, account and e-mail.
##SBATCH --partition=<partition>
##SBATCH --qos=<qos>
##SBATCH --account=<account>
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=<your_email>

# Make sure logs folder exists
mkdir -p logs

# Activate conda
# Load environment setup
# EDIT if conda is not installed in ~/miniconda3 (or export CONDA_BASE)
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate srdrn
# Go to project folder
# Submit from inside Transferability_test_Po_valley/Po_valley_from_scratch/ (sbatch Downscaling.slurm)
cd "${SLURM_SUBMIT_DIR}"
#Checking CUDA environment
nvidia-smi
# What Slurm actually allocated (needed to diagnose MIG allocation problems)
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
scontrol show job -d "${SLURM_JOB_ID}" | grep -iE "gres|tres"
nvidia-smi -L
echo "python: $(which python)"
echo "CONDA_PREFIX: ${CONDA_PREFIX}"
# Fail fast if the env is wrong (job 141015 silently got TF 2.6.2 with no shap/cartopy
# and a MIG-enabled GPU with no MIG instance, instead of TF 2.17 + a MIG slice)
python - <<'EOF' || { echo "[FATAL] Environment check failed — not running main.py"; exit 1; }
import sys
print("Python", sys.version)
if sys.version_info < (3, 9):
    sys.exit("Python %d.%d is too old (need >= 3.9; job 141015 crashed on 'from __future__ import annotations')" % sys.version_info[:2])
import tensorflow as tf
print("TF", tf.__version__, "built_with_cuda", tf.test.is_built_with_cuda())
major, minor = (int(v) for v in tf.__version__.split(".")[:2])
if (major, minor) < (2, 16):
    sys.exit(f"TensorFlow {tf.__version__} is too old (need >= 2.16 / Keras 3 for the saved .keras model)")
missing = []
for mod in ("keras", "shap", "cartopy", "xarray"):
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
# Run model
srun python -u main.py
