#!/bin/bash
# CPU-only run (no GPU needed).
# The model is loaded from saved_model/ (no retraining), so only inference, MC Dropout and plots run here.
# On 48 cores: ~14 min per tiled test MC pass, ~6 min per validation pass -> ~12 h test + ~5 h validation (T=50).
#SBATCH --job-name=downscaling_po_cpu
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=100G
#SBATCH --time=36:00:00
#SBATCH --nodes=1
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
# Submit from inside Transferability_test_Po_valley/Po_valley_from_scratch/ (sbatch Downscaling_cpu.slurm)
cd "${SLURM_SUBMIT_DIR}"

# Hide GPUs so TensorFlow doesn't try cuInit, and use all allocated cores
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK}
export TF_NUM_INTEROP_THREADS=2
export TILE_BATCH=1024   # config.TILE_BATCH: bigger tile batches are faster on CPU

echo "host: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK}  start: $(date)"
echo "python: $(which python)"
python - <<'EOF' || { echo "[FATAL] Environment check failed — not running main.py"; exit 1; }
import sys
print("Python", sys.version)
if sys.version_info < (3, 9):
    sys.exit("Python %d.%d is too old (need >= 3.9)" % sys.version_info[:2])
import tensorflow as tf
print("TF", tf.__version__)
major, minor = (int(v) for v in tf.__version__.split(".")[:2])
if (major, minor) < (2, 16):
    sys.exit(f"TensorFlow {tf.__version__} is too old (need >= 2.16 / Keras 3)")
missing = []
for mod in ("keras", "shap", "cartopy", "xarray"):
    try:
        __import__(mod)
    except ImportError as e:
        missing.append(f"{mod} ({e})")
if missing:
    sys.exit("Missing packages: " + ", ".join(missing))
EOF

srun python -u main.py
echo "end: $(date)"
