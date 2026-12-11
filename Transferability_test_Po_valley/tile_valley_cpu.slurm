#!/bin/bash
# Valley-wide tiled inference (tile_transfer_valley.py), then tables/figures (transfer_report.py).
# MC progress is checkpointed: if the job hits the time limit, resubmit the same command to resume.
# Examples:  sbatch tile_valley_cpu.slurm --no_mc      (deterministic only, ~1-2 h)
#            sbatch tile_valley_cpu.slurm              (T=50 MC passes; may need 2 submissions)
#SBATCH --job-name=tile_valley
#SBATCH --output=logs/tile_valley_%j.txt
#SBATCH --error=logs/tile_valley_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=48G   # the thesis run needed about 40 GB of RAM
#SBATCH --time=24:00:00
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

which python
python -c "import sys; print(sys.executable)"
python -c "import netCDF4; print(netCDF4.__file__)"
python -c "import h5netcdf; print(h5netcdf.__file__)"
python -c "import xarray; print(xarray.__version__); import xarray.backends; print(xarray.backends.list_engines())"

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

# Hide GPUs so TensorFlow doesn't try cuInit, and use all allocated cores
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TF_NUM_INTRAOP_THREADS=${SLURM_CPUS_PER_TASK}
export TF_NUM_INTEROP_THREADS=2

echo "host: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK}  start: $(date)"
echo "python: $(which python)"
python - <<'EOF' || { echo "[FATAL] Environment check failed — not running tile_transfer_valley.py"; exit 1; }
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
for mod in ("keras", "shap", "cartopy", "xarray", "netCDF4", "h5netcdf"):

    try:
        __import__(mod)
    except ImportError as e:
        missing.append(f"{mod} ({e})")
if missing:
    sys.exit("Missing packages: " + ", ".join(missing))
EOF

# transfer_report.py reads the default valley_tiles_<years> folder, so it is skipped for a --tag run
if [[ "$*" == *--tag* ]]; then
    srun python -u tile_transfer_valley.py "$@"
else
    srun python -u tile_transfer_valley.py "$@" && python -u transfer_report.py
fi
echo "end: $(date)"
