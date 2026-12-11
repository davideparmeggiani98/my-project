import os
import random
import numpy as np  
import tensorflow as tf

# Run XX on the WHOLE PO VALLEY: the Milan XX pipeline (random-crop training, data/random_crops.py; fine-LST
# gaps filled with the LST climatology of the training years, data/lst_climatology.py; MSE + local-anomaly
# loss, LOSS_* below), retrained from scratch with crops drawn anywhere in the valley.
# Source data = the Po Valley files (24x66 coarse, 48x132 fine), used whole (TRAIN_REGION below).
# They sit in the parent folder (Transferability_test_Po_valley/); the two NetCDF files come from Zenodo.
_PO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ERA5_PATH = os.path.join(_PO_DIR, 'ERA5_LST_1986_2020_clipped_Po_valley.nc')   # also the bilinear benchmark's ERA5
MERIDA_PATH = os.path.join(_PO_DIR, 'MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc')
EVAL_MASK_PATH = os.path.join(_PO_DIR, 'eval_masks_Po_valley.nc')   # 'headline' = land, elevation <= 300 m, with DEM

# Training region = the whole grid (coarse cell centres, inclusive): 24x66 coarse = 43.7-46.0N, 7.0-13.5E.
TRAIN_REGION = dict(lat=(43.7, 46.0), lon=(7.0, 13.5))

# Validation and test: the whole valley, predicted with model-sized tiles (utils/tiled_model.py) blended
# with a pyramid weight, as the zero-shot transfer (../tile_transfer_valley.py,
# 48 tiles at stride (4, 7)), so the scores are comparable with it. Scored on headline pixels only.
TILE_STRIDE = (4, 7)            # coarse cells (rows, cols)
# Tiles per forward pass: 256 fits a 20 GB GPU (1024 ran out of memory in the MC passes);
# Downscaling_cpu.slurm sets TILE_BATCH=1024 (faster on CPU: ~14 min per test MC pass on 48 cores).
TILE_BATCH = int(os.environ.get('TILE_BATCH', 256))
MC_T = 50                       # MC-Dropout passes (Milan: 200; ~10.5 min per pass on the test years)

# Random crops
CROP_HW = (7, 13)               # coarse window = XVII model input
CROP_MIN_LOSS_FRAC = 0.5        # keep windows with >= 50% loss pixels (Milan: 49 positions in its TRAIN_REGION)
TRAIN_LOSS_MASK = 'headline'    # 'headline': loss on land <= 300 m only; 'all': every valid MERIDA pixel (sea, Alps too)
CROP_SEED = 42
# Run XX: loss = MSE + LOSS_LAMBDA * MSE of the local anomalies (value - masked LOSS_K x LOSS_K mean),
# utils/spatial_loss.make_masked_mse_anomaly_loss. 12 weights the two terms ~equally (XIX test errors);
# 5 is the lighter alternative. Pixels with < LOSS_MIN_FRAC valid neighbours are out of the anomaly term.
LOSS_LAMBDA = 12.0
LOSS_K = 5
LOSS_MIN_FRAC = 0.5
EPOCHS = 500
BATCH_SIZE = 64

def set_seed(seed: int = 42):
    # NOTE: setting PYTHONHASHSEED from within the running process has no
    # effect on reproducibility -- CPython only reads this env var once at
    # interpreter startup, before any of this script's code runs. Left in
    # place (harmless) in case an external launcher script relies on it
    # being set in the environment for child processes.
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # Enable TensorFlow op-level determinism so ops with a GPU/CPU
    # nondeterministic implementation (e.g. some reductions/scatter ops)
    # produce identical results run-to-run, given the same seeds above.
    tf.config.experimental.enable_op_determinism()
