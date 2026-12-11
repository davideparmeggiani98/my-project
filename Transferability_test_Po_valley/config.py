import os
import random
import numpy as np  
import tensorflow as tf

# Run XX = XIX (random-crop training around Milan, data/random_crops.py; fine-LST gaps filled with the LST
# climatology of the training years, data/lst_climatology.py) + MSE + local-anomaly loss (LOSS_* below).
# Source data = the Po Valley files the XVII Milan box was clipped from (24x66 coarse, 48x132 fine),
# cut to TRAIN_REGION below right after loading.
# Po Valley transfer folder of run XX: same files, copied here (Transfer_po_valley.py reads the XX model,
# and LST climatology from MILAN_RUN_DIR and rebuilds the scalers from TRAIN_REGION of these files).
# Paths are relative to the repository (this folder holds the Po Valley input files).
_PO_DIR = os.path.dirname(os.path.abspath(__file__))
ERA5_PATH = os.path.join(_PO_DIR, 'ERA5_LST_1986_2020_clipped_Po_valley.nc')
MERIDA_PATH = os.path.join(_PO_DIR, 'MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc')
EVAL_MASK_PATH = os.path.join(_PO_DIR, 'eval_masks_Po_valley.nc')   # 'headline' = land, elevation <= 300 m, with DEM

# XVII Milan files: the box is located from their coordinates, validation and test run on it
# (same pixels and steps as XVII, so the scores are directly comparable), and the bilinear benchmark
# uses the same ERA5 file as XVII.
_MILAN_DIR = os.path.join(os.path.dirname(_PO_DIR), 'Milan_downscaling')
MILAN_ERA5_PATH = os.path.join(_MILAN_DIR, 'input_data', 'ERA5_LST_1986_2020_Milan.nc')
MILAN_MERIDA_PATH = os.path.join(_MILAN_DIR, 'input_data', 'MER_HRES_t2m_lst_1986_2020_Milan.nc')
MILAN_YTEST_PATH = os.path.join(_MILAN_DIR, 'X_high_test_temporal.nc')   # sanity check of the cropped test target

# Training region: the Milan box + 3 coarse cells on each side (clipped at the grid's north edge),
# coarse cell centres, inclusive. 13x19 coarse = 44.75-46.05N, 8.15-10.05E; contains Milano, Novara, Pavia,
# Bergamo, Piacenza. EVERYTHING is restricted to it (data, scalers, crop windows, validation), so the rest of
# the Po Valley (Torino, Brescia, Verona, Bologna, Padova, ...) stays unseen for the zero-shot transfer test.
TRAIN_REGION = dict(lat=(44.8, 46.0), lon=(8.2, 10.0))

# Random crops
CROP_HW = (7, 13)               # coarse window = XVII model input
CROP_MIN_LOSS_FRAC = 0.5        # keep windows with >= 50% loss pixels (49 positions in TRAIN_REGION)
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
