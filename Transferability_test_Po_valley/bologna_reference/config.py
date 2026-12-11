import os
import random
import numpy as np  
import tensorflow as tf

# Run XX on BOLOGNA: the Milan XX pipeline (random-crop training, data/random_crops.py; fine-LST gaps filled
# with the LST climatology of the training years, data/lst_climatology.py; MSE + local-anomaly loss, LOSS_*
# below), retrained from scratch on a region around Bologna to test whether the architecture transfers.
# Source data = the same Po Valley files as Milan XX (24x66 coarse, 48x132 fine), cut to TRAIN_REGION
# below right after loading.
# Kept for reference: the settings of the Stage 2 run (model trained from scratch on Bologna, saved_model/).
# Paths are relative to the repository.
_PO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ERA5_PATH = os.path.join(_PO_DIR, 'ERA5_LST_1986_2020_clipped_Po_valley.nc')
MERIDA_PATH = os.path.join(_PO_DIR, 'MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc')
EVAL_MASK_PATH = os.path.join(_PO_DIR, 'eval_masks_Po_valley.nc')   # 'headline' = land, elevation <= 300 m, with DEM

CITY_NAME = 'Bologna'
# City box: validation/test/calibration run on it. Built like the XVII Milan box: 7x13 coarse cells
# (= CROP_HW) with the city near the centre (Bologna 44.49N, 11.34E). Coarse cell centres, inclusive:
# 44.2-44.8N, 10.7-11.9E. Its southern rows are Apennine foothills (> 300 m, out of the headline mask:
# 72% of the box is headline, 95% for Milan). Bologna municipality = 6 fine cells, all headline.
CITY_BOX = dict(lat=(44.2, 44.8), lon=(10.7, 11.9))
# Bilinear benchmark: ERA5 cut to CITY_BOX from ERA5_PATH (as the XVII ERA5_LST_1986_2020_Milan.nc is
# for the Milan box), made once next to this script.
CITY_ERA5_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ERA5_LST_1986_2020_Bologna.nc')

# Training region: the city box + 3 coarse cells on each side, as for Milan. 13x19 coarse =
# 43.85-45.15N, 10.35-12.25E; contains Bologna, Modena, Ferrara, Imola and the Apennine foothills.
# EVERYTHING is restricted to it (data, scalers, crop windows, validation). It does not overlap the Milan
# TRAIN_REGION (8.2-10.0E), so each model stays unseen by the other city for the zero-shot cross test.
TRAIN_REGION = dict(lat=(43.9, 45.1), lon=(10.4, 12.2))

# Random crops
CROP_HW = (7, 13)               # coarse window = XVII model input
CROP_MIN_LOSS_FRAC = 0.5        # keep windows with >= 50% loss pixels (34 of 49 positions in TRAIN_REGION; 49 of 49 for Milan)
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
