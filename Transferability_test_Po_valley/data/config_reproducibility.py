import tensorflow as tf
import gc
from config import set_seed
import os

####################### TENSORFLOW CONFIGURATIONS ########################
# Configure TensorFlow for numerical stability

def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print('TensorFlow GPUs: none detected; running on CPU')
        return

    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f'TensorFlow GPUs: {len(gpus)} physical, {len(logical_gpus)} logical')
    except RuntimeError as error:
        print(f'Could not configure TensorFlow GPU memory growth: {error}')

def configuration():
    configure_gpu()
    tf.keras.backend.set_floatx('float32') # all the keras operations have the floating point precision set, so float32
    tf.config.run_functions_eagerly(False)  # Keep graph execution enabled, for a training more efficient
    tf.keras.mixed_precision.set_global_policy('float32') # Disable mixed precision training which can cause numerical issues


############# RESET STATE FOR REPRODUCIBILITY#######################
def reproducibility():
    gc.collect() # Clear any cached variables unused 
    tf.keras.backend.clear_session() # Reset TensorFlow state, to avoid interferences with previous operations
    set_seed(42)

def script_configuration():
        # Derived from this file's location (data/config_reproducibility.py -> project root),
    # rather than hardcoded, so it can't go stale next time this folder is renamed/copied
    # (it previously did: .../LST -> .../LST_fixed -> .../LST_fixed_III without being updated).
    OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(OUTPUT_DIR, "saved_model/srdrnn_model_spatial_temporal.keras")
    PRED_PATH = os.path.join(OUTPUT_DIR, "predictions_test_temporal.nc")
    YTEST_PATH = os.path.join(OUTPUT_DIR, "X_high_test_temporal.nc")
    PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
    LOSS_PLOT = os.path.join(OUTPUT_DIR, "Loss_function.png")
    SPATIAL_TRAIN_FRACTION = 0.7
    SPATIAL_VAL_FRACTION = 0.1
    SPATIAL_TEST_FRACTION = 0.2
    SPATIAL_STRATEGY = 'random'

    # Create directories
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    return OUTPUT_DIR, MODEL_PATH, PRED_PATH, YTEST_PATH, PLOT_DIR, LOSS_PLOT, SPATIAL_TRAIN_FRACTION, SPATIAL_VAL_FRACTION, SPATIAL_TEST_FRACTION, SPATIAL_STRATEGY