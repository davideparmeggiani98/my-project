import tensorflow as tf
from tensorflow.keras.layers import GlobalAveragePooling2D, Input, Conv2D, Add, PReLU, BatchNormalization, LayerNormalization, UpSampling2D, Concatenate, Dropout, SpatialDropout2D
from tensorflow.keras.models import Model
import numpy as np
from tensorflow.keras.activations import sigmoid

# FIXED VERSION: Dropout placed inside ResBlocks and in upsampling layers
# This should reduce the scaling factor from ~21 to ~2-3

def residualblock(T2m, filters, kernel_size=(3, 3), l2_factor=1e-4, dropout_rate=0.15):
    """
    Residual block with two Conv layers, LayerNorm, PReLU, SpatialDropout2D
    and a Residual Channel Attention Block (RCAB).

    Dropout is placed INSIDE the residual path (before the skip addition) so
    that uncertainty is injected into the learned residual, not the identity
    shortcut.
    """
    # --- First conv ---
    res = Conv2D(
        filters=filters, kernel_size=kernel_size, strides=1, padding='same',
        kernel_initializer='he_normal',
        activation=None
    )(T2m)
    res = LayerNormalization(epsilon=1e-5)(res)
    res = PReLU(shared_axes=[1, 2])(res)
    res = SpatialDropout2D(dropout_rate)(res)

    # --- Second conv ---
    res = Conv2D(
        filters=filters, kernel_size=kernel_size, strides=1, padding='same',
        kernel_initializer='he_normal',
        activation=None
    )(res)
    res = LayerNormalization(epsilon=1e-5)(res)
    res = SpatialDropout2D(dropout_rate)(res)

    # --- RCAB: channel attention via squeeze-and-excitation ---
    y = GlobalAveragePooling2D(data_format='channels_last', keepdims=True)(res)
    y = Conv2D(
        filters=filters, kernel_size=(1, 1), strides=1, padding='same',
        kernel_initializer='he_normal',
        activation=None
    )(y)
    y = PReLU(shared_axes=[1, 2])(y)
    y = Conv2D(
        filters=filters, kernel_size=(1, 1), strides=1, padding='same',
        kernel_initializer='he_normal',
        activation=None
    )(y)
    y = sigmoid(y)

    res = res * y

    # Skip addition: deterministic input + stochastic residual
    res = Add()([res, T2m])
    return res


def build_branch_coarse(input_tensor,
                 name_prefix,
                 filters,
                 num_res_blocks,
                 upscale_factor,
                 l2_factor,
                 dropout_rate_input,
                 dropout_rate_resblock):

    # Initial convolution
    x = Conv2D(filters,
               (3, 3),
               strides = 1,
               padding='same',
               activation = None,
               kernel_initializer = 'he_normal',
               name=f'{name_prefix}_conv_in')(input_tensor)

    x = PReLU(shared_axes=[1, 2], name=f'{name_prefix}_prelu_in')(x)
    x = SpatialDropout2D(dropout_rate_input, name=f'{name_prefix}_dropout_after_input')(x)

    skip = x

    # CHANGE 3: Removed external dropout - now it's inside residualblock
    for i in range(num_res_blocks):
        x = residualblock(x, filters=filters, l2_factor=l2_factor,
                         dropout_rate=dropout_rate_resblock)

    # ========================================
    # PRE-UPSAMPLING PROCESSING
    # ========================================
    x = Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        strides=1,
        padding='same',
        activation=None,
        kernel_initializer='he_normal',
        name=f'{name_prefix}_conv_res'
    )(x)
    x = LayerNormalization(epsilon=1e-5, name=f'{name_prefix}_ln_res')(x)
    x = Add(name=f'{name_prefix}_res_add')([x, skip])

    # CHANGE 4: Add dropout after global skip addition
    x = SpatialDropout2D(dropout_rate_resblock, name=f'{name_prefix}_dropout_after_global_skip')(x)

    # Upsampling
    x = Conv2D(filters * 4,
               (3, 3),
               strides = 1,
               padding='same',
               activation = None,
               kernel_initializer = 'he_normal',
               name=f'{name_prefix}_conv_up')(x)
    x = UpSampling2D(size=(upscale_factor, upscale_factor), interpolation='bicubic', name=f'{name_prefix}_upsample')(x)
    x = PReLU(shared_axes=[1, 2], name=f'{name_prefix}_prelu_up')(x)

    # CHANGE 5: Add dropout after upsampling (critical for SR uncertainty)
    x = SpatialDropout2D(dropout_rate_resblock, name=f'{name_prefix}_dropout_after_upsample')(x)

    return x


def build_branch_fine(input_tensor,
                 name_prefix,
                 filters,
                 num_res_blocks,
                 upscale_factor,
                 l2_factor,
                 dropout_rate_input,
                 dropout_rate_resblock):

    # Initial convolution
    x = Conv2D(filters,
               (3, 3),
               strides = 1,
               padding='same',
               activation = None,
               kernel_initializer = 'he_normal',
               name=f'{name_prefix}_conv_in')(input_tensor)

    x = PReLU(shared_axes=[1, 2], name=f'{name_prefix}_prelu_in')(x)
    x = SpatialDropout2D(dropout_rate_input, name=f'{name_prefix}_dropout_after_input')(x)

    skip = x

    # CHANGE 3: Removed external dropout - now it's inside residualblock
    for i in range(num_res_blocks):
        x = residualblock(x, filters=filters, l2_factor=l2_factor,
                         dropout_rate=dropout_rate_resblock)

    # ========================================
    # PRE-UPSAMPLING PROCESSING
    # ========================================
    x = Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        strides=1,
        padding='same',
        activation=None,
        kernel_initializer='he_normal',
        name=f'{name_prefix}_conv_res'
    )(x)
    x = LayerNormalization(epsilon=1e-5, name=f'{name_prefix}_ln_res')(x)
    x = Add(name=f'{name_prefix}_res_add')([x, skip])

    # CHANGE 4: Add dropout after global skip addition
    x = SpatialDropout2D(dropout_rate_resblock, name=f'{name_prefix}_dropout_after_global_skip')(x)

    # Upsampling block without upsampling
    x = Conv2D(filters * 4,
               (3, 3),
               strides = 1,
               padding='same',
               activation = None,
               kernel_initializer = 'he_normal',
               name=f'{name_prefix}_conv_up')(x)
    x = PReLU(shared_axes=[1, 2], name=f'{name_prefix}_prelu_up')(x)

    # CHANGE 5: Add dropout after final processing
    x = SpatialDropout2D(dropout_rate_resblock, name=f'{name_prefix}_dropout_after_processing')(x)

    return x


def SRDRNN_late_fusion(input_shape_T2m,
                       input_shape_aux_list,
                       input_shape_aux_fine_list,
                       upscale_factor=int(2),
                       num_res_blocks=16,
                       filters=64,
                       l2_factor = 1e-4,
                       dropout_rate_input = 0.15,
                       dropout_rate_resblock = 0.15,
                       learning_rate=1e-4,
                       clipnorm=1.0,
                       verbose=True):
    """
    FIXED VERSION: Better dropout placement for MC Dropout uncertainty estimation.

    Key changes from original:
    1. Dropout inside ResBlocks (before skip addition)
    2. Dropout after upsampling layers
    3. Dropout before final output
    4. Removed redundant external dropout after ResBlocks

    Expected improvements:
    - Raw epistemic uncertainty: 0.19°C → 2-3°C
    - Calibration scaling factor: 21.78 → 1.5-3.0
    - Better spatial heterogeneity in uncertainty maps

    Note on learning_rate / clipnorm / l2_factor
    --------------------------------------------
    This function only builds the (uncompiled) Keras graph — it never calls
    `model.compile()`, so learning_rate and clipnorm are NOT used anywhere in
    this function body. l2_factor is likewise unused now that the per-layer
    kernel_regularizers have been removed: weight regularization is applied
    once, via AdamW(weight_decay=...) in the caller (model/train_load_model.py),
    to avoid double-penalizing the weights. These params are kept in the
    signature only to stay call-compatible and in sync with the real
    compile()-time values; changing them here has zero effect on training.
    """
    # Define inputs
    input_T2m = Input(shape=input_shape_T2m, name='T2M_input')

    # Create multiple auxiliary inputs for coarse resolution
    input_aux_coarse_list = []
    for i, shape in enumerate(input_shape_aux_list):
        input_aux_coarse_list.append(
            Input(shape=shape, name=f'aux_input_coarse_{i+1}')
        )

    x_coarse = Concatenate(name='concat_features')([input_T2m] + input_aux_coarse_list)

    # Process each branch independently
    branch_coarse = build_branch_coarse(x_coarse, 'T2M_and_aux_coarse', filters, num_res_blocks,
                                       upscale_factor, l2_factor,
                                       dropout_rate_input,
                                       dropout_rate_resblock)

    # Create multiple auxiliary inputs for fine resolution
    input_aux_fine_list = []
    for i, shape in enumerate(input_shape_aux_fine_list):
        input_aux_fine_list.append(
            Input(shape=shape, name=f'aux_input_fine_{i+1}')
        )

    # Concatenate all fine auxiliary features.
    # Guard against the single-input case: Concatenate mathematically reduces
    # to the identity when there is only one tensor, but some Keras/TF
    # versions raise ValueError for a length-1 input list, so skip the layer
    # entirely rather than risk a version-dependent crash when num_aux_vars == 1
    # (e.g. the current AUX_VARS=['LST'] configuration). No numeric effect either way.
    if len(input_aux_fine_list) == 1:
        x_fine = input_aux_fine_list[0]
    else:
        x_fine = Concatenate(name='concat_features_fine')(input_aux_fine_list)

    branch_fine = build_branch_fine(x_fine, 'T2M_and_aux_fine', filters, num_res_blocks,
                                   upscale_factor, l2_factor,
                                   dropout_rate_input,
                                   dropout_rate_resblock)

    # Late fusion (after upsampling)
    merged = Concatenate(name='fusion_concat')([branch_coarse, branch_fine])

    # CHANGE 6: Add dropout before final output (critical for fusion uncertainty)
    merged = SpatialDropout2D(dropout_rate_resblock, name='dropout_before_output')(merged)

    # Final output layer (1 channel)
    output = Conv2D(filters = 1,
                    kernel_size = (3, 3),
                    strides = 1,
                    padding='same',
                    activation=None,
                    kernel_initializer = 'he_normal',
                    name='output')(merged)

    # Create model with all inputs
    all_inputs = [input_T2m] + input_aux_coarse_list + input_aux_fine_list
    model = Model(inputs=all_inputs, outputs=output, name='SRDRNN_LateFusion_FixedDropout')

    return model