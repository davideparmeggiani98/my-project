import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from model.architecture import SRDRNN_late_fusion
from utils.spatial_loss import (
    masked_mse_loss,
    make_masked_hybrid_loss,
    MaskedMetrics,
    verify_spatial_masking,
)


def create_training_model(
        input_shape_t2m, 
        input_shape_aux,  # Can now be a single shape OR a list of shapes
        input_shape_aux_fine,  # Can now be a single shape OR a list of shapes
        upscale_factor=2, 
        num_res_blocks=16, 
        filters=64,
        l2_factor=1e-4,
        dropout_rate_input=0.15,
        dropout_rate_resblock=0.15,
        learning_rate=1e-5,
        clipnorm=0.01,
        use_adamw=True,
        hybrid_loss_alpha=0.7,  # Weight for L1 in hybrid loss (0=pure MSE, 1=pure MAE)
        verbose=True):
    """
    Create and compile the SRDRNN model for supervised training.
    
    Returns:
    --------
    tf.keras.Model
        Compiled Keras model ready for training
    """
    
    # ========================================
    # NORMALIZE INPUT SHAPES TO LISTS
    # ========================================
    # Ensure input_shape_aux and input_shape_aux_fine are lists
    if not isinstance(input_shape_aux, list):
        input_shape_aux_list = [input_shape_aux]
    else:
        input_shape_aux_list = input_shape_aux
    
    if not isinstance(input_shape_aux_fine, list):
        input_shape_aux_fine_list = [input_shape_aux_fine]
    else:
        input_shape_aux_fine_list = input_shape_aux_fine
    
    # Validate that both lists have the same length
    if len(input_shape_aux_list) != len(input_shape_aux_fine_list):
        raise ValueError(
            f"Mismatch in number of auxiliary variables: "
            f"coarse has {len(input_shape_aux_list)} but fine has {len(input_shape_aux_fine_list)}"
        )
    
    num_aux_vars = len(input_shape_aux_list)
    
    if verbose:
        print("\n" + "="*60)
        print("CREATING TRAINING MODEL")
        print("="*60)
        print(f"\n[INPUT SHAPES]")
        print(f"  T2m input: {input_shape_t2m}")
        print(f"  Number of auxiliary variables: {num_aux_vars}")
        for i, (shape_coarse, shape_fine) in enumerate(zip(input_shape_aux_list, input_shape_aux_fine_list)):
            print(f"    Aux var {i+1} (coarse): {shape_coarse}")
            print(f"    Aux var {i+1} (fine):   {shape_fine}")
        print(f"\n[MODEL HYPERPARAMETERS]")
        print(f"  Upscale factor: {upscale_factor}x")
        print(f"  Residual blocks: {num_res_blocks}")
        print(f"  Filters: {filters}")
        print(f"  L2 regularization: {l2_factor}")
        print(f"  Dropout (input): {dropout_rate_input}")
        print(f"  Dropout (resblock): {dropout_rate_resblock}")
        print(f"\n[OPTIMIZER SETTINGS]")
        print(f"  Optimizer: {'AdamW' if use_adamw else 'Adam'}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Gradient clipping: {clipnorm}")
        print(f"\n[LOSS FUNCTION]")
        print(f"  Hybrid L1+L2 masked loss")
        print(f"  alpha (L1 weight): {hybrid_loss_alpha}")
        print(f"  (1-alpha) (L2 weight): {1.0 - hybrid_loss_alpha}")
    
    # ========================================
    # BUILD MODEL
    # ========================================
    try:
        model = SRDRNN_late_fusion(
            input_shape_T2m=input_shape_t2m,
            input_shape_aux_list=input_shape_aux_list,
            input_shape_aux_fine_list=input_shape_aux_fine_list,
            upscale_factor=upscale_factor,
            num_res_blocks=num_res_blocks,
            filters=filters,
            l2_factor=l2_factor,
            dropout_rate_input=dropout_rate_input,
            dropout_rate_resblock=dropout_rate_resblock,
            learning_rate=learning_rate,
            clipnorm=clipnorm,
            verbose=verbose
        )
    except Exception as e:
        raise RuntimeError(f"Failed to build model architecture: {e}")
    
    # ========================================
    # CONFIGURE OPTIMIZER
    # ========================================
    if use_adamw:
        # AdamW has native weight_decay support
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=l2_factor,  # Use l2_factor as weight decay
            clipnorm=clipnorm
        )
        if verbose:
            print(f"  Weight decay: {l2_factor}")
    else:
        # Standard Adam (weight decay handled by L2 regularization in layers)
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=clipnorm
        )
        if verbose:
            print(f"  Note: L2 regularization applied via layer regularizers")
    
    # ========================================
    # COMPILE MODEL
    # ========================================
    # Build the hybrid loss with the chosen alpha, wrapped so that
    # Keras can serialize it (no extra arguments at call time).
    loss_fn = make_masked_hybrid_loss(alpha=hybrid_loss_alpha)

    try:
        model.compile(
            optimizer=optimizer,
            loss=loss_fn,          # Hybrid L1 + L2 masked loss
            metrics=[MaskedMetrics.mae, MaskedMetrics.rmse]  # Additional metrics
        )
    except Exception as e:
        raise RuntimeError(f"Failed to compile model: {e}")
    
    # ========================================
    # VALIDATE MODEL ARCHITECTURE
    # ========================================
    if verbose:
        print(f"\n[MODEL ARCHITECTURE]")
        print(f"  Model name: {model.name}")
        print(f"  Total parameters: {model.count_params():,}")
        
        # Count trainable vs non-trainable
        trainable_count = sum([K.count_params(w) for w in model.trainable_weights])
        non_trainable_count = sum([K.count_params(w) for w in model.non_trainable_weights])
        print(f"  Trainable parameters: {trainable_count:,}")
        print(f"  Non-trainable parameters: {non_trainable_count:,}")
        
        print(f"\n[INPUT/OUTPUT SHAPES]")
        if isinstance(model.input, list):
            print(f"  Total inputs: {len(model.input)}")
            print(f"    - 1 T2m coarse input")
            print(f"    - {num_aux_vars} auxiliary coarse inputs")
            print(f"    - {num_aux_vars} auxiliary fine inputs")
            for i, inp in enumerate(model.input):
                print(f"  Input {i}: {inp.shape}")
        else:
            print(f"  Input: {model.input.shape}")
        
        print(f"  Output: {model.output_shape}")
        
        # Validate output shape
        expected_height = int(input_shape_t2m[0] * upscale_factor)
        expected_width = int(input_shape_t2m[1] * upscale_factor)
        actual_height = model.output_shape[1]
        actual_width = model.output_shape[2]
        
        if actual_height != expected_height or actual_width != expected_width:
            print(f"\n  ⚠️  [WARNING] Output shape mismatch!")
            print(f"    Expected: (?, {expected_height}, {expected_width}, 1)")
            print(f"    Got: {model.output_shape}")
            print(f"    This may cause issues during training!")
        else:
            print(f"  ✓ Output shape matches expected dimensions")
        
        print("\n" + "="*60)
        print("✓ MODEL COMPILED SUCCESSFULLY")
        print("="*60 + "\n")
    
    # Optionally print full model summary
    # Uncomment the line below for detailed layer-by-layer information
    #model.summary()
    
    return model


def create_callbacks(
        model_path,
        patience=20,
        min_delta=1e-4,
        early_stop_min_delta=0.0,
        start_from_epoch=10,
        reduce_lr_patience=15,
        reduce_lr_factor=0.5,
        reduce_lr_cooldown=3,
        min_lr=1e-6,
        verbose=True):
    """
    Create training callbacks for model checkpointing and learning rate scheduling.

    Parameters:
    -----------
    model_path : str
        Path where best model will be saved
    patience : int
        Number of epochs with no improvement before early stopping (default: 20)
    min_delta : float
        Minimum change to qualify as improvement, used by ReduceLROnPlateau
        (default: 1e-4). EarlyStopping uses early_stop_min_delta instead so the
        two callbacks can be tuned independently.
    early_stop_min_delta : float
        Minimum change to qualify as improvement for EarlyStopping (default: 0.0).
        0.0 means any strict improvement resets the counter -- appropriate when
        val_loss is noisy and a fixed absolute threshold would swallow genuine
        small gains.
    start_from_epoch : int
        Number of initial epochs EarlyStopping ignores before it starts counting
        (default: 10). Keeps early noisy val_loss spikes from arming the counter.
    reduce_lr_patience : int
        Number of epochs with no improvement before reducing LR (default: 15).
        Keep this clearly shorter than `patience` so several LR reductions can
        play out before EarlyStopping fires.
    reduce_lr_factor : float
        Factor by which to reduce learning rate (default: 0.5)
    reduce_lr_cooldown : int
        Epochs to wait after an LR reduction before resuming normal plateau
        counting (default: 3), so a fresh LR gets a fair trial before the next
        drop stacks on top of it.
    min_lr : float
        Lower bound on the learning rate for ReduceLROnPlateau (default: 1e-6)
    verbose : bool
        If True, print callback info (default: True)
    
    Returns:
    --------
    list
        List of Keras callbacks
    """
    
    # Custom callback to detect NaN loss
    class NaNDetectionCallback(tf.keras.callbacks.Callback):
        def __init__(self, verbose=True):
            super().__init__()
            self.verbose = verbose
            
        def on_train_batch_end(self, batch, logs=None):
            loss = logs.get('loss')
            if loss is not None and (np.isnan(loss) or np.isinf(loss)):
                print(f"\n⚠️  NaN/Inf detected in loss at batch {batch}: {loss}")
                print("   Stopping training to prevent model corruption")
                self.model.stop_training = True
        
        def on_epoch_end(self, epoch, logs=None):
            # Also check at epoch end
            val_loss = logs.get('val_loss')
            if val_loss is not None and (np.isnan(val_loss) or np.isinf(val_loss)):
                print(f"\n⚠️  NaN/Inf detected in val_loss at epoch {epoch}: {val_loss}")
                print("   Stopping training to prevent model corruption")
                self.model.stop_training = True
    
    callbacks = []
    
    # NaN detection callback
    nan_detect = NaNDetectionCallback(verbose=verbose)
    callbacks.append(nan_detect)
    
    # Model checkpoint - save best model
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False,
        mode='min',
        verbose=1 if verbose else 0
    )
    callbacks.append(checkpoint)
    
    # Early stopping - stop if no improvement. min_delta/start_from_epoch are
    # kept separate from ReduceLROnPlateau's so early stopping can be made more
    # forgiving of noisy val_loss without also loosening the LR schedule.
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=patience,
        min_delta=early_stop_min_delta,
        start_from_epoch=start_from_epoch,
        mode='min',
        restore_best_weights=True,
        verbose=1 if verbose else 0
    )
    callbacks.append(early_stop)

    # Reduce learning rate on plateau. cooldown gives each reduced LR a few
    # epochs to take effect before the plateau counter can trigger the next drop.
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=reduce_lr_factor,
        patience=reduce_lr_patience,
        min_delta=min_delta,
        cooldown=reduce_lr_cooldown,
        min_lr=min_lr,
        mode='min',
        verbose=1 if verbose else 0
    )
    callbacks.append(reduce_lr)
    
    # TensorBoard logging (optional)
    # Uncomment to enable TensorBoard logging
    #log_dir = os.path.join(os.path.dirname(model_path), 'logs')
    #tensorboard = tf.keras.callbacks.TensorBoard(
    #    log_dir=log_dir,
    #    histogram_freq=1,
    #    write_graph=True,
    #    write_images=False,
    #    update_freq='epoch'
    #)
    #callbacks.append(tensorboard)
    
    if verbose:
        print(f"\n[CALLBACKS CONFIGURED]")
        print(f"  NaN detection: Enabled")
        print(f"  Model checkpoint: {model_path}")
        print(f"  Early stopping patience: {patience} epochs")
        print(f"  Early stopping min_delta: {early_stop_min_delta}")
        print(f"  Early stopping start_from_epoch: {start_from_epoch}")
        print(f"  Reduce LR patience: {reduce_lr_patience} epochs")
        print(f"  Reduce LR factor: {reduce_lr_factor}")
        print(f"  Reduce LR cooldown: {reduce_lr_cooldown} epochs")
        print(f"  Reduce LR min_lr: {min_lr}")
        print()
    
    return callbacks