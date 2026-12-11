import os
import json
import tensorflow as tf
from config import EPOCHS, BATCH_SIZE, LOSS_LAMBDA, LOSS_K, LOSS_MIN_FRAC
import numpy as np
from tensorflow.keras.models import load_model
from utils.spatial_loss import dynamic_masked_mse, dynamic_masked_rmse
from model.architecture import SRDRNN_late_fusion
from model.train import  create_callbacks
from utils.plots import plot_training_history
from utils.spatial_loss import dynamic_masked_rmse, make_dynamic_masked_hybrid_loss
from utils.spatial_loss import make_masked_mse_anomaly_loss, make_masked_anomaly_rmse


def _model_config_path(model_path):
    """
    Path to the small JSON sidecar that records the architecture
    hyperparameters a checkpoint was built with. Purely additive/defensive:
    it is only used to WARN if a loaded checkpoint's recorded config doesn't
    match the current run's config — it never changes what gets built,
    trained, or compiled.
    """
    base, _ = os.path.splitext(model_path)
    return base + ".config.json"


def _current_model_config(input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list,
                           upscale_factor, num_res_blocks, filters, l2_factor,
                           dropout_rate_input, dropout_rate_resblock):
    """Snapshot of the hyperparameters actually used to build the model, for staleness checks."""
    return {
        "input_shape_t2m": list(input_shape_t2m),
        "input_shape_aux_list": [list(s) for s in input_shape_aux_list],
        "input_shape_aux_fine_list": [list(s) for s in input_shape_aux_fine_list],
        "upscale_factor": int(upscale_factor),
        "num_res_blocks": int(num_res_blocks),
        "filters": int(filters),
        "l2_factor": float(l2_factor),
        "dropout_rate_input": float(dropout_rate_input),
        "dropout_rate_resblock": float(dropout_rate_resblock),
    }


def train_load_model(MODEL_PATH, FORCE_RETRAIN, input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list, metadata,
                     X_train_t2m, X_train_aux_list, y_train_aux_list, X_val_t2m, X_val_aux_list, y_val_aux_list,
                     y_train_target, y_val_target, LOSS_PLOT, train_data=None, val_data=None):
    """
    XVIII: train_data (a data.random_crops.RandomCropDataset) and val_data ((inputs, target) of fixed random
    windows) replace the array training/validation in model.fit. The X_/y_ arrays are then only used by the
    diagnostics below, and the returned val_inputs (Milan box) by the calibration.
    """
    # always prepare validation inputs so they are available regardless of branch
    val_inputs = [X_val_t2m] + X_val_aux_list + y_val_aux_list
    history = None

    # Single source of truth for the architecture + optimizer hyperparameters,
    # spread into the build call, the compile call(s) and the staleness sidecar
    # so the three can't drift apart. l2_factor is applied ONCE, as AdamW
    # weight_decay (the per-layer kernel_regularizers were removed to stop
    # double-penalizing the weights).
    HP = dict(
        num_res_blocks=16,
        filters=64,
        l2_factor=1e-3,
        dropout_rate_input=0.15,
        dropout_rate_resblock=0.15,
        learning_rate=1e-4,
        weight_decay=1e-3,
        clipnorm=1.0,
        # XX: L = MSE + loss_lambda * MSE(local anomalies, loss_k x loss_k masked mean), both masked
        loss_lambda=LOSS_LAMBDA,
        loss_k=LOSS_K,
        loss_min_frac=LOSS_MIN_FRAC,
    )

    # "Current script's config" for this run, built straight from HP above so it
    # can't disagree with what actually gets built/compiled. Used to detect a
    # stale/mismatched checkpoint — the same pattern model/calibration.py uses
    # to validate its cached calibration file.
    current_config = _current_model_config(
        input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list,
        upscale_factor=metadata['upscale_factor'],
        num_res_blocks=HP['num_res_blocks'], filters=HP['filters'], l2_factor=HP['l2_factor'],
        dropout_rate_input=HP['dropout_rate_input'], dropout_rate_resblock=HP['dropout_rate_resblock'],
    )
    current_config.update({
        "learning_rate": HP['learning_rate'],
        "weight_decay": HP['weight_decay'],
        "clipnorm": HP['clipnorm'],
        "loss": "masked_mse_plus_anomaly",
        "loss_lambda": HP['loss_lambda'],
        "loss_k": HP['loss_k'],
        "loss_min_frac": HP['loss_min_frac'],
    })
    config_path = _model_config_path(MODEL_PATH)

    if os.path.exists(MODEL_PATH) and not FORCE_RETRAIN:
        print(f"Loading existing model from {MODEL_PATH}")
        model = load_model(MODEL_PATH, compile=False)
        print("\n[CRITICAL DIAGNOSTIC: MODEL OUTPUT SHAPE]")
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=HP['learning_rate'],
                                                weight_decay=HP['weight_decay'],
                                                clipnorm=HP['clipnorm']),
            loss=make_masked_mse_anomaly_loss(lam=HP['loss_lambda'], k=HP['loss_k'], min_frac=HP['loss_min_frac']),  # MSE + lambda*anomaly MSE
            metrics=[dynamic_masked_rmse, make_masked_anomaly_rmse(HP['loss_k'], HP['loss_min_frac'])]
        )
        print("✓ Model loaded and compiled")
        # history remains None when loading an existing model
        print("⚠️ Training history will be None since we skipped retraining")

        # Validate the loaded checkpoint's recorded hyperparameters against
        # the CURRENT script's config (non-fatal: this is training infra,
        # not the calibration itself, so we warn rather than hard-fail).
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                recorded_config = json.load(f)
            mismatches = {
                key: (recorded_config.get(key), val)
                for key, val in current_config.items()
                if key in recorded_config and recorded_config[key] != val
            }
            missing_keys = [key for key in current_config if key not in recorded_config]
            if mismatches:
                print("⚠️  WARNING: Loaded checkpoint's recorded training hyperparameters "
                      "differ from the CURRENT script's config — reusing a model trained "
                      "under different settings:")
                for key, (recorded_val, current_val) in mismatches.items():
                    print(f"    {key}: recorded={recorded_val}  current={current_val}")
            if missing_keys:
                print(f"⚠️  WARNING: Sidecar config {config_path} is missing keys {missing_keys}; "
                      "cannot fully verify the loaded checkpoint's hyperparameters.")
            if not mismatches and not missing_keys:
                print("✓ Loaded checkpoint's recorded hyperparameters match the current config")
        else:
            print(f"⚠️  WARNING: No hyperparameter sidecar found at {config_path} — cannot verify "
                  "the loaded checkpoint was trained with the current script's config. A sidecar "
                  "will be written the next time this model is trained.")
    else:
        if os.path.exists(MODEL_PATH):
            # Reaching this branch with MODEL_PATH existing implies
            # FORCE_RETRAIN is True — the outer `if` above already handles
            # (exists and not FORCE_RETRAIN), so within this `else` block
            # exists=True can only happen when FORCE_RETRAIN=True. A
            # previous `elif os.path.exists(MODEL_PATH):` branch here was
            # therefore logically unreachable and has been removed.
            print(f"FORCE_RETRAIN=True, deleting old model: {MODEL_PATH}")
            os.remove(MODEL_PATH)
            print("✓ Old model deleted")
            # Drop the stale hyperparameter sidecar too: if this retrain dies
            # before the new one is written, the next load must not "verify"
            # against the previous model's config and print a false match.
            if os.path.exists(config_path):
                os.remove(config_path)
                print("✓ Old hyperparameter sidecar deleted")

        print("No saved model found (or FORCE_RETRAIN=True). Training new model...")

        # The coarse branch upsamples by exactly int(upscale_factor) and is then
        # concatenated with the (already-fine) fine branch, so
        # int(upscale) * coarse_dims must equal fine_dims — otherwise Keras
        # fails at build time with a cryptic Concatenate shape error.
        _uf = int(metadata['upscale_factor'])
        if input_shape_aux_fine_list:
            _h_c, _w_c = input_shape_t2m[0], input_shape_t2m[1]
            _h_f, _w_f = input_shape_aux_fine_list[0][0], input_shape_aux_fine_list[0][1]
            if (_h_c * _uf, _w_c * _uf) != (_h_f, _w_f):
                raise ValueError(
                    f"Upscale mismatch: coarse {(_h_c, _w_c)} x {_uf} = "
                    f"{(_h_c * _uf, _w_c * _uf)} != fine {(_h_f, _w_f)}. "
                    f"metadata['upscale_factor']={metadata['upscale_factor']!r} is likely non-integer."
                )

        # Create model with multiple auxiliary inputs
        model = SRDRNN_late_fusion(
            input_shape_T2m=input_shape_t2m,
            input_shape_aux_list=input_shape_aux_list,
            input_shape_aux_fine_list=input_shape_aux_fine_list,
            upscale_factor=_uf,
            num_res_blocks=HP['num_res_blocks'],
            filters=HP['filters'],
            l2_factor=HP['l2_factor'],
            dropout_rate_input=HP['dropout_rate_input'],
            dropout_rate_resblock=HP['dropout_rate_resblock'],
            learning_rate=HP['learning_rate'],  # unused by the builder; kept in sync with compile() below
            clipnorm=HP['clipnorm'],            # unused by the builder; kept in sync with compile() below
            verbose=True
        )

        # Compile with masked loss
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=HP['learning_rate'],
                                                weight_decay=HP['weight_decay'],
                                                clipnorm=HP['clipnorm']),
            loss=make_masked_mse_anomaly_loss(lam=HP['loss_lambda'], k=HP['loss_k'], min_frac=HP['loss_min_frac']),  # MSE + lambda*anomaly MSE
            metrics=[dynamic_masked_rmse, make_masked_anomaly_rmse(HP['loss_k'], HP['loss_min_frac'])]
            )

        # Create callbacks
        # patience (40) is kept well above reduce_lr_patience (8) + cooldown (3)
        # so ~3 LR reductions can play out before early stopping fires; the last
        # run stopped at epoch 53 having seen only one effective reduction.
        callbacks = create_callbacks(
            model_path=MODEL_PATH,
            patience = 40,
            early_stop_min_delta = 0.0,
            start_from_epoch = 10,
            reduce_lr_patience = 8,
            reduce_lr_cooldown = 3,
            min_lr = 1e-6,
            verbose=True
        )

        # Prepare training inputs
        train_inputs = [X_train_t2m] + X_train_aux_list + y_train_aux_list
        # val_inputs computed at function start for both training and loading branches

        print(f"\n[DIAGNOSTIC: VERIFY MODEL OUTPUT SHAPE]")
        # Static check — no need to run a forward pass on random-init weights.
        out_channels = model.output_shape[-1]
        print(f"Target shape: {y_train_target.shape[1:]} (data + mask)")
        print(f"Model output shape: {model.output_shape}")
        if out_channels == 1:
            print("✓ Model outputs 1 channel as expected")
        else:
            raise ValueError(
                f"Model output has {out_channels} channels; expected 1. The 2-channel "
                f"target packs [data, mask] and the loss slices y_pred[..., 0:1]."
            )
        
        # Check y_train_aux_list arrays for 0 values (masked locations)
        for i in range(len(y_train_aux_list)):
            n_zeros = np.sum(y_train_aux_list[i] == 0.0)
            pct_masked = (n_zeros / y_train_aux_list[i].size) * 100 if y_train_aux_list[i].size > 0 else 0
            n_nan = np.sum(np.isnan(y_train_aux_list[i]))
            print(f"  y_train_aux_list[{i}]: {n_zeros:,} zeros (masked, {pct_masked:.1f}%), {n_nan} NaN")
            
        # Check X_train_aux_list arrays for 0 values (masked locations)
        for i in range(len(X_train_aux_list)):
            n_zeros = np.sum(X_train_aux_list[i] == 0.0)
            pct_masked = (n_zeros / X_train_aux_list[i].size) * 100 if X_train_aux_list[i].size > 0 else 0
            n_nan = np.sum(np.isnan(X_train_aux_list[i]))
            print(f"  X_train_aux_list[{i}]: {n_zeros:,} zeros (masked, {pct_masked:.1f}%), {n_nan} NaN")
        
        print(f"  Target shape: {y_train_target.shape} (data + mask)")
        
        for i, inp in enumerate(train_inputs):
            n_zeros = np.sum(inp == 0.0)
            n_total = inp.size
            if n_zeros > 0:
                pct = n_zeros / n_total * 100
                # Determine if this is an auxiliary variable with intentional 0s
                if i > 1:  # After X_train_t2m and first aux, rest are from spatial mask
                    print(f"  Input {i}: {n_zeros:,} zeros ({pct:.1f}%) - from spatial masking (NOT valid pixels)")
                else:
                    print(f"  Input {i}: {n_zeros:,} zeros ({pct:.1f}%)")
        
        print(f"\n[DIAGNOSTIC 1: MASKING CONSISTENCY CHECK]\n")

        sample_idx = 0
        # Extract T2M target mask (channel 1)
        target_mask = y_train_target[sample_idx, :, :, 1]
        n_valid = np.sum(target_mask == 1.0)
        n_masked = np.sum(target_mask == 0.0)

        print(f"Sample {sample_idx} mask analysis:")
        print(f"  Valid pixels: {n_valid:,} / {target_mask.size:,}")
        print(f"  Masked pixels: {n_masked:,}")

        # Check auxiliary variables have 0 at masked locations
        consistency_ok = True
        for i in range(len(y_train_aux_list)):
            data_channel = y_train_aux_list[i][sample_idx, :, :, 0]
            mask_channel = y_train_aux_list[i][sample_idx, :, :, 1]
            
            masked_locations = (mask_channel == 0.0)
            data_at_masked = data_channel[masked_locations]
            n_zero_at_masked = np.sum(data_at_masked == 0.0)
            
            print(f"  y_train_aux_list[{i}] - Masked: {masked_locations.sum():,}, Zero at masked: {n_zero_at_masked:,}")
            
            if n_zero_at_masked == masked_locations.sum():
                print(f"    ✓ CONSISTENT")
            else:
                print(f"    ⚠️ INCONSISTENT: {masked_locations.sum() - n_zero_at_masked:,} non-zero values at masked locations")
                consistency_ok = False

        if consistency_ok:
            print(f"\n✓ MASKING IS CONSISTENT")
        else:
            print(f"\n⚠️ WARNING: Masking inconsistencies detected")
                
        print(f"\n[PRE-TRAINING VALIDATION]\n")
        print(f"Checking training target for problematic patterns...")

        # Extract data and mask channels from target
        target_data = y_train_target[..., 0]
        target_mask = y_train_target[..., 1]

        n_total_pixels = target_mask.size
        n_valid_pixels = np.sum(target_mask == 1.0)
        n_masked_pixels = np.sum(target_mask == 0.0)

        print(f"  y_train_target:")
        print(f"    Total pixels: {n_total_pixels:,}")
        print(f"    Valid pixels: {n_valid_pixels:,} ({n_valid_pixels/n_total_pixels*100:.1f}%)")
        print(f"    Masked pixels: {n_masked_pixels:,} ({n_masked_pixels/n_total_pixels*100:.1f}%)")

        # Verify data=0 at masked locations
        data_at_masked = target_data[target_mask == 0.0]
        n_zero_at_masked = np.sum(data_at_masked == 0.0)
        print(f"    Data=0 at masked: {n_zero_at_masked:,} / {n_masked_pixels:,}")

        # Verify target integrity
        print("\nTarget integrity:")
        target_data = y_train_target[..., 0]
        target_mask = y_train_target[..., 1]
        print(f"  Target shape: {y_train_target.shape}")
        print(f"  Valid pixels: {np.sum(target_mask == 1.0):,}")
        print(f"  Masked pixels: {np.sum(target_mask == 0.0):,}")
        print(f"  Data range (valid): [{target_data[target_mask==1.0].min():.3f}, {target_data[target_mask==1.0].max():.3f}]")
        print(f"  Data at masked (should be 0): {np.unique(target_data[target_mask==0.0])}")

        # Train model
        print("\nStarting training...")
        if train_data is not None:
            # Random windows over the Po Valley, redrawn every epoch (batch size set by the dataset)
            history = model.fit(
                x=train_data,
                validation_data=val_data,
                validation_batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )
        else:
            history = model.fit(
                x=train_inputs,
                y=y_train_target,  # This comes from the new code
                validation_data=(
                    [X_val_t2m] + X_val_aux_list + y_val_aux_list,
                    y_val_target
                ),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=callbacks,
                verbose=1
            )
        
        # Refuse to persist a diverged run: NaNDetectionCallback lets fit()
        # return normally after setting stop_training=True, and if the blow-up
        # happened before EarlyStopping stored a "best", restore_best_weights
        # has nothing to restore — saving here would stamp a garbage checkpoint
        # as config-valid.
        final_loss = history.history.get("loss", [np.nan])[-1]
        if not np.isfinite(final_loss):
            raise RuntimeError(
                f"Training diverged (final loss = {final_loss}); refusing to save the "
                f"model or its config sidecar."
            )

        # Save model + hyperparameter sidecar BEFORE plotting: _save_fig re-raises
        # on failure, and a plotting error must not cost the trained weights or
        # the sidecar that later runs use to verify the checkpoint.
        model.save(MODEL_PATH)
        print(f"✓ Model saved to {MODEL_PATH}")

        with open(config_path, "w") as f:
            json.dump(current_config, f, indent=2)
        print(f"✓ Training hyperparameters recorded to {config_path}")

        # Plot training history
        plot_training_history(
            history,
            out_path=LOSS_PLOT,
            metrics=['loss', 'dynamic_masked_rmse'],
            figsize=(12, 5),
            verbose=True
        )

    return model, val_inputs, history