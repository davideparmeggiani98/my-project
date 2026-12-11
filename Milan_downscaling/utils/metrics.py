import numpy as np
from sklearn.metrics import r2_score
from utils.baseline import compare_with_baseline, create_bilinear_baseline
from scipy.stats import norm
import os
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from utils.uncertainty import estimation
from utils.denormalization import denormalize_predictions
from utils.dropout import predict_mc_dropout, diagnose_uncertainty

# NOTE: not a hardcoded absolute path anymore — derived relative to this
# file's own location (project root == parent of utils/). Only used as a
# last-resort default; callers should pass `output_dir` explicitly.
OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")


def evaluate_srdrnn_predictions(y_true, y_pred, s, mask = None, scaler=None, uncertainty=None,
                                metrics=['rmse', 'mae', 'r2', 'bias', 'kge', 'var', 'uncertainty'],
                                verbose=True, output_dir=None):
    """
    Evaluate SRDRNN predictions with various metrics.
    """
    # Resolve output directory dynamically (no hardcoded absolute path)
    if output_dir is None:
        output_dir = os.getcwd()

    if verbose:
        print("\n" + "="*60)
        print("EVALUATING SRDRNN PREDICTIONS")
        print("="*60)

    # Work with first channel only (t2m)
    y_true_ch = y_true
    y_pred_ch = y_pred
    uncertainty_ch = uncertainty
    
    if verbose:
        print(f"\n[INPUT DATA]")
        print(f"  y_true shape: {y_true_ch.shape}")
        print(f"  y_pred shape: {y_pred_ch.shape}")
        if uncertainty_ch is not None:
            print(f"  uncertainty shape: {uncertainty_ch.shape}")
        print(f"  Calibration factor (s): {s:.4f}")
    
    # Diagnose uncertainty quality
    if uncertainty_ch is not None and verbose:
        print("\n[UNCERTAINTY DIAGNOSTICS]")
        try:
            diagnostics = diagnose_uncertainty(
                y_true=y_true_ch,
                y_pred=y_pred_ch,
                uncertainty=uncertainty_ch / s,  # Pass uncalibrated uncertainty
                s=s,
                output_dir=output_dir,
                save_plots=True,
                verbose=True
            )
            print(f"✓ Diagnostics complete")
            print(f"  RMSE: {diagnostics['rmse']:.4f}")
            print(f"  Calibration quality (std of standardized residuals): {diagnostics['std_standardized_residual']:.4f}")
            print(f"  Target: 1.0 (well-calibrated)")
        except Exception as e:
            print(f"  Warning: Could not diagnose uncertainty: {e}")
    
    # Flatten arrays
    y_true_flat = y_true_ch.flatten()
    y_pred_flat = y_pred_ch.flatten()

    # ========================================
    # MASK OUT NaNs AND SENTINEL VALUES (-9999)
    # ========================================

    valid_mask = (~np.isnan(y_true_flat)) & (~np.isnan(y_pred_flat))

    if not np.any(valid_mask):
        raise ValueError("No valid (non-NaN, non-sentinel) samples available for metric computation.")
    
    n_valid = np.sum(valid_mask)
    n_total = len(y_true_flat)
    n_nan_true = np.sum(np.isnan(y_true_flat))
    n_nan_pred = np.sum(np.isnan(y_pred_flat))

    
    if verbose:
        print(f"\n[DATA FILTERING]")
        print(f"  Total samples: {n_total}")
        print(f"  Valid samples: {n_valid} ({n_valid/n_total*100:.1f}%)")
        print(f"  Filtered (NaN in y_true): {n_nan_true}")
        print(f"  Filtered (NaN in y_pred): {n_nan_pred}")
        print(f"  Total filtered: {n_total - n_valid}")
    
    y_true_flat = y_true_flat[valid_mask]
    y_pred_flat = y_pred_flat[valid_mask]
    
    if uncertainty_ch is not None:
        uncertainty_flat = uncertainty_ch.flatten()[valid_mask]
    else:
        uncertainty_flat = None

    # ========================================
    # COMPUTE METRICS
    # ========================================
    results = {}
    
    if verbose:
        print(f"\n[COMPUTED METRICS]")

    if 'rmse' in metrics:
        results['RMSE'] = np.sqrt(np.mean((y_true_flat - y_pred_flat) ** 2))
        if verbose:
            print(f"  RMSE: {results['RMSE']:.4f}")

    if 'mse' in metrics:
        results['MSE'] = np.mean((y_true_flat - y_pred_flat) ** 2)
        if verbose:
            print(f"  MSE: {results['MSE']:.4f}")

    if 'mae' in metrics:
        results['MAE'] = np.mean(np.abs(y_true_flat - y_pred_flat))
        if verbose:
            print(f"  MAE: {results['MAE']:.4f}")

    if 'r2' in metrics:
        try:
            results['R2'] = r2_score(y_true_flat, y_pred_flat)
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not compute R²: {e}")
            results['R2'] = np.nan
        if verbose:
            print(f"  R² Score: {results['R2']:.4f}")

    if 'bias' in metrics:
        results['Bias'] = np.mean(y_pred_flat - y_true_flat)
        if verbose:
            print(f"  Bias: {results['Bias']:.4f}")

    if 'kge' in metrics:
        try:
            r = np.corrcoef(y_true_flat, y_pred_flat)[0, 1]
            if np.isnan(r):
                r = 0  # Handle case where correlation cannot be computed
            
            std_true = np.std(y_true_flat)
            std_pred = np.std(y_pred_flat)
            mean_true = np.mean(y_true_flat)
            mean_pred = np.mean(y_pred_flat)
            
            if std_true != 0 and mean_true != 0:
                alpha = std_pred / std_true
                beta = mean_pred / mean_true
                kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
            else:
                kge = np.nan
                
            results['KGE'] = kge
            if verbose:
                print(f"  KGE: {kge:.4f}")
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not compute KGE: {e}")
            results['KGE'] = np.nan

    if 'var' in metrics:
        results['VAR'] = np.var(y_pred_flat - y_true_flat)
        if verbose:
            print(f"  Variance: {results['VAR']:.4f}")

    # ========================================
    # UNCERTAINTY COVERAGE
    # ========================================
    if 'uncertainty' in metrics and uncertainty_ch is not None:
        if verbose:
            print(f"\n[UNCERTAINTY COVERAGE]")
            print("  Computing confidence interval coverage...")
        
        z_values = [1.0, 1.64, 1.96, 2.58]  # ~68%, 90%, 95%, 99%
        for z in z_values:
            lower = y_pred_ch - z * uncertainty_ch
            upper = y_pred_ch + z * uncertainty_ch
            lower_flat = lower.flatten()[valid_mask]
            upper_flat = upper.flatten()[valid_mask]
            coverage = np.mean((y_true_flat >= lower_flat) & (y_true_flat <= upper_flat))
            coverage_percent = int((2*norm.cdf(z) - 1) * 100 + 0.5)
            results[f"Coverage_{coverage_percent}%"] = coverage
            if verbose:
                print(f"  {coverage_percent}% CI coverage: {coverage:.2%}")

    return results


def evaluate_model_complete(model, X_test_low_t2m, X_test_low_aux, y_aux_fine, y_test_high, s, scaler_high=None, 
                          create_baseline=True, use_mc_dropout=False, T=100, output_dir=None, verbose=True,
                          y_pred_denorm=None, uncertainty_denorm=None):
    """
    Complete evaluation of the model including predictions, uncertainty, and baseline comparison.
    """
    
    if verbose:
        print("\nCOMPLETE MODEL EVALUATION\n")
    
    # Set output directory
    if output_dir is None:
        output_dir = os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    # ========================================
    # NORMALIZE INPUTS TO LISTS
    # ========================================
    # Handle both single arrays and lists of arrays
    if not isinstance(X_test_low_aux, list):
        X_test_low_aux_list = [X_test_low_aux]
    else:
        X_test_low_aux_list = X_test_low_aux
    
    if not isinstance(y_aux_fine, list):
        y_aux_fine_list = [y_aux_fine]
    else:
        y_aux_fine_list = y_aux_fine
    
    num_aux_vars = len(X_test_low_aux_list)
    
    if verbose:
        print(f"\n[INPUT DATA\n")
        print(f"  X_test_low_t2m: {X_test_low_t2m.shape}")
        print(f"  Number of auxiliary variables: {num_aux_vars}")
        for i, (aux_low, aux_fine) in enumerate(zip(X_test_low_aux_list, y_aux_fine_list)):
            print(f"    Aux var {i+1} (low):  {aux_low.shape}")
            print(f"    Aux var {i+1} (fine): {aux_fine.shape}")

    # ========================================
    # MAKE PREDICTIONS (or use pre-computed)
    # ========================================
    if y_pred_denorm is None:
        # Need to compute predictions
        if verbose:
            print("\n[PREDICTIONS]")
        
        # Construct full input list for model
        test_inputs = [X_test_low_t2m] + X_test_low_aux_list + y_aux_fine_list
        
        if use_mc_dropout:
            if verbose:
                print(f"  Using MC Dropout with T={T} samples...")
            
            # predict_mc_dropout returns DENORMALIZED predictions and uncertainty
            y_pred_denorm, uncertainty_denorm = predict_mc_dropout(
                model, test_inputs, scaler_high, T=T, return_samples=False, 
                calibration_factor=s, verbose=True
            )
            
            if verbose:
                print(f"  ✓ MC Dropout predictions complete")
                print(f"    Predictions shape: {y_pred_denorm.shape}")
                print(f"    Uncertainty shape: {uncertainty_denorm.shape}")
                print(f"    Predictions range: [{y_pred_denorm.min():.2f}, {y_pred_denorm.max():.2f}]")
                print(f"    Uncertainty range: [{uncertainty_denorm.min():.4f}, {uncertainty_denorm.max():.4f}]")
        else:
            if verbose:
                print("  Using deterministic prediction (no uncertainty)...")
            
            # Standard prediction (returns normalized)
            y_pred_norm = model.predict(test_inputs, verbose=0)
            
            # Denormalize
            y_pred_denorm = denormalize_predictions(y_pred_norm, scaler_high, verbose=verbose)
            uncertainty_denorm = None
            
            if verbose:
                print(f"  ✓ Deterministic prediction complete")
                print(f"    Predictions shape: {y_pred_denorm.shape}")
                print(f"    Predictions range: [{y_pred_denorm.min():.2f}, {y_pred_denorm.max():.2f}]")
    else:
        # Use pre-computed predictions
        if verbose:
            print("\n[PREDICTIONS]")
            print("  Using pre-computed predictions (skipping inference)")
            print(f"    Predictions shape: {y_pred_denorm.shape}")
            print(f"    Predictions range: [{y_pred_denorm.min():.2f}, {y_pred_denorm.max():.2f}]")
            if uncertainty_denorm is not None:
                print(f"    Uncertainty shape: {uncertainty_denorm.shape}")
                print(f"    Uncertainty range: [{uncertainty_denorm.min():.4f}, {uncertainty_denorm.max():.4f}]")

    # ========================================
    # DENORMALIZE GROUND TRUTH
    # ========================================
    if verbose:
        print("\n[GROUND TRUTH]")
        print("  Denormalizing ground truth...")
    
    # Extract first channel (T2m) from ground truth
    y_test_high_t2m = y_test_high[..., 0:1]
    y_test_high_t2m_denorm = denormalize_predictions(y_test_high_t2m, scaler_high, verbose=verbose).squeeze(-1)
    
    # The mask channel tells us which pixels were originally NaN
    mask_channel = y_test_high[..., 1]  # Shape: (N, H, W)

    if verbose:
        print(f"\n[RESTORING NaN FROM MASK]")
        n_masked = np.sum(mask_channel == 0)
        n_total = mask_channel.size
        print(f"  Pixels to mask (mask=0): {n_masked:,} / {n_total:,} ({n_masked/n_total*100:.1f}%)")

    # Set to NaN where mask is 0 (was originally NaN)
    y_test_high_t2m_denorm = np.where(mask_channel == 1, y_test_high_t2m_denorm, np.nan)

    if verbose:
        n_nan_restored = np.sum(np.isnan(y_test_high_t2m_denorm))
        print(f"  NaN values restored: {n_nan_restored:,}")
        print(f"  Valid values: {n_total - n_nan_restored:,}")

    if verbose:
        print(f"  Ground truth shape: {y_test_high_t2m_denorm.shape}")
        print(f"  Ground truth range: [{np.nanmin(y_test_high_t2m_denorm):.2f}, {np.nanmax(y_test_high_t2m_denorm):.2f}]")

    # The model predicts values EVERYWHERE, including masked regions
    # We must set predictions to NaN where ground truth is NaN
    # This ensures we only evaluate on truly valid pixels

    if y_pred_denorm.ndim == 4:
        y_pred_denorm = y_pred_denorm.squeeze(-1)  # ← ADD THIS LINE
    if verbose:
        print("\n[MASKING PREDICTIONS]")
        n_pred_before = np.sum(~np.isnan(y_pred_denorm))
    
    # Mask predictions where ground truth is NaN
    y_pred_denorm = np.where(np.isnan(y_test_high_t2m_denorm), np.nan, y_pred_denorm)

    if verbose:
        n_pred_nan = np.sum(np.isnan(y_pred_denorm))
        n_true_nan = np.sum(np.isnan(y_test_high_t2m_denorm))
        print(f"\n[VERIFICATION]")
        print(f"  NaN in predictions: {n_pred_nan:,}")
        print(f"  NaN in ground truth: {n_true_nan:,}")
        if n_pred_nan == n_true_nan:
            print(f"  ✓ Masks match perfectly!")
        else:
            print(f"  ⚠️  WARNING: Masks don't match! Difference: {abs(n_pred_nan - n_true_nan):,}")
    
    if verbose:
        n_pred_after = np.sum(~np.isnan(y_pred_denorm))
        n_masked = n_pred_before - n_pred_after
        print(f"  Predictions masked at ground truth NaN locations: {n_masked:,}")
        print(f"  Valid prediction samples: {n_pred_after:,} (before: {n_pred_before:,})")
    
    # ========================================
    # DIAGNOSTIC: Check prediction quality
    # ========================================
    if verbose:
        print("\n[PREDICTION QUALITY DIAGNOSTIC]")
        valid_pred = y_pred_denorm[~np.isnan(y_pred_denorm)]
        valid_true = y_test_high_t2m_denorm[~np.isnan(y_test_high_t2m_denorm)]
        
        if len(valid_pred) > 0:
            print(f"  Predictions stats (valid pixels only):")
            print(f"    Min: {np.min(valid_pred):.2f}")
            print(f"    Max: {np.max(valid_pred):.2f}")
            print(f"    Mean: {np.mean(valid_pred):.2f}")
            print(f"    Std: {np.std(valid_pred):.2f}")
            print(f"  Ground truth stats (valid pixels only):")
            print(f"    Min: {np.min(valid_true):.2f}")
            print(f"    Max: {np.max(valid_true):.2f}")
            print(f"    Mean: {np.mean(valid_true):.2f}")
            print(f"    Std: {np.std(valid_true):.2f}")
            
            # Check if predictions are all the same value
            if np.std(valid_pred) < 0.1:
                print(f"  ⚠️  WARNING: Predictions have very low variance (std={np.std(valid_pred):.4f})")
                print(f"      This suggests the model is predicting almost constant values!")
            
            # Check if predictions are in reasonable range
            if np.min(valid_pred) < 200 or np.max(valid_pred) > 330:
                print(f"  ⚠️  WARNING: Predictions contain unrealistic temperature values!")
                print(f"      Valid range for temperature should be ~250-320 K")

    # ========================================
    # PLOT DISTRIBUTIONS
    # ========================================
    if verbose:
        print("\n[CREATING DISTRIBUTION PLOTS]")
    
    try:
        # Same sign convention as Bias/VAR below and scatter_plot.py: pred − obs
        residuals = y_pred_denorm.flatten() - y_test_high_t2m_denorm.flatten()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Ground truth distribution
        sns.histplot(y_test_high_t2m_denorm.flatten(), bins=50, kde=True, ax=axes[0])
        axes[0].set_title("Ground Truth Distribution")
        axes[0].set_xlabel("Temperature (K)")
        
        # Predictions distribution
        sns.histplot(y_pred_denorm.flatten(), bins=50, kde=True, ax=axes[1])
        axes[1].set_title("Predictions Distribution")
        axes[1].set_xlabel("Temperature (K)")
        
        # Residuals distribution
        sns.histplot(residuals, bins=50, kde=True, ax=axes[2])
        axes[2].set_title("Residuals Distribution")
        axes[2].set_xlabel("Residual (pred − obs) (K)")
        axes[2].axvline(x=0, color='r', linestyle='--', label='Zero')
        axes[2].legend()
        
        plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
        plot_path = os.path.join(output_dir, 'distribution_inference.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if verbose:
            print(f"  ✓ Distribution plots saved to {plot_path}")
    except Exception as e:
        if verbose:
            print(f"  Warning: Could not create distribution plots: {e}")

    # ========================================
    # EVALUATE SRDRNN
    # ========================================
    if verbose:
        print("\n[SRDRNN EVALUATION]")
    
    srdrnn_results = evaluate_srdrnn_predictions(
        y_test_high_t2m_denorm,
        y_pred_denorm,
        s,
        uncertainty=uncertainty_denorm,
        metrics=['rmse', 'mae', 'r2', 'bias', 'kge', 'var', 'uncertainty'],
        verbose=verbose,
        output_dir=output_dir
    )

    evaluation_results = {'SRDRNN': srdrnn_results}

    # Include uncertainty in results
    if uncertainty_denorm is not None:
        # Restrict to valid pixels only — same mask used for every other
        # metric in this function (derived from ground-truth NaNs, see
        # y_test_high_t2m_denorm above) — so out-of-domain/invalid cells
        # don't skew the reported "typical uncertainty" numbers.
        uncertainty_for_stats = uncertainty_denorm
        if uncertainty_for_stats.ndim == 4:
            uncertainty_for_stats = uncertainty_for_stats.squeeze(-1)
        valid_uncertainty_mask = (~np.isnan(y_test_high_t2m_denorm)) & (~np.isnan(uncertainty_for_stats))
        uncertainty_valid = uncertainty_for_stats[valid_uncertainty_mask]

        evaluation_results['Uncertainty_Stats'] = {
            'mean': float(uncertainty_valid.mean()),
            'std': float(uncertainty_valid.std()),
            'min': float(uncertainty_valid.min()),
            'max': float(uncertainty_valid.max()),
            'median': float(np.median(uncertainty_valid))
        }

    # ========================================
    # BASELINE COMPARISON
    # ========================================
    if create_baseline:
        if verbose:
            print("\n[BASELINE COMPARISON]")
            print("  Creating bilinear interpolation baseline...")
        
        try:
            target_shape = y_test_high.shape[1:3]  # (height, width)
            
            # Concatenate all low-res inputs (t2m + all auxiliary variables)
            X_test_low_combined = np.concatenate(
                [X_test_low_t2m] + X_test_low_aux_list, 
                axis=-1
            )
            
            if verbose:
                print(f"  Combined low-res input shape: {X_test_low_combined.shape}")
            
            y_baseline_norm = create_bilinear_baseline(
                X_test_low_combined, 
                target_shape,
                verbose=verbose
            )
            
            # Extract t2m channel and denormalize
            y_baseline_t2m_norm = y_baseline_norm[..., 0:1]
            y_baseline_denorm = denormalize_predictions(
                y_baseline_t2m_norm, 
                scaler_high,
                verbose=verbose
            ).squeeze(-1)  # Remove last dimension: (N,H,W,1) -> (N,H,W)

            # Then restore NaN
            mask_channel = y_test_high[..., 1]
            y_baseline_denorm = np.where(mask_channel == 1, y_baseline_denorm, np.nan)

            if verbose:
                print("\n  Comparing SRDRNN vs Bilinear baseline...")
            
            comparison = compare_with_baseline(
                y_true=y_test_high_t2m_denorm,
                y_pred=y_pred_denorm,
                s=s,
                y_baseline=y_baseline_denorm,
                scaler=None,  # Already denormalized
                method_names=['SRDRNN', 'Bilinear']
            )
            evaluation_results['Comparison'] = comparison
            
            if verbose:
                print("  ✓ Baseline comparison complete")
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not create baseline comparison: {e}")
                import traceback
                traceback.print_exc()
            evaluation_results['Comparison'] = None
    
    if verbose:
        print("\n" + "="*60)
        print("✓ EVALUATION COMPLETE")
        print("="*60 + "\n")

    return evaluation_results, y_pred_denorm, uncertainty_denorm