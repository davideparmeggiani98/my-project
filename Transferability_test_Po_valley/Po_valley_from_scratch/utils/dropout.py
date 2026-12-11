import numpy as np
from sklearn.metrics import r2_score
from scipy.stats import norm
from scipy import stats
import os
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from utils.uncertainty import estimation
from utils.denormalization import denormalize_predictions, denormalize_uncertainty


def predict_mc_dropout(model, inputs, scaler_high=None, T=50, return_samples=False, 
                       calibration_factor=None, verbose=True, save_path=None, load_existing=True, overwrite=False):
    """
    Perform MC Dropout for uncertainty estimation.
    
    This function runs T stochastic forward passes with dropout active during inference
    to estimate prediction uncertainty. Returns predictions and uncertainty in the
    ORIGINAL (denormalized) scale.
    """
    
    if verbose:
        print("\n" + "="*60)
        print("MC DROPOUT PREDICTION")
        print("="*60)

    # If requested, try to load cached results to avoid recomputation
    if save_path is not None and load_existing and not overwrite:
        try:
            if not save_path.endswith('.npz'):
                save_path = save_path + '.npz'
            if os.path.exists(save_path):
                if verbose:
                    print(f"[CACHE] Loading existing MC dropout results from {save_path}")
                data = np.load(save_path, allow_pickle=True)
                mean_denorm = data['mean_denorm']
                std_denorm = data['std_denorm']
                if return_samples and 'samples_denorm' in data:
                    samples_denorm = data['samples_denorm']
                    return mean_denorm, std_denorm, samples_denorm
                else:
                    return mean_denorm, std_denorm
        except Exception as e:
            if verbose:
                print(f"[CACHE] Could not load cache ({e}), continuing to compute...")
    
    # ========================================
    # INPUT VALIDATION AND SETUP
    # ========================================
    # Handle both list and individual array inputs
    if isinstance(inputs, (list, tuple)):
        input_list = list(inputs)
    else:
        # Backward compatibility: if a single array is passed
        input_list = [inputs]
    
    if len(input_list) == 0:
        raise ValueError("inputs must contain at least one array")
    
    # Validate all inputs
    num_samples = None
    for i, inp in enumerate(input_list):
        if inp is None:
            raise ValueError(f"Input {i} is None")
        if inp.ndim != 4:
            raise ValueError(f"Expected input {i} to be 4D, got shape={inp.shape}")
        if num_samples is None:
            num_samples = inp.shape[0]
        elif inp.shape[0] != num_samples:
            raise ValueError(
                f"Sample count mismatch: input 0 has {num_samples}, input {i} has {inp.shape[0]}"
            )
    
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    
    # Check for NaNs in provided inputs and provide diagnostics
    nan_messages = []
    for i, inp in enumerate(input_list):
        if np.any(np.isnan(inp)):
            cnt = int(np.isnan(inp).sum())
            idxs = np.argwhere(np.isnan(inp))
            sample_idxs = idxs[:5].tolist() if idxs.size else []
            nan_messages.append(f"Input {i} contains {cnt} NaNs; first indices: {sample_idxs}")

    if nan_messages:
        msg = "Input data contains NaN values:\n" + "\n".join(nan_messages)
        msg += ("\nHint: inspect preprocessing, masks or data loaders for missing values. "
                "If you want automatic imputation, call this function after cleaning/imputing inputs.")
        raise ValueError(msg)
    
    if verbose:
        print(f"\n[CONFIGURATION]")
        for i, inp in enumerate(input_list):
            print(f"  Input {i} shape: {inp.shape}")
        print(f"  Number of MC samples (T): {T}")
        print(f"  Return all samples: {return_samples}")
        if calibration_factor is not None:
            print(f"  Calibration factor: {calibration_factor:.4f}")
    
    # ========================================
    # MC DROPOUT SAMPLING (IN NORMALIZED SPACE)
    # ========================================
    if verbose:
        print(f"\n[SAMPLING]")
        print(f"  Running {T} stochastic forward passes...")
    
    # Use Welford's algorithm to compute running mean and variance without storing all samples
    mean = None
    M2 = None
    stored_samples = [] if return_samples else None

    try:
        for i in range(T):
            if verbose and (i % max(1, T // 10) == 0 or i == T - 1):
                progress = (i + 1) / T * 100
                print(f"  Progress: {i+1}/{T} ({progress:.1f}%)")

            # Forward pass with dropout ACTIVE (training=True)
            # Pass all inputs as a list to the model
            pred_norm = model(input_list, training=True)

            # Convert to numpy if needed
            if hasattr(pred_norm, "numpy"):
                pred_norm = pred_norm.numpy()

            # Validate output
            if np.any(np.isnan(pred_norm)) or np.any(np.isinf(pred_norm)):
                raise RuntimeError(f"Prediction {i} contains NaN or Inf values")

            # For stable accumulation, use float64
            pred64 = np.array(pred_norm, dtype=np.float64)
            if mean is None:
                mean = pred64.copy()
                M2 = np.zeros_like(mean, dtype=np.float64)
            else:
                delta = pred64 - mean
                t = i + 1
                mean += delta / t
                M2 += delta * (pred64 - mean)

            if return_samples:
                stored_samples.append(pred_norm)

    except Exception as e:
        raise RuntimeError(f"Failed during MC Dropout sampling at iteration {i}: {e}")

    # Compute final mean/std
    if T > 1:
        var = M2 / (T - 1)
        std = np.sqrt(np.maximum(var, 0.0))
    else:
        std = np.zeros_like(mean)

    # Cast back to float32 for downstream
    mean_norm = mean.astype(np.float32)
    std_norm = std.astype(np.float32)

    if verbose:
        print(f"  ✓ Sampling complete")
        print(f"  Mean shape (normalized): {mean_norm.shape}")
        print(f"  Std shape (normalized): {std_norm.shape}")
        print(f"  Mean range: [{mean_norm.min():.4f}, {mean_norm.max():.4f}]")
        print(f"  Std range: [{std_norm.min():.6f}, {std_norm.max():.6f}]")
    
    # ========================================
    # DENORMALIZE TO ORIGINAL SCALE
    # ========================================
    if verbose:
        print(f"\n[DENORMALIZATION]")
    
    # Denormalize mean prediction
    mean_denorm = denormalize_predictions(
        mean_norm, 
        scaler_high,
        verbose=verbose
    )
    
    # Denormalize uncertainty (std scales differently than mean!)
    if scaler_high is not None:
        std_denorm = denormalize_uncertainty(
            std_norm,
            scaler=scaler_high,
            channel_idx=0,  # Assuming single channel (t2m)
            verbose=verbose
        )
    else:
        std_denorm = std_norm
        if verbose:
            print("  No scaler provided for uncertainty denormalization")
    
    # Apply calibration if provided
    if calibration_factor is not None:
        if verbose:
            print(f"\n[CALIBRATION]")
            print(f"  Applying calibration factor: {calibration_factor:.4f}")
            print(f"  Before: std range [{std_denorm.min():.6f}, {std_denorm.max():.6f}]")
        
        std_denorm = std_denorm * calibration_factor
        
        if verbose:
            print(f"  After: std range [{std_denorm.min():.6f}, {std_denorm.max():.6f}]")
    
    if verbose:
        print(f"\n[FINAL RESULTS (Original Scale)]")
        print(f"  Mean prediction range: [{mean_denorm.min():.2f}, {mean_denorm.max():.2f}]")
        print(f"  Uncertainty range: [{std_denorm.min():.4f}, {std_denorm.max():.4f}]")
        print("\n" + "="*60 + "\n")
    
    # ========================================
    # RETURN RESULTS
    # ========================================
    if return_samples:
        # Denormalize all samples if requested
        if stored_samples is None:
            raise RuntimeError("return_samples=True requested but samples were not stored. Set return_samples=True to store samples (may be memory heavy).")
        if verbose:
            print("[INFO] Denormalizing all stored samples (this may take time and memory)...")

        samples_denorm = np.zeros_like(np.stack(stored_samples, axis=0))
        for i in range(T):
            samples_denorm[i] = denormalize_predictions(
                stored_samples[i],
                scaler_high,
                verbose=False
            )

        # Save results if requested
        if save_path is not None:
            try:
                if not save_path.endswith('.npz'):
                    save_path = save_path + '.npz'
                if verbose:
                    print(f"[CACHE] Saving MC dropout results to {save_path}")
                np.savez_compressed(save_path,
                                    mean_denorm=mean_denorm,
                                    std_denorm=std_denorm,
                                    samples_denorm=samples_denorm,
                                    T=T,
                                    calibration_factor=calibration_factor)
            except Exception as e:
                if verbose:
                    print(f"[CACHE] Warning: could not save results: {e}")

        return mean_denorm, std_denorm, samples_denorm
    else:
        # Save results if requested
        if save_path is not None:
            try:
                if not save_path.endswith('.npz'):
                    save_path = save_path + '.npz'
                if verbose:
                    print(f"[CACHE] Saving MC dropout results to {save_path}")
                np.savez_compressed(save_path,
                                    mean_denorm=mean_denorm,
                                    std_denorm=std_denorm,
                                    T=T,
                                    calibration_factor=calibration_factor)
            except Exception as e:
                if verbose:
                    print(f"[CACHE] Warning: could not save results: {e}")

        return mean_denorm, std_denorm


def diagnose_uncertainty(y_true, y_pred, uncertainty, s, scaler=None, 
                        output_dir=None, save_plots=True, verbose=True):
    """
    Comprehensive uncertainty diagnostics to identify calibration issues.
    
    Parameters:
    -----------
    y_true : np.ndarray
        Ground truth values (denormalized)
    y_pred : np.ndarray
        Predicted values (denormalized)
    uncertainty : np.ndarray
        Uncertainty estimates (denormalized, uncalibrated)
    s : float
        Calibration scaling factor
    scaler : sklearn scaler, optional
        Scaler (not used, kept for API compatibility)
    output_dir : str, optional
        Directory to save diagnostic plots. If None, uses current directory
    save_plots : bool
        If True, save diagnostic plots (default: True)
    verbose : bool
        If True, print diagnostic information (default: True)
    
    Returns:
    --------
    dict
        Dictionary containing diagnostic results
    """
    
    if verbose:
        print("\n" + "="*60)
        print("UNCERTAINTY DIAGNOSTICS")
        print("="*60)
    
    # Set output directory
    if output_dir is None:
        output_dir = os.getcwd()
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    
    if y_true.shape != uncertainty.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs uncertainty {uncertainty.shape}"
        )
    
    if verbose:
        print(f"\n[INPUT DATA]")
        print(f"  Shape: {y_true.shape}")
        print(f"  Calibration factor (s): {s:.4f}")
    
    # ========================================
    # FLATTEN AND FILTER
    # ========================================
    y_pred_flat = y_pred.flatten()
    y_true_flat = y_true.flatten()
    uncertainty_flat = uncertainty.flatten()
    
    # Remove NaN values
    valid_mask = ~np.isnan(y_pred_flat) & ~np.isnan(y_true_flat) & ~np.isnan(uncertainty_flat)
    
    if verbose:
        n_valid = np.sum(valid_mask)
        n_total = len(y_pred_flat)
        print(f"\n[DATA FILTERING]")
        print(f"  Total samples: {n_total}")
        print(f"  Valid samples: {n_valid} ({n_valid/n_total*100:.1f}%)")
    
    y_pred_flat = y_pred_flat[valid_mask]
    y_true_flat = y_true_flat[valid_mask]
    uncertainty_flat = uncertainty_flat[valid_mask]
    
    # Apply calibration
    uncertainty_cal = s * uncertainty_flat
    
    if verbose:
        print(f"\n[STATISTICS]")
        print(f"  Predictions:")
        print(f"    Mean: {y_pred_flat.mean():.2f}")
        print(f"    Std: {y_pred_flat.std():.2f}")
        print(f"    Range: [{y_pred_flat.min():.2f}, {y_pred_flat.max():.2f}]")
        print(f"  Ground truth:")
        print(f"    Mean: {y_true_flat.mean():.2f}")
        print(f"    Std: {y_true_flat.std():.2f}")
        print(f"    Range: [{y_true_flat.min():.2f}, {y_true_flat.max():.2f}]")
        print(f"  Uncertainty (uncalibrated):")
        print(f"    Mean: {uncertainty_flat.mean():.4f}")
        print(f"    Std: {uncertainty_flat.std():.4f}")
        print(f"    Range: [{uncertainty_flat.min():.4f}, {uncertainty_flat.max():.4f}]")
        print(f"  Uncertainty (calibrated):")
        print(f"    Mean: {uncertainty_cal.mean():.4f}")
        print(f"    Std: {uncertainty_cal.std():.4f}")
        print(f"    Range: [{uncertainty_cal.min():.4f}, {uncertainty_cal.max():.4f}]")
    
    # ========================================
    # COMPUTE DIAGNOSTICS
    # ========================================
    residuals = y_pred_flat - y_true_flat
    # Guard against exactly-zero (calibrated) uncertainty, which would
    # otherwise produce Inf/NaN standardized residuals.
    standardized_residuals = residuals / np.maximum(uncertainty_cal, 1e-12)
    
    diagnostics = {
        'mean_pred': float(y_pred_flat.mean()),
        'std_pred': float(y_pred_flat.std()),
        'mean_true': float(y_true_flat.mean()),
        'std_true': float(y_true_flat.std()),
        'mean_uncertainty_uncal': float(uncertainty_flat.mean()),
        'mean_uncertainty_cal': float(uncertainty_cal.mean()),
        'mean_abs_residual': float(np.abs(residuals).mean()),
        'rmse': float(np.sqrt(np.mean(residuals**2))),
        'mean_standardized_residual': float(standardized_residuals.mean()),
        'std_standardized_residual': float(standardized_residuals.std()),
        'calibration_factor': float(s)
    }
    
    if verbose:
        print(f"\n[CALIBRATION METRICS]")
        print(f"  Mean absolute residual: {diagnostics['mean_abs_residual']:.4f}")
        print(f"  RMSE: {diagnostics['rmse']:.4f}")
        print(f"  Mean standardized residual: {diagnostics['mean_standardized_residual']:.4f}")
        print(f"  Std standardized residual: {diagnostics['std_standardized_residual']:.4f}")
        print(f"    (Should be close to 1.0 if well-calibrated)")
    
    # ========================================
    # UNCERTAINTY CALIBRATION PLOT
    # ========================================
    if save_plots:
        if verbose:
            print(f"\n[CREATING DIAGNOSTIC PLOTS]")
        
        try:
            # Call estimation function for calibration plot
            n_samples, truth_sorted, mean_sorted, std_sorted = estimation(
                y_pred_flat, 
                uncertainty_cal, 
                y_true_flat, 
                output_dir=output_dir
            )
            
            if verbose:
                print(f"  ✓ Calibration curve computed")
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not compute calibration curve: {e}")
        
        # Create distribution plots
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            # Predictions distribution
            axes[0].hist(y_pred_flat, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
            axes[0].set_title('Predictions Distribution')
            axes[0].set_xlabel('Temperature (K)')
            axes[0].set_ylabel('Frequency')
            axes[0].grid(True, alpha=0.3)
            
            # Ground truth distribution
            axes[1].hist(y_true_flat, bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
            axes[1].set_title('Ground Truth Distribution')
            axes[1].set_xlabel('Temperature (K)')
            axes[1].set_ylabel('Frequency')
            axes[1].grid(True, alpha=0.3)
            
            # Calibrated uncertainty distribution
            axes[2].hist(uncertainty_cal, bins=50, color='salmon', edgecolor='black', alpha=0.7)
            axes[2].set_title(f'Calibrated Uncertainty (s={s:.3f})')
            axes[2].set_xlabel('Uncertainty (K)')
            axes[2].set_ylabel('Frequency')
            axes[2].grid(True, alpha=0.3)
            
            plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
            
            plot_path = os.path.join(output_dir, 'uncertainty_diagnostics.png')
            plt.savefig(plot_path, dpi=600, bbox_inches='tight')
            plt.close()  # Close before show to avoid clearing
            
            if verbose:
                print(f"  ✓ Distribution plots saved to {plot_path}")
        
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not create distribution plots: {e}")
        
        # Create standardized residuals plot
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Standardized residuals histogram
            axes[0].hist(standardized_residuals, bins=50, color='purple', 
                        edgecolor='black', alpha=0.7, density=True)
            # Overlay standard normal for comparison
            x = np.linspace(standardized_residuals.min(), standardized_residuals.max(), 100)
            axes[0].plot(x, norm.pdf(x, 0, 1), 'r-', linewidth=2, 
                        label='Standard Normal')
            axes[0].set_title('Standardized Residuals')
            axes[0].set_xlabel('Standardized Residual')
            axes[0].set_ylabel('Density')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Q-Q plot
            
            stats.probplot(standardized_residuals, dist="norm", plot=axes[1])
            axes[1].set_title('Q-Q Plot')
            axes[1].grid(True, alpha=0.3)
            
            plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
            
            plot_path = os.path.join(output_dir, 'standardized_residuals.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            if verbose:
                print(f"  ✓ Standardized residuals plot saved to {plot_path}")
        
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not create standardized residuals plot: {e}")
    
    if verbose:
        print("\n" + "="*60 + "\n")
    
    return diagnostics