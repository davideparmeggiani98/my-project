import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import scipy.stats as stats
import os
from typing import Tuple, Optional


# Module constants
_EPS = 1e-12  # Small epsilon to avoid division by zero
_DEFAULT_N_BINS = 10  # Default number of bins for reliability diagram


def estimation(mean, std, truth, n_bins=_DEFAULT_N_BINS, output_dir=None, 
               save_plots=True, verbose=True):
    
    #Estimate uncertainty calibration quality using reliability diagrams.
    
    if verbose:
        print("\n" + "="*60)
        print("UNCERTAINTY CALIBRATION ANALYSIS")
        print("="*60)
    
    # Set output directory
    if output_dir is None:
        output_dir = os.getcwd()
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    mean = np.asarray(mean).flatten()
    std = np.asarray(std).flatten()
    truth = np.asarray(truth).flatten()
    
    if len(mean) != len(std) or len(mean) != len(truth):
        raise ValueError(
            f"Array length mismatch: mean={len(mean)}, std={len(std)}, truth={len(truth)}"
        )
    
    if len(mean) == 0:
        raise ValueError("Input arrays are empty")
    
    # Remove NaN/Inf values
    valid_mask = (
        ~np.isnan(mean) & ~np.isnan(std) & ~np.isnan(truth) &
        ~np.isinf(mean) & ~np.isinf(std) & ~np.isinf(truth)
    )
    
    n_invalid = np.sum(~valid_mask)
    if n_invalid > 0:
        if verbose:
            print(f"[WARNING] Removed {n_invalid} invalid (NaN/Inf) samples")
        mean = mean[valid_mask]
        std = std[valid_mask]
        truth = truth[valid_mask]
    
    n_samples = len(mean)
    
    if n_samples < n_bins * 2:
        raise ValueError(
            f"Insufficient data: {n_samples} samples for {n_bins} bins "
            f"(need at least {n_bins * 2})"
        )
    
    # Check for negative uncertainties
    if np.any(std < 0):
        raise ValueError("Standard deviations cannot be negative")
    
    # Check for zero/very small uncertainties
    n_zero_std = np.sum(std < _EPS)
    if n_zero_std > 0:
        if verbose:
            print(f"[WARNING] {n_zero_std} samples have near-zero uncertainty (< {_EPS})")
    
    if verbose:
        print(f"\n[INPUT DATA]")
        print(f"  Samples: {n_samples}")
        print(f"  Predictions range: [{mean.min():.4f}, {mean.max():.4f}]")
        print(f"  Uncertainty range: [{std.min():.6f}, {std.max():.6f}]")
        print(f"  Truth range: [{truth.min():.4f}, {truth.max():.4f}]")
        print(f"  Number of bins: {n_bins}")
    
    # Sort all arrays by ascending uncertainty
    idx_std_sort = np.argsort(std)
    truth_sorted = truth[idx_std_sort]
    mean_sorted = mean[idx_std_sort]
    std_sorted = std[idx_std_sort]
    
    # ========================================
    # COMPUTE RESIDUALS
    # ========================================
    residuals = truth_sorted - mean_sorted  # Actual errors (not MSE!)
    
    if verbose:
        print(f"\n[RESIDUAL STATISTICS]")
        print(f"  Mean: {residuals.mean():.4f}")
        print(f"  Std: {residuals.std():.4f}")
        print(f"  MAE: {np.abs(residuals).mean():.4f}")
        print(f"  RMSE: {np.sqrt((residuals**2).mean()):.4f}")
    
    # ========================================
    # BIN-WISE CALIBRATION ANALYSIS
    # ========================================
    bin_size = n_samples // n_bins
    
    if verbose:
        print(f"\n[BINNING]")
        print(f"  Bin size: {bin_size} samples per bin")
    
    RMV = []  # Root Mean Variance (predicted uncertainty)
    RMSE = []  # Root Mean Squared Error (observed error)
    bin_centers = []  # Center uncertainty value for each bin
    
    for j in range(n_bins):
        start_idx = j * bin_size
        end_idx = (j + 1) * bin_size if j < n_bins - 1 else n_samples  # Include remainder in last bin
        
        # Extract bin data
        std_bin = std_sorted[start_idx:end_idx]
        residuals_bin = residuals[start_idx:end_idx]
        
        # RMV: Root of mean variance (predicted uncertainty)
        var_bin = std_bin ** 2
        RMV_j = np.sqrt(var_bin.mean())
        RMV.append(RMV_j)
        
        # RMSE: Root mean squared error (observed error)
        RMSE_j = np.sqrt((residuals_bin ** 2).mean())
        RMSE.append(RMSE_j)
        
        # Bin center (for plotting)
        bin_centers.append(std_bin.mean())
    
    RMV = np.array(RMV)
    RMSE = np.array(RMSE)
    bin_centers = np.array(bin_centers)
    
    if verbose:
        print(f"\n[CALIBRATION PER BIN]")
        print(f"  Bin    RMV (Pred)   RMSE (Obs)   Ratio (Obs/Pred)")
        print(f"  " + "-"*50)
        for j in range(n_bins):
            ratio = RMSE[j] / RMV[j] if RMV[j] > _EPS else np.nan
            print(f"  {j:2d}     {RMV[j]:8.4f}     {RMSE[j]:8.4f}     {ratio:8.4f}")
    
    # ========================================
    # CALIBRATION METRICS
    # ========================================
    # ENCE: Expected Normalized Calibration Error
    # Measures average relative deviation from perfect calibration
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_errors = np.abs(RMV - RMSE) / np.maximum(RMV, _EPS)
        ENCE = np.mean(relative_errors[np.isfinite(relative_errors)])
    
    # Cv: Coefficient of Variation
    # Measures dispersion of uncertainties
    Cv = std.std(ddof=1) / std.mean() if std.mean() > _EPS else np.nan
    
    # Skewness (G1): Measures asymmetry of prediction distribution
    if mean_sorted.std() > _EPS:
        std_cubed = mean_sorted.std(ddof=1) ** 3
        sum_cubed = np.sum((mean_sorted - mean_sorted.mean()) ** 3)
        g1 = (sum_cubed / n_samples) / std_cubed
    else:
        g1 = np.nan

    # Excess Kurtosis (G2): Measures tail heaviness of prediction distribution
    if mean_sorted.std() > _EPS:
        std_fourth = mean_sorted.std(ddof=1) ** 4
        sum_fourth = np.sum((mean_sorted - mean_sorted.mean()) ** 4)
        g2 = ((sum_fourth / n_samples) / std_fourth) - 3
    else:
        g2 = np.nan
    
    if verbose:
        print(f"\n[CALIBRATION METRICS]")
        print(f"  ENCE (Expected Normalized Calibration Error): {ENCE:.4f}")
        print(f"    Interpretation: {ENCE:.1%} average relative deviation")
        print(f"    Target: Close to 0 (perfect calibration)")
        print(f"  Cv (Coefficient of Variation): {Cv:.4f}")
        print(f"    Interpretation: Uncertainty dispersion")
        print(f"  G1 (Skewness): {g1:.4f}")
        print(f"    Interpretation: Distribution asymmetry (0=symmetric)")
        print(f"  G2 (Excess Kurtosis): {g2:.4f}")
        print(f"    Interpretation: Tail heaviness (0=normal)")
    
    # ========================================
    # CREATE RELIABILITY DIAGRAM
    # ========================================
    if save_plots:
        if verbose:
            print(f"\n[CREATING PLOTS]")
        
        try:
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # Plot calibration curve
            ax.plot(RMV, RMSE, "o-", linewidth=2, markersize=8, 
                   label="Model Calibration", color='steelblue')
            
            # Perfect calibration line
            min_val = min(RMV.min(), RMSE.min())
            max_val = max(RMV.max(), RMSE.max())
            ax.plot([min_val, max_val], [min_val, max_val], 
                   "k--", linewidth=2, label="Perfect Calibration", alpha=0.7)
            
            # Add ENCE as text
            ax.text(0.05, 0.95, f'ENCE = {ENCE:.4f}\nCv = {Cv:.4f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                   fontsize=11)
            
            ax.set_xlabel("RMV (Predicted Uncertainty)", fontsize=12)
            ax.set_ylabel("RMSE (Observed Error)", fontsize=12)
            ax.set_title("Reliability Diagram for Regression Uncertainty", fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            
            # Make square aspect ratio for better visualization
            ax.set_aspect('equal', adjustable='box')
            
            plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
            
            reliability_path = os.path.join(output_dir, 'reliability_diagram.png')
            plt.savefig(reliability_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            if verbose:
                print(f"  ✓ Reliability diagram saved to {reliability_path}")
        
        except Exception as e:
            if verbose:
                print(f"  [ERROR] Failed to create reliability diagram: {e}")
    
    # ========================================
    # CREATE Q-Q PLOT FOR RESIDUALS
    # ========================================
    if save_plots:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Standardized residuals z = (y - mu) / sigma. Raw residuals are a
            # scale mixture of normals under heteroscedastic (MC-dropout)
            # uncertainty, so they are non-normal even for a perfectly
            # calibrated model -- testing them against a single Gaussian says
            # nothing about calibration. z ~ N(0, 1) is the actual condition.
            z = residuals / np.maximum(std_sorted, _EPS)
            z_mu, z_sigma = z.mean(), z.std()

            # Q-Q plot for standardized residuals vs the standard normal
            stats.probplot(z, dist="norm", plot=axes[0])
            axes[0].set_title("Q-Q Plot: Standardized Residuals vs N(0, 1)", fontsize=12)
            axes[0].set_xlabel("Theoretical Quantiles (Normal)", fontsize=11)
            axes[0].set_ylabel("Ordered Standardized Residuals", fontsize=11)
            axes[0].grid(True, alpha=0.3)

            # Histogram of standardized residuals with the calibration target
            axes[1].hist(z, bins=50, density=True, alpha=0.7,
                        color='steelblue', edgecolor='black',
                        label='Standardized residuals')

            # Overlay N(0, 1): the distribution z must follow if calibrated
            x = np.linspace(z.min(), z.max(), 200)
            axes[1].plot(x, stats.norm.pdf(x, 0.0, 1.0), 'r-',
                        linewidth=2, label='Target: Normal(0, 1)')

            axes[1].set_xlabel("Standardized Residual (y - μ) / σ", fontsize=11)
            axes[1].set_ylabel("Density", fontsize=11)
            axes[1].set_title("Standardized Residual Distribution", fontsize=12)
            axes[1].legend(fontsize=10)
            axes[1].grid(True, alpha=0.3)

            # Add normality test + the two numbers that define calibration
            _, p_value = stats.shapiro(z[:5000] if len(z) > 5000 else z)
            axes[1].text(0.05, 0.95,
                        f'mean(z) = {z_mu:.4f}  (target 0)\n'
                        f'std(z)  = {z_sigma:.4f}  (target 1)\n'
                        f'Shapiro-Wilk p-value: {p_value:.4f}',
                        transform=axes[1].transAxes, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                        fontsize=9)
            
            plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
            
            qq_path = os.path.join(output_dir, 'qq_plot_residuals.png')
            plt.savefig(qq_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            if verbose:
                print(f"  ✓ Q-Q plot saved to {qq_path}")
                print(f"    mean(z) = {z_mu:.4f} (target 0), "
                      f"std(z) = {z_sigma:.4f} (target 1)")
        
        except Exception as e:
            if verbose:
                print(f"  [ERROR] Failed to create Q-Q plot: {e}")
    
    if verbose:
        print("\n" + "="*60)
        print("✓ UNCERTAINTY ANALYSIS COMPLETE")
        print("="*60 + "\n")
    
    return n_samples, truth_sorted, mean_sorted, std_sorted


def safe_nll(log_s, y_true, mu_pred, std_pred, _EPS=1e-12):
    """
    Negative log-likelihood for uncertainty calibration optimization.
    
    Based on Levi et al. (2022), Eq. (13).
    Optimized in log-space to enforce s > 0.
    
    Parameters:
    -----------
    log_s : float
        Log of scaling factor (ensures positivity)
    y_true : np.ndarray
        Ground truth values
    mu_pred : np.ndarray
        Predicted mean values
    std_pred : np.ndarray
        Predicted standard deviations (uncertainties)
    _EPS : float
        Small epsilon to avoid division by zero (default: 1e-12)
    
    Returns:
    --------
    float
        Negative log-likelihood value (to be minimized)
    """
    s = np.exp(log_s)  # Ensures s > 0
    
    n_samples = len(y_true)
    y_true = np.asarray(y_true)
    mu_pred = np.asarray(mu_pred)
    std_pred = np.asarray(std_pred)
    
    # Avoid division by zero
    var = np.maximum(std_pred**2, _EPS)
    sq_err = (y_true - mu_pred)**2
    
    # Equation (13) from Levi et al. (2022)
    # NLL = (n/2) * log(s²) + (1/(2s²)) * Σ(e²/σ²)
    #     = n * log(s) + (1/(2s²)) * Σ(e²/σ²)     [since log(s²) = 2*log(s)]
    nll = (n_samples * np.log(s)) + ((0.5 / (s**2)) * np.sum(sq_err / var))
    
    return nll


def fit_sigma_scaling(y_true, mu_pred, std_pred, verbose=True):
    """
    Fit optimal scaling factor for uncertainty calibration.
    
    Uses maximum likelihood estimation to find the scaling factor that
    best calibrates predicted uncertainties to match observed errors.
    
    Parameters:
    -----------
    y_true : np.ndarray
        Ground truth values
    mu_pred : np.ndarray
        Predicted mean values
    std_pred : np.ndarray
        Predicted standard deviations (before calibration)
    verbose : bool
        If True, print optimization details (default: True)
    
    Returns:
    --------
    float
        Optimal scaling factor s (std_calibrated = s * std_pred)
    """
    
    if verbose:
        print("\n[FITTING SIGMA SCALING]")
        print("  Method: Maximum Likelihood (Levi et al., 2022)")
    
    # Input validation
    y_true = np.asarray(y_true).flatten()
    mu_pred = np.asarray(mu_pred).flatten()
    std_pred = np.asarray(std_pred).flatten()
    
    if len(y_true) != len(mu_pred) or len(y_true) != len(std_pred):
        raise ValueError("Array lengths must match")
    
    # Remove invalid values
    valid_mask = (
        ~np.isnan(y_true) & ~np.isnan(mu_pred) & ~np.isnan(std_pred) &
        ~np.isinf(y_true) & ~np.isinf(mu_pred) & ~np.isinf(std_pred) &
        (std_pred > 0)
    )
    
    n_invalid = np.sum(~valid_mask)
    if n_invalid > 0:
        if verbose:
            print(f"  Removed {n_invalid} invalid samples")
        y_true = y_true[valid_mask]
        mu_pred = mu_pred[valid_mask]
        std_pred = std_pred[valid_mask]
    
    if len(y_true) < 10:
        raise ValueError("Insufficient valid data for fitting (need at least 10 samples)")
    
    # Closed-form optimum. Minimising Levi et al. (2022) Eq. (13),
    #   NLL(s) = n*log(s) + (1/(2 s^2)) * Σ(e²/σ²),
    # gives dNLL/ds = 0  =>  s² = (1/n) Σ(e²/σ²).
    # No iterative optimiser is needed for this trivially convex 1-D problem
    # (and it can't fail to converge).
    try:
        var = np.maximum(std_pred ** 2, _EPS)
        sq_err = (y_true - mu_pred) ** 2
        s_opt = float(np.sqrt(np.mean(sq_err / var)))

        if not np.isfinite(s_opt) or s_opt <= 0:
            raise RuntimeError(f"closed-form scaling factor is non-positive/non-finite: {s_opt}")

        if verbose:
            print(f"  ✓ Closed-form optimum (Levi et al. 2022, Eq. 13)")
            print(f"  Optimal scaling factor: {s_opt:.6f}")
            print(f"  NLL at optimum: {safe_nll(np.log(s_opt), y_true, mu_pred, std_pred):.6f}")

            # Show before/after statistics
            rmse = np.sqrt(np.mean((y_true - mu_pred)**2))
            mean_std_before = np.mean(std_pred)
            mean_std_after = s_opt * mean_std_before

            print(f"\n  Calibration effect:")
            print(f"    RMSE: {rmse:.4f}")
            print(f"    Mean uncertainty (before): {mean_std_before:.4f}")
            print(f"    Mean uncertainty (after):  {mean_std_after:.4f}")
            print(f"    Ratio (after/RMSE): {mean_std_after/rmse:.4f}")

        return s_opt

    except Exception as e:
        raise RuntimeError(f"Failed to fit sigma scaling: {e}")


def calculate_calibration_metrics(y_true, mu_pred, std_pred, s=1.0):
    """
    Calculate comprehensive calibration metrics.
    """
    
    y_true = np.asarray(y_true).flatten()
    mu_pred = np.asarray(mu_pred).flatten()
    std_pred = np.asarray(std_pred).flatten()
    
    # Remove invalid values
    valid_mask = ~np.isnan(y_true) & ~np.isnan(mu_pred) & ~np.isnan(std_pred)
    y_true = y_true[valid_mask]
    mu_pred = mu_pred[valid_mask]
    std_pred = std_pred[valid_mask]
    
    residuals = y_true - mu_pred
    sq_errors = residuals ** 2
    variances = std_pred ** 2
    
    # Standardized errors (should follow N(0,1) if well-calibrated)
    standardized_errors = residuals / np.maximum(std_pred, _EPS)
    
    # Calibration metrics
    metrics = {
        'rmse': float(np.sqrt(np.mean(sq_errors))),
        'mae': float(np.mean(np.abs(residuals))),
        'mean_uncertainty': float(np.mean(std_pred)),
        'median_uncertainty': float(np.median(std_pred)),
        'std_uncertainty': float(np.std(std_pred)),
        
        # Standardized error metrics (should be ~0 and ~1 if calibrated)
        'mean_standardized_error': float(np.mean(standardized_errors)),
        'std_standardized_error': float(np.std(standardized_errors)),
        
        # Sharpness (smaller is sharper/more confident)
        'sharpness': float(np.mean(std_pred)),
        
        # Miscalibration area (from reliability diagram)
        'scaling_factor': float(s),
        
        # Sample size
        'n_samples': int(len(y_true))
    }
    
    return metrics



