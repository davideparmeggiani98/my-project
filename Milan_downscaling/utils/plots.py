import os
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
from matplotlib import pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.colors import Normalize
import matplotlib.cm as cm


def _save_fig(fig, path, dpi=150, verbose=True):
    """
    Save a matplotlib figure to file with directory creation.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        
        if verbose:
            print(f"[INFO] Saved figure to {path}")
    except Exception as e:
        print(f"[ERROR] Failed to save figure to {path}: {e}")
        raise
    finally:
        plt.close(fig)


def plot_training_history(history, out_path, metrics=['loss'], figsize=(10, 6), verbose=True):
    """
    Plot training history including loss and optional metrics.
    """
    
    if verbose:
        print(f"\n[PLOT TRAINING HISTORY]")
    
    # Extract history dict if needed
    if hasattr(history, 'history'):
        hist_dict = history.history
    elif isinstance(history, dict):
        hist_dict = history
    else:
        raise TypeError(f"Expected History object or dict, got {type(history)}")
    
    # Validate metrics exist
    available_metrics = list(hist_dict.keys())
    if verbose:
        print(f"  Available metrics: {available_metrics}")
    
    # Determine number of subplots needed
    n_metrics = len(metrics)
    n_cols = min(2, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Make axes always iterable
    if n_metrics == 1:
        axes = [axes]
    elif n_rows > 1:
        axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx] if n_metrics > 1 else axes[0]
        
        # Plot training metric
        if metric in hist_dict:
            epochs = range(1, len(hist_dict[metric]) + 1)
            ax.plot(epochs, hist_dict[metric], 'o-', label=f'Train {metric}', linewidth=2)
            
            # Plot validation metric if available
            val_metric = f'val_{metric}'
            if val_metric in hist_dict:
                ax.plot(epochs, hist_dict[val_metric], 's-', label=f'Val {metric}', linewidth=2)
            
            ax.set_xlabel('Epochs', fontsize=10)
            ax.set_ylabel(metric.upper(), fontsize=10)
            ax.set_title(f'Training {metric.upper()}', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add final values as text
            final_train = hist_dict[metric][-1]
            text = f'Final train: {final_train:.4f}'
            if val_metric in hist_dict:
                final_val = hist_dict[val_metric][-1]
                text += f'\nFinal val: {final_val:.4f}'
            ax.text(0.02, 0.98, text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            ax.text(0.5, 0.5, f'{metric} not found', ha='center', va='center')
            ax.axis('off')
    
    # Hide empty subplots
    for idx in range(n_metrics, n_rows * n_cols):
        if n_metrics > 1:
            axes[idx].axis('off')
    
    _save_fig(fig, out_path, verbose=verbose)
    
    if verbose:
        print(f"  ✓ Training history plot saved")


def plot_prediction_with_uncertainty(y_true, y_pred, uncertainty=None, mask=None, idx=0,
                                    out_path=None, title=None, figsize=(15, 5),
                                    cmap_data='coolwarm', cmap_uncertainty='viridis',
                                    vmin=None, vmax=None, verbose=True):
    """
    Plot ground truth, prediction, and uncertainty side by side.

    All inputs must be in the SAME scale (typically denormalized).
    `mask`, if given, is a boolean (or 1/0) array marking valid pixels
    (True/1 = valid). Invalid pixels are excluded from the displayed
    metrics and blanked out in the plots. Shape (N, H, W) or (H, W).
    """

    if verbose:
        print(f"\n[PLOT PREDICTION WITH UNCERTAINTY]")
        print(f"  Sample index: {idx}")

    # ========================================
    # INPUT VALIDATION
    # ========================================
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if idx >= y_true.shape[0]:
        raise ValueError(f"Index {idx} out of bounds for array with {y_true.shape[0]} samples")

    # Handle channel dimension
    if y_true.ndim == 4:
        y_true_slice = y_true[idx, :, :, 0]
        y_pred_slice = y_pred[idx, :, :, 0]
        uncertainty_slice = uncertainty[idx, :, :, 0] if uncertainty is not None else None
    elif y_true.ndim == 3:
        y_true_slice = y_true[idx, :, :]
        y_pred_slice = y_pred[idx, :, :]
        uncertainty_slice = uncertainty[idx, :, :] if uncertainty is not None else None
    else:
        raise ValueError(f"Expected 3D or 4D array, got shape {y_true.shape}")

    # Resolve the valid-pixel mask for this sample
    if mask is not None:
        mask_slice = mask[idx] if mask.ndim == 3 else mask
        valid_mask = mask_slice.astype(bool)
    else:
        valid_mask = ~np.isnan(y_true_slice) & ~np.isnan(y_pred_slice)

    if verbose:
        print(f"  Data shape: {y_true_slice.shape}")
        print(f"  Valid pixels: {np.sum(valid_mask):,} / {valid_mask.size:,}")

    if not np.any(valid_mask):
        print(f"  [WARNING] Sample index {idx} has no valid pixels — skipping plot.")
        return None

    if verbose:
        print(f"  Ground truth range (valid): [{y_true_slice[valid_mask].min():.2f}, {y_true_slice[valid_mask].max():.2f}]")
        print(f"  Prediction range (valid): [{y_pred_slice[valid_mask].min():.2f}, {y_pred_slice[valid_mask].max():.2f}]")
        if uncertainty_slice is not None:
            print(f"  Uncertainty range (valid): [{uncertainty_slice[valid_mask].min():.4f}, {uncertainty_slice[valid_mask].max():.4f}]")

    # ========================================
    # CREATE PLOT
    # ========================================
    n_plots = 3 if uncertainty is not None else 2
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)

    # Blank out invalid pixels so they don't skew color scales or get displayed
    y_true_plot = np.ma.masked_where(~valid_mask, y_true_slice)
    y_pred_plot = np.ma.masked_where(~valid_mask, y_pred_slice)
    uncertainty_plot = np.ma.masked_where(~valid_mask, uncertainty_slice) if uncertainty_slice is not None else None

    # Determine color scale for data (valid pixels only)
    if vmin is None or vmax is None:
        data_min = min(y_true_slice[valid_mask].min(), y_pred_slice[valid_mask].min())
        data_max = max(y_true_slice[valid_mask].max(), y_pred_slice[valid_mask].max())
        if vmin is None:
            vmin = data_min
        if vmax is None:
            vmax = data_max

    # Ground truth
    im0 = axes[0].imshow(y_true_plot, cmap=cmap_data, vmin=vmin, vmax=vmax)
    axes[0].set_title('Ground Truth', fontsize=12)
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Prediction
    im1 = axes[1].imshow(y_pred_plot, cmap=cmap_data, vmin=vmin, vmax=vmax)
    axes[1].set_title('Prediction', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Uncertainty (if available)
    if uncertainty is not None:
        if uncertainty_plot is not None:
            im2 = axes[2].imshow(uncertainty_plot, cmap=cmap_uncertainty)
            axes[2].set_title('Uncertainty (Std Dev)', fontsize=12)
            plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        else:
            axes[2].text(0.5, 0.5, 'No uncertainty available',
                        ha='center', va='center', transform=axes[2].transAxes, fontsize=12)
            axes[2].set_title('Uncertainty', fontsize=12)
        axes[2].axis('off')

    # Add main title if provided
    if title is not None:
        fig.suptitle(title, fontsize=14, y=1.02)

    # Compute and display metrics on VALID pixels only
    y_true_valid = y_true_slice[valid_mask]
    y_pred_valid = y_pred_slice[valid_mask]
    mae = np.mean(np.abs(y_true_valid - y_pred_valid))
    rmse = np.sqrt(np.mean((y_true_valid - y_pred_valid)**2))
    bias = np.mean(y_pred_valid - y_true_valid)

    metrics_text = f'MAE: {mae:.3f}  RMSE: {rmse:.3f}  Bias: {bias:.3f}'
    fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    if verbose:
        print(f"  {metrics_text}")

    # Save or return
    if out_path is not None:
        _save_fig(fig, out_path, verbose=verbose)
    else:
        return fig

def plot_spatial_comparison(y_true, y_pred, mask=None, idx=0, out_path=None, 
                            title=None, figsize=(12, 5), verbose=True,
                            vmin=None, vmax=None, diff_limit=None):
    """
    Plot spatial comparison including difference map.
    Uses binary mask channel to handle 'valid' vs 'masked' pixels.
    vmin / vmax fix the colour limits of the truth and prediction panels and
    diff_limit the symmetric limit of the difference panel (default: from
    this sample's valid pixels).
    """
    if verbose:
        print(f"\n[PLOT SPATIAL COMPARISON]")
    
    # 1. Extract Data and Mask
    # If y_true is (N, H, W, 2), channel 0 is temperature, channel 1 is mask
    if y_true.ndim == 4 and y_true.shape[-1] == 2:
        y_true_slice = y_true[idx, :, :, 0]
        # Automatically extract mask from the second channel if not provided
        if mask is None:
            mask_slice = y_true[idx, :, :, 1]
        else:
            mask_slice = mask[idx] if mask.ndim == 3 else mask
    else:
        # Fallback for single-channel data
        y_true_slice = y_true[idx, :, :, 0] if y_true.ndim == 4 else y_true[idx]
        mask_slice = mask[idx] if (mask is not None and mask.ndim == 3) else mask

    # Handle prediction slice
    y_pred_slice = y_pred[idx, :, :, 0] if y_pred.ndim == 4 else y_pred[idx]
    
    # 2. Define the Valid Mask
    if mask_slice is not None:
        # Use the binary mask (1.0 for valid, 0.0 for masked)
        valid_mask = (mask_slice > 0.5) 
    else:
        # Fallback to NaN check if no mask channel exists
        valid_mask = ~np.isnan(y_true_slice) & ~np.isnan(y_pred_slice)
    
    # Calculate difference
    diff = y_pred_slice - y_true_slice
    
    # 3. Compute statistics ONLY on valid pixels
    num_valid = np.sum(valid_mask)
    if num_valid == 0:
        if verbose:
            print("  ⚠️  WARNING: No valid pixels found via mask!")
        mae = rmse = bias = diff_min = diff_max = np.nan
    else:
        diff_valid = diff[valid_mask]
        mae = np.abs(diff_valid).mean()
        rmse = np.sqrt((diff_valid ** 2).mean())
        bias = diff_valid.mean()
        diff_min = diff_valid.min()
        diff_max = diff_valid.max()
    
    if verbose:
        print(f"  Difference statistics (Masked):")
        print(f"    MAE: {mae:.4f}")
        print(f"    RMSE: {rmse:.4f}")
        print(f"    Bias: {bias:.4f}")
        print(f"    Range: [{diff_min:.4f}, {diff_max:.4f}]")
        print(f"    Valid pixels: {num_valid:,} / {valid_mask.size:,}")
    
    # 4. Create Plots with proper masking
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Apply the mask so sea/invalid areas are blank/white
    y_true_plot = np.ma.masked_where(~valid_mask, y_true_slice)
    y_pred_plot = np.ma.masked_where(~valid_mask, y_pred_slice)
    diff_plot   = np.ma.masked_where(~valid_mask, diff)
    
    # Color limits based on valid land values only, over the union of truth
    # and prediction (same approach as plot_prediction_with_uncertainty) so
    # prediction overshoots aren't visually clipped/hidden; explicit
    # vmin / vmax override them
    if vmin is None or vmax is None:
        if num_valid > 0:
            data_min = min(y_true_slice[valid_mask].min(), y_pred_slice[valid_mask].min())
            data_max = max(y_true_slice[valid_mask].max(), y_pred_slice[valid_mask].max())
        else:
            data_min, data_max = 0, 1
        if vmin is None:
            vmin = data_min
        if vmax is None:
            vmax = data_max

    # Plot Ground Truth
    im0 = axes[0].imshow(y_true_plot, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[0].set_title('Ground Truth', fontsize=12)
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    
    # Plot Prediction
    im1 = axes[1].imshow(y_pred_plot, cmap='coolwarm', vmin=vmin, vmax=vmax)
    axes[1].set_title('Prediction', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    
    # Plot Difference
    if diff_limit is None:
        diff_limit = max(abs(diff_min), abs(diff_max)) if num_valid > 0 else 1.0
    im2 = axes[2].imshow(diff_plot, cmap='RdBu_r', vmin=-diff_limit, vmax=diff_limit)
    axes[2].set_title('Difference (Pred - Truth)', fontsize=12)
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    
    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    # Save or return (same convention as plot_prediction_with_uncertainty)
    if out_path is not None:
        _save_fig(fig, out_path, verbose=verbose)
    else:
        return fig