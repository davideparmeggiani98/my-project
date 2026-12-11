import tensorflow as tf
import numpy as np


EPS = 1e-8

# ============================================================================
# ORIGINAL MASKED LOSS (detects NaN in y_true)
# ============================================================================

def masked_mse_loss(y_true, y_pred):
    """
    MSE loss that ignores NaN values in y_true.
    Simplified and more numerically stable version.
    
    Parameters:
    -----------
    y_true : tf.Tensor
        Ground truth with NaN at masked locations
    y_pred : tf.Tensor
        Predictions (same shape as y_true)
    
    Returns:
    --------
    loss : tf.Tensor
        Mean squared error computed only on valid (non-NaN) locations
    """
    # Cast to float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Create binary mask: 1 where y_true is NOT NaN, 0 where it is NaN
    mask = tf.cast(tf.math.is_finite(y_true), tf.float32)
    
    # Replace NaN with 0 (masked out anyway)
    y_true_clean = tf.where(tf.math.is_finite(y_true), y_true, 0.0)
    y_pred_clean = tf.where(tf.math.is_finite(y_pred), y_pred, 0.0)
    
    # Compute squared errors without clipping first (let gradients flow naturally)
    diff = y_true_clean - y_pred_clean
    squared_errors = tf.square(diff)
    
    # Apply mask - only count valid pixels
    masked_errors = squared_errors * mask
    
    # Compute mean
    num_valid = tf.reduce_sum(mask)
    
    # Use a small epsilon to avoid division by zero
    loss = tf.reduce_sum(masked_errors) / (num_valid + EPS)
    
    return loss


# ============================================================================
# HYBRID L1 + L2 MASKED LOSS (detects NaN in y_true)
# ============================================================================

def masked_hybrid_loss(y_true, y_pred, alpha=0.7):
    """
    Hybrid L1 + L2 loss that ignores NaN values in y_true.

    Combines L1 (MAE) and L2 (MSE) losses for better handling of extreme
    values: L1 is robust to outliers and preserves spatial sharpness, while
    L2 penalizes large residuals. The combination is:
        L_hybrid = alpha * L1 + (1 - alpha) * L2

    Parameters:
    -----------
    y_true : tf.Tensor
        Ground truth with NaN at masked locations
    y_pred : tf.Tensor
        Predictions (same shape as y_true)
    alpha : float
        Weight for L1 loss (default: 0.7). Must be in [0, 1].
        Higher alpha → more robust to extremes (L1-dominant)
        Lower alpha  → stronger penalization of large errors (L2-dominant)

    Returns:
    --------
    loss : tf.Tensor
        Hybrid loss computed only on valid (non-NaN) locations
    """
    # Cast to float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Create binary mask: 1 where y_true is NOT NaN, 0 where it is NaN
    mask = tf.cast(tf.math.is_finite(y_true), tf.float32)

    # Replace NaN with 0 (masked out anyway)
    y_true_clean = tf.where(tf.math.is_finite(y_true), y_true, 0.0)
    y_pred_clean = tf.where(tf.math.is_finite(y_pred), y_pred, 0.0)

    # Compute element-wise errors
    diff = y_true_clean - y_pred_clean

    # L1 component (MAE)
    abs_errors = tf.abs(diff)
    masked_l1 = abs_errors * mask

    # L2 component (MSE)
    squared_errors = tf.square(diff)
    masked_l2 = squared_errors * mask

    # Number of valid pixels
    num_valid = tf.reduce_sum(mask) + EPS

    # Aggregate
    l1_loss = tf.reduce_sum(masked_l1) / num_valid
    l2_loss = tf.reduce_sum(masked_l2) / num_valid

    return alpha * l1_loss + (1.0 - alpha) * l2_loss


def make_masked_hybrid_loss(alpha=0.7):
    """
    Factory function to create a masked_hybrid_loss with a fixed alpha.
    Use this when you need to pass a loss function without extra arguments
    to model.compile(), e.g.:
        loss_fn = make_masked_hybrid_loss(alpha=0.8)
        model.compile(optimizer=..., loss=loss_fn)

    Parameters:
    -----------
    alpha : float
        Weight for L1 loss (default: 0.7)

    Returns:
    --------
    loss_fn : callable
        Loss function (y_true, y_pred) -> scalar
    """
    def loss_fn(y_true, y_pred):
        return masked_hybrid_loss(y_true, y_pred, alpha=alpha)
    loss_fn.__name__ = f"masked_hybrid_loss_a{int(alpha*100)}"
    return loss_fn


# ============================================================================
# NEW: EXPLICIT MASK-BASED LOSS (uses separate mask tensor)
# ============================================================================

def create_explicit_masked_mse_loss(mask):
    """
    Factory function that creates a masked MSE loss with an explicit mask tensor.
    
    This is more efficient than detecting NaNs at runtime, and works better when
    you've replaced NaNs with 0 in your data.
    
    Parameters:
    -----------
    mask : np.ndarray or tf.Tensor
        Binary mask (1=valid, 0=invalid) of shape matching y_true
        Shape: (batch, height, width, channels) or broadcastable
    
    Returns:
    --------
    loss_fn : callable
        Loss function that takes (y_true, y_pred) and returns masked MSE
    
    Example:
    --------
    >>> mask = y_train_mask  # From your data preparation
    >>> loss_fn = create_explicit_masked_mse_loss(mask)
    >>> model.compile(optimizer='adam', loss=loss_fn)
    """
    # Convert to TensorFlow constant for efficiency
    mask_tensor = tf.constant(mask, dtype=tf.float32)
    
    def explicit_masked_mse_loss(y_true, y_pred):
        """Compute MSE only on valid pixels indicated by mask"""
        # Cast inputs
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Compute squared errors
        squared_errors = tf.square(y_true - y_pred)
        
        # Apply mask - only count valid pixels
        masked_errors = squared_errors * mask_tensor
        
        # Compute mean over valid pixels
        num_valid = tf.reduce_sum(mask_tensor)
        loss = tf.reduce_sum(masked_errors) / (num_valid + EPS)
        
        return loss
    
    return explicit_masked_mse_loss


def create_explicit_masked_hybrid_loss(mask, alpha=0.7):
    """
    Factory function that creates a masked Hybrid (L1+L2) loss with an
    explicit mask tensor — mirrors create_explicit_masked_mse_loss.

    Parameters:
    -----------
    mask : np.ndarray or tf.Tensor
        Binary mask (1=valid, 0=invalid) of shape matching y_true
    alpha : float
        Weight for L1 loss (default: 0.7)

    Returns:
    --------
    loss_fn : callable
        Loss function (y_true, y_pred) -> masked hybrid loss
    """
    mask_tensor = tf.constant(mask, dtype=tf.float32)

    def explicit_masked_hybrid_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        diff = y_true - y_pred

        # L1 + L2 errors
        masked_l1 = tf.abs(diff) * mask_tensor
        masked_l2 = tf.square(diff) * mask_tensor

        num_valid = tf.reduce_sum(mask_tensor) + EPS
        l1_loss = tf.reduce_sum(masked_l1) / num_valid
        l2_loss = tf.reduce_sum(masked_l2) / num_valid

        return alpha * l1_loss + (1.0 - alpha) * l2_loss

    explicit_masked_hybrid_loss.__name__ = f"explicit_masked_hybrid_loss_a{int(alpha*100)}"
    return explicit_masked_hybrid_loss


def create_explicit_masked_mae_metric(mask):
    """
    Factory function that creates a masked MAE metric with an explicit mask tensor.
    
    Parameters:
    -----------
    mask : np.ndarray or tf.Tensor
        Binary mask (1=valid, 0=invalid)
    
    Returns:
    --------
    metric_fn : callable
        Metric function that takes (y_true, y_pred) and returns masked MAE
    """
    mask_tensor = tf.constant(mask, dtype=tf.float32)
    
    def explicit_masked_mae(y_true, y_pred):
        """Compute MAE only on valid pixels indicated by mask"""
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Compute absolute errors
        abs_errors = tf.abs(y_true - y_pred)
        
        # Apply mask
        masked_errors = abs_errors * mask_tensor
        
        # Compute mean over valid pixels
        num_valid = tf.reduce_sum(mask_tensor)
        metric = tf.reduce_sum(masked_errors) / (num_valid + EPS)
        
        return metric
    
    return explicit_masked_mae


def create_explicit_masked_rmse_metric(mask):
    """
    Factory function that creates a masked RMSE metric with an explicit mask tensor.
    
    Parameters:
    -----------
    mask : np.ndarray or tf.Tensor
        Binary mask (1=valid, 0=invalid)
    
    Returns:
    --------
    metric_fn : callable
        Metric function that takes (y_true, y_pred) and returns masked RMSE
    """
    mask_tensor = tf.constant(mask, dtype=tf.float32)
    
    def explicit_masked_rmse(y_true, y_pred):
        """Compute RMSE only on valid pixels indicated by mask"""
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Compute squared errors
        squared_errors = tf.square(y_true - y_pred)
        
        # Apply mask
        masked_errors = squared_errors * mask_tensor
        
        # Compute MSE then RMSE
        num_valid = tf.reduce_sum(mask_tensor)
        mse = tf.reduce_sum(masked_errors) / (num_valid + EPS)
        rmse = tf.sqrt(mse)
        
        return rmse
    
    return explicit_masked_rmse


# ============================================================================
# ORIGINAL METRICS (detect NaN at runtime)
# ============================================================================

def masked_mae_metric(y_true, y_pred):
    """
    MAE metric that ignores NaN values in y_true.
    Simplified and more numerically stable version.
    
    Parameters:
    -----------
    y_true : tf.Tensor
        Ground truth with NaN at masked locations
    y_pred : tf.Tensor
        Predictions (same shape as y_true)
    
    Returns:
    --------
    metric : tf.Tensor
        Mean absolute error computed only on valid (non-NaN) locations
    """
    # Cast to float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Create binary mask: 1 where y_true is finite, 0 where it is NaN/Inf
    mask = tf.cast(tf.math.is_finite(y_true), tf.float32)
    
    # Replace NaN with 0 (masked out anyway)
    y_true_clean = tf.where(tf.math.is_finite(y_true), y_true, 0.0)
    y_pred_clean = tf.where(tf.math.is_finite(y_pred), y_pred, 0.0)
    
    # Compute absolute errors
    abs_errors = tf.abs(y_true_clean - y_pred_clean)
    
    # Apply mask - only count valid pixels
    masked_errors = abs_errors * mask
    
    # Compute mean
    num_valid = tf.reduce_sum(mask)
    metric = tf.reduce_sum(masked_errors) / (num_valid + EPS)
    
    return metric


def masked_rmse_metric(y_true, y_pred):
    """
    RMSE metric that ignores NaN values in y_true.
    Simplified and more numerically stable version.
    """
    # Cast to float32
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Create binary mask: 1 where y_true is finite, 0 where it is NaN/Inf
    mask = tf.cast(tf.math.is_finite(y_true), tf.float32)
    
    # Replace NaN with 0 (masked out anyway)
    y_true_clean = tf.where(tf.math.is_finite(y_true), y_true, 0.0)
    y_pred_clean = tf.where(tf.math.is_finite(y_pred), y_pred, 0.0)
    
    # Compute squared errors
    squared_errors = tf.square(y_true_clean - y_pred_clean)
    
    # Apply mask - only count valid pixels
    masked_errors = squared_errors * mask
    
    # Compute MSE then RMSE
    num_valid = tf.reduce_sum(mask)
    mse = tf.reduce_sum(masked_errors) / (num_valid + EPS)
    rmse = tf.sqrt(mse)
    
    return rmse


class MaskedMetrics:
    """
    Collection of metrics that handle NaN-masked data.
    
    Usage in model compilation:
    ```python
    from utils.spatial_loss import masked_mse_loss, MaskedMetrics
    
    model.compile(
        optimizer='adam',
        loss=masked_mse_loss,
        metrics=[MaskedMetrics.mae, MaskedMetrics.rmse]
    )
    ```
    """
    
    @staticmethod
    def mae(y_true, y_pred):
        """Mean Absolute Error ignoring NaN"""
        return masked_mae_metric(y_true, y_pred)
    
    @staticmethod
    def rmse(y_true, y_pred):
        """Root Mean Squared Error ignoring NaN"""
        return masked_rmse_metric(y_true, y_pred)
    
    @staticmethod
    def mse(y_true, y_pred):
        """Mean Squared Error ignoring NaN"""
        return masked_mse_loss(y_true, y_pred)


class ExplicitMaskedMetrics:
    """
    Collection of metrics that use an explicit mask tensor (more efficient).
    
    Usage in model compilation:
    ```python
    from utils.spatial_loss import create_explicit_masked_mse_loss, ExplicitMaskedMetrics
    
    # Create metrics with your mask
    loss_fn = create_explicit_masked_mse_loss(y_train_mask)
    mae_fn = ExplicitMaskedMetrics.create_mae(y_train_mask)
    rmse_fn = ExplicitMaskedMetrics.create_rmse(y_train_mask)
    
    model.compile(
        optimizer='adam',
        loss=loss_fn,
        metrics=[mae_fn, rmse_fn]
    )
    ```
    """
    
    @staticmethod
    def create_mae(mask):
        """Create MAE metric with explicit mask"""
        return create_explicit_masked_mae_metric(mask)
    
    @staticmethod
    def create_rmse(mask):
        """Create RMSE metric with explicit mask"""
        return create_explicit_masked_rmse_metric(mask)
    
    @staticmethod
    def create_mse(mask):
        """Create MSE loss with explicit mask"""
        return create_explicit_masked_mse_loss(mask)


# ============================================================================
# NUMPY UTILITIES
# ============================================================================

def compute_masked_metrics_numpy(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray = None) -> dict:
    """
    Compute metrics on numpy arrays, ignoring NaN values or using explicit mask.
    
    Useful for evaluation after training.
    
    Parameters:
    -----------
    y_true : np.ndarray
        Ground truth with NaN at masked locations OR clean data with separate mask
    y_pred : np.ndarray
        Model predictions
    mask : np.ndarray, optional
        Explicit binary mask (1=valid, 0=invalid). If None, detects NaN in y_true.
        
    Returns:
    --------
    metrics : dict
        Dictionary with RMSE, MAE, R2, Bias computed on valid locations only
    """
    # Create mask: either from explicit mask or detect NaN
    if mask is not None:
        valid_mask = mask.astype(bool)
        if valid_mask.ndim < y_true.ndim:
            # Broadcast mask to match y_true shape
            valid_mask = np.broadcast_to(valid_mask[..., np.newaxis], y_true.shape)
        valid_mask = valid_mask.flatten()
    else:
        valid_mask = ~np.isnan(y_true.flatten())
    
    # Extract valid values
    y_true_valid = y_true.flatten()[valid_mask]
    y_pred_valid = y_pred.flatten()[valid_mask]
    
    # Check if we have valid data
    if len(y_true_valid) == 0:
        return {
            'RMSE': np.nan,
            'MAE': np.nan,
            'R2': np.nan,
            'Bias': np.nan,
            'n_valid': 0
        }
    
    # Compute metrics
    errors = y_pred_valid - y_true_valid
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(np.abs(errors))
    bias = np.mean(errors)
    
    # R² score
    ss_res = np.sum(errors**2)
    ss_tot = np.sum((y_true_valid - y_true_valid.mean())**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Bias': bias,
        'n_valid': len(y_true_valid)
    }


def verify_spatial_masking(y_train, y_val, y_test, train_mask, test_mask):
    """
    Verify that spatial masking is applied correctly.
    
    Parameters:
    -----------
    y_train, y_val, y_test : np.ndarray
        Target arrays (time, lat, lon, channels)
    train_mask, test_mask : np.ndarray
        Spatial masks (lat, lon)
    """
    print("\n" + "="*60)
    print("SPATIAL MASKING VERIFICATION")
    print("="*60)
    
    # Check y_train has NaN at test locations
    train_sample = y_train[0, :, :, 0]  # First time, first channel
    train_nans = np.isnan(train_sample)
    
    print(f"\ny_train (should have NaN at test locations):")
    print(f"  Expected NaN locations: {test_mask.sum()} ({test_mask.sum()/test_mask.size:.1%})")
    print(f"  Actual NaN locations: {train_nans.sum()} ({train_nans.sum()/train_nans.size:.1%})")
    
    # Check correspondence
    expected_train_nans = ~train_mask
    mismatch = np.sum(train_nans != expected_train_nans)
    
    if mismatch == 0:
        print(f"  ✓ Masking is CORRECT!")
    else:
        print(f"  ✗ WARNING: {mismatch} locations have incorrect masking!")
    
    # Check y_test has NaN at train locations
    test_sample = y_test[0, :, :, 0]
    test_nans = np.isnan(test_sample)
    
    print(f"\ny_test (should have NaN at train locations):")
    print(f"  Expected NaN locations: {train_mask.sum()} ({train_mask.sum()/train_mask.size:.1%})")
    print(f"  Actual NaN locations: {test_nans.sum()} ({test_nans.sum()/test_nans.size:.1%})")
    
    expected_test_nans = ~test_mask
    mismatch = np.sum(test_nans != expected_test_nans)
    
    if mismatch == 0:
        print(f"  ✓ Masking is CORRECT!")
    else:
        print(f"  ✗ WARNING: {mismatch} locations have incorrect masking!")
    
    # Verify no overlap in valid locations
    valid_train = ~train_nans
    valid_test = ~test_nans
    overlap = np.logical_and(valid_train, valid_test).sum()
    
    print(f"\nOverlap check:")
    print(f"  Train valid locations: {valid_train.sum()}")
    print(f"  Test valid locations: {valid_test.sum()}")
    print(f"  Overlap: {overlap} locations")
    
    if overlap == 0:
        print(f"  ✓ NO OVERLAP - spatial split is correct!")
    else:
        print(f"  ✗ ERROR: {overlap} locations overlap between train and test!")
    
    print("="*60 + "\n")
    
    return mismatch == 0 and overlap == 0


def verify_mask_channel_approach(X_train_concatenated, y_train, y_train_mask):
    """
    Verify that the mask channel approach is set up correctly for multi-variable data.
    """
    print("\n" + "="*60)
    print("MASK CHANNEL VERIFICATION (MULTI-VARIABLE)")
    print("="*60)
    
    # Detect number of variables from the mask
    n_vars = y_train_mask.shape[-1]
    
    # Split the concatenated input (assuming format: [data_channels, mask_channels])
    X_data = X_train_concatenated[..., :n_vars]
    X_mask = X_train_concatenated[..., n_vars:]
    
    # Split the target if it is also concatenated (10 channels)
    if y_train.shape[-1] == 2 * n_vars:
        y_data = y_train[..., :n_vars]
        y_target_mask = y_train[..., n_vars:]
    else:
        y_data = y_train
        y_target_mask = y_train_mask
    
    print(f"\nDetected Variables: {n_vars}")
    print(f"Shapes:")
    print(f"  Input Data: {X_data.shape}, Input Mask: {X_mask.shape}")
    print(f"  Target Data: {y_data.shape}, Target Mask: {y_target_mask.shape}")
    
    # Check that masked locations have value 0 in Input
    masked_locs_in = X_mask == 0
    input_vals_at_masked = X_data[masked_locs_in]
    n_nonzero_input = np.sum(np.abs(input_vals_at_masked) > 1e-6)
    
    print(f"\nChecking data values at masked locations:")
    print(f"  Input masked pixels: {masked_locs_in.sum()}")
    print(f"  Non-zero values in input: {n_nonzero_input}")
    
    # Check that masked locations have value 0 in Target
    # FIX: We use y_data (5 channels) to match y_train_mask (5 channels)
    masked_locs_target = y_train_mask == 0
    target_vals_at_masked = y_data[masked_locs_target]
    n_nonzero_target = np.sum(np.abs(target_vals_at_masked) > 1e-6)
    
    print(f"  Target masked pixels: {masked_locs_target.sum()}")
    print(f"  Non-zero values in target: {n_nonzero_target}")
    
    # Check for NaN
    print("\nChecking for remaining NaN values:")
    print(f"  Input Data NaNs: {np.isnan(X_data).sum()}")
    print(f"  Target Data NaNs: {np.isnan(y_data).sum()}")
    
    all_good = (n_nonzero_input == 0 and n_nonzero_target == 0 and
                np.isnan(X_data).sum() == 0 and np.isnan(y_data).sum() == 0)
    
    if all_good:
        print("\n✓ Mask channel approach is correctly set up!")
    else:
        print("\n⚠️  Some issues detected - review warnings above")
    
    print("="*60 + "\n")
    return all_good

# In spatial_loss.py
def masked_mse_from_concat(y_true_with_mask, y_pred):
    """
    Expects y_true_with_mask to have 2 channels:
    Channel 0: The actual target values
    Channel 1: The binary mask (1 for valid, 0 for NaN)
    """
    # Split the target and the mask
    y_true = y_true_with_mask[..., 0:1]
    mask = y_true_with_mask[..., 1:2]
    
    # Standard masked MSE logic
    squared_errors = tf.square(y_true - y_pred)
    masked_errors = squared_errors * mask
    
    num_valid = tf.reduce_sum(mask)
    return tf.reduce_sum(masked_errors) / (num_valid + EPS)

# ========================================
# MASK-AWARE LOSS FUNCTIONS
# ========================================
# These loss functions handle the mask channel properly

def dynamic_masked_mse(y_true, y_pred):
    """
    Masked MSE loss that extracts mask from y_true
    
    Args:
        y_true: (batch, H, W, 2) where:
            - channel 0: target values (NaN->0)
            - channel 1: binary mask (1=valid, 0=masked)
        y_pred: (batch, H, W, 2) where:
            - channel 0: predicted values
            - channel 1: predicted mask (ignored)
    
    Returns:
        Masked MSE computed only on valid pixels
    """
    # Extract target and mask
    target = y_true[..., 0:1]  # (batch, H, W, 1)
    mask = y_true[..., 1:2]    # (batch, H, W, 1)
    
    # Extract prediction (ignore predicted mask)
    pred = y_pred[..., 0:1]    # (batch, H, W, 1)
    
    # Compute squared error
    squared_error = tf.square(target - pred)
    
    # Apply mask: only compute loss on valid pixels
    masked_squared_error = squared_error * mask
    
    # Compute mean over valid pixels only
    n_valid = tf.reduce_sum(mask) + EPS
    mse = tf.reduce_sum(masked_squared_error) / n_valid

    return mse


def dynamic_masked_hybrid_loss(y_true, y_pred, alpha=0.7):
    """
    Hybrid masked MAE + RMSE loss that extracts the mask from y_true — mirrors
    dynamic_masked_mse.

        L = alpha * MAE_masked + (1 - alpha) * RMSE_masked

    RMSE (not MSE) is used so both terms share the units of the target, making
    the loss dimensionally consistent and alpha independent of the data scale.

    Args:
        y_true: (batch, H, W, 2) where:
            - channel 0: target values (NaN->0)
            - channel 1: binary mask (1=valid, 0=masked)
        y_pred: (batch, H, W, 2) where:
            - channel 0: predicted values
            - channel 1: predicted mask (ignored)
        alpha : float
            Weight for the MAE term (default: 0.7)

    Returns:
        Masked hybrid loss computed only on valid pixels
    """
    target = y_true[..., 0:1]
    mask   = y_true[..., 1:2]
    pred   = y_pred[..., 0:1]

    diff = target - pred
    n_valid = tf.reduce_sum(mask) + EPS

    mae_loss  = tf.reduce_sum(tf.abs(diff) * mask) / n_valid
    # EPS inside the sqrt keeps the gradient finite if the batch error is ~0
    rmse_loss = tf.sqrt(tf.reduce_sum(tf.square(diff) * mask) / n_valid + EPS)

    return alpha * mae_loss + (1.0 - alpha) * rmse_loss


def make_dynamic_masked_hybrid_loss(alpha=0.7):
    """
    Factory to fix alpha for dynamic_masked_hybrid_loss — use when
    passing to model.compile() without extra arguments.
    """
    def loss_fn(y_true, y_pred):
        return dynamic_masked_hybrid_loss(y_true, y_pred, alpha=alpha)
    loss_fn.__name__ = f"dynamic_masked_mae_rmse_loss_a{int(alpha*100)}"
    return loss_fn


def dynamic_masked_mae(y_true, y_pred):
    """Masked MAE metric"""
    target = y_true[..., 0:1]
    mask = y_true[..., 1:2]
    pred = y_pred[..., 0:1]
    
    absolute_error = tf.abs(target - pred)
    masked_absolute_error = absolute_error * mask

    n_valid = tf.reduce_sum(mask) + EPS
    mae = tf.reduce_sum(masked_absolute_error) / n_valid
    
    return mae


def dynamic_masked_rmse(y_true, y_pred):
    """Masked RMSE metric"""
    mse = dynamic_masked_mse(y_true, y_pred)
    return tf.sqrt(mse)

# ──────────────────────────────────────────────────────────────────────────────
# Run XX: MSE + local-anomaly MSE
# ──────────────────────────────────────────────────────────────────────────────

def _masked_local_anomaly(y_true, y_pred, k=5, min_frac=0.5):
    """
    Local anomalies (value - masked k x k mean) of target and prediction, and the pixels where they count.

    The local mean of BOTH fields is taken over the same valid target pixels, so the two anomalies are
    comparable. Pixels whose k x k neighbourhood is less than min_frac valid (water, > 300 m, window
    edge) are left out. avg_pool 'SAME' divides by the in-window count, which cancels in the ratio.
    """
    target, mask, pred = y_true[..., 0:1], y_true[..., 1:2], y_pred[..., 0:1]
    pool = lambda x: tf.nn.avg_pool2d(x, ksize=k, strides=1, padding="SAME")
    frac = pool(mask)                                            # valid share of the neighbourhood
    den = tf.maximum(frac, EPS)
    anom_t = target - pool(target * mask) / den
    anom_p = pred - pool(pred * mask) / den
    use = mask * tf.cast(frac >= min_frac, mask.dtype)
    return anom_p - anom_t, use


def make_masked_mse_anomaly_loss(lam=12.0, k=5, min_frac=0.5):
    """
    L = MSE_masked(pred, target) + lam * MSE_masked(local anomaly of pred, local anomaly of target)

    The first term fits the whole field; the second only the local contrasts (cities, rivers, hill
    edges), where the plain MSE gives the few urban pixels almost no weight and the model damps them.
    The anomaly MSE is ~12x smaller than the total MSE (XIX test errors), so lam = 12 weights the two
    terms about equally.
    """
    def loss_fn(y_true, y_pred):
        err, use = _masked_local_anomaly(y_true, y_pred, k, min_frac)
        anom_mse = tf.reduce_sum(use * tf.square(err)) / (tf.reduce_sum(use) + EPS)
        return dynamic_masked_mse(y_true, y_pred) + lam * anom_mse
    loss_fn.__name__ = f"masked_mse_plus_anomaly_l{lam:g}_k{k}"
    return loss_fn


def make_masked_anomaly_rmse(k=5, min_frac=0.5):
    """Metric: RMSE of the local anomalies (same definition as in the loss), to monitor the second term."""
    def anomaly_rmse(y_true, y_pred):
        err, use = _masked_local_anomaly(y_true, y_pred, k, min_frac)
        return tf.sqrt(tf.reduce_sum(use * tf.square(err)) / (tf.reduce_sum(use) + EPS))
    return anomaly_rmse
