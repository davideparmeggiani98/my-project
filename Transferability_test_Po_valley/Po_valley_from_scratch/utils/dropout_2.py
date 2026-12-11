import numpy as np

def mc_dropout_passes(model, X, T=50, batch_size=64, verbose_prefix=""):
    """
    Run T stochastic forward passes with dropout active and return
    all raw predictions in normalized space.

    Parameters
    ----------
    model          : Keras model with dropout layers
    X              : list of input arrays
    T              : number of stochastic forward passes
    batch_size     : batch size for inference
    verbose_prefix : string prefix for progress logs

    Returns
    -------
    predictions : np.ndarray, shape (T, N, H, W, 1) float32
                  All T raw predictions in normalized space.
                  NaN values are preserved as-is.
    """
    n_samples  = X[0].shape[0]
    predictions = []

    for t in range(1, T + 1):
        if t % 10 == 0:
            print(f"  {verbose_prefix} MC pass: {t}/{T}")

        batch_preds = []
        for i in range(0, n_samples, batch_size):
            end_idx    = min(i + batch_size, n_samples)
            X_batch    = [x[i:end_idx] for x in X]
            pred_batch = model(X_batch, training=True)   # dropout ON
            if hasattr(pred_batch, "numpy"):
                pred_batch = pred_batch.numpy()
            batch_preds.append(pred_batch)

        pred = np.concatenate(batch_preds, axis=0).astype(np.float32)
        # pred shape: (N, H, W, 1)
        predictions.append(pred)

    predictions = np.stack(predictions, axis=0)   # (T, N, H, W, 1)
    print(f"  [{verbose_prefix}] All {T} passes collected, "
          f"shape: {predictions.shape}")
    return predictions


def mc_dropout_mean_std(model, X, T=50, batch_size=64,
                        p_keep=0.9, l=1e-2, N_train=10000,
                        weight_decay=1e-4, verbose_prefix=""):
    """
    Kept for backward compatibility — computes mean and std in
    NORMALIZED space only (no tau term).

    For proper physical-space epistemic uncertainty use
    MC_uncertainty_estimation in MC_unc_est.py, which calls
    mc_dropout_passes() and applies denormalization per pass before
    computing variance.

    Returns
    -------
    mean : (N, H, W, 1) float32
    std  : (N, H, W, 1) float32
    """
    predictions = mc_dropout_passes(model, X, T=T, batch_size=batch_size,
                                    verbose_prefix=verbose_prefix)
    # predictions: (T, N, H, W, 1)

    valid = ~np.isnan(predictions)            # (T, N, H, W, 1)
    count = valid.sum(axis=0).astype(float)   # (N, H, W, 1)

    # Masked mean
    pred_filled = np.where(valid, predictions, 0.0)
    mean = np.where(
        count > 0,
        pred_filled.sum(axis=0) / np.maximum(count, 1),
        np.nan
    ).astype(np.float32)

    # Masked sample variance (ddof=1)
    diff2 = np.where(valid, (predictions - mean[np.newaxis]) ** 2, 0.0)
    var   = np.where(
        count >= 2,
        diff2.sum(axis=0) / np.maximum(count - 1, 1),
        np.nan
    )
    std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)

    print(f"  [{verbose_prefix}] Normalized mean shape : {mean.shape}")
    print(f"  [{verbose_prefix}] Normalized std  shape : {std.shape}")
    return mean, std

def mc_dropout_pass_iter(model, X, T=50, batch_size=64, verbose_prefix=""):
    """Yield one MC pass at a time, shape (N, H, W, 1) float32, normalized space.
    Streaming equivalent of mc_dropout_passes() — never holds more than one pass."""
    n_samples = X[0].shape[0]
    for t in range(1, T + 1):
        if t % 10 == 0:
            print(f"  {verbose_prefix} MC pass: {t}/{T}")
        batch_preds = []
        for i in range(0, n_samples, batch_size):
            end = min(i + batch_size, n_samples)
            p = model([x[i:end] for x in X], training=True)
            if hasattr(p, "numpy"):
                p = p.numpy()
            batch_preds.append(p)
        yield np.concatenate(batch_preds, axis=0).astype(np.float32)