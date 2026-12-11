import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import os


def masked_score(y_true, y_pred, mask, metric='mse'):
    """
    Score predictions on valid pixels only, with robust shape handling.

    Module-level (it used to be nested inside feature_importance_simple) so the
    checkpointed per-repeat PFI runs in utils/feature_importance.py score
    exactly the same way.

    mask: boolean validity mask, e.g. X_test_high_target[..., 1] == 1.0. It is
    required: the target's data channel is already zero-filled, so NaNs cannot
    identify invalid pixels.
    """
    # Ensure y_pred matches y_true shape
    if y_true.shape != y_pred.shape:
        # Handle missing channel dimension
        if len(y_true.shape) == 4 and len(y_pred.shape) == 3:
            y_pred = np.expand_dims(y_pred, axis=-1)
        elif len(y_true.shape) == 3 and len(y_pred.shape) == 4:
            y_pred = np.squeeze(y_pred, axis=-1)

        # Handle different spatial dimensions
        if y_true.shape != y_pred.shape:
            print(f"  ERROR: Cannot reconcile shapes {y_true.shape} vs {y_pred.shape}")
            return np.nan

    # IMPORTANT: Use the spatial mask, not NaN mask
    current_mask = np.asarray(mask, dtype=bool)

    # Handle mask shape
    if current_mask.shape != y_true.shape:
        if len(current_mask.shape) == 3 and len(y_true.shape) == 4:
            current_mask = np.expand_dims(current_mask, axis=-1)
        elif len(current_mask.shape) == 4 and len(y_true.shape) == 3:
            current_mask = np.squeeze(current_mask, axis=-1)

    # Flatten and apply mask
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    mask_flat = current_mask.flatten()

    # All three must line up element-for-element. Truncating to the
    # shortest (the previous behaviour) would quietly score a misaligned
    # subset instead of surfacing the shape bug that caused it.
    if not (len(y_true_flat) == len(y_pred_flat) == len(mask_flat)):
        raise ValueError(
            "PFI scoring arrays are not aligned: "
            f"y_true has {len(y_true_flat)} elements (shape {y_true.shape}), "
            f"y_pred has {len(y_pred_flat)} (shape {y_pred.shape}), "
            f"mask has {len(mask_flat)} (shape {current_mask.shape}). "
            "Fix the shapes upstream -- truncating them would score "
            "misaligned pixels against each other."
        )

    # Apply mask to get only valid pixels
    y_true_masked = y_true_flat[mask_flat]
    y_pred_masked = y_pred_flat[mask_flat]

    # Remove any remaining NaNs (should be none, but just in case)
    valid = ~(np.isnan(y_true_masked) | np.isnan(y_pred_masked))
    y_true_clean = y_true_masked[valid]
    y_pred_clean = y_pred_masked[valid]

    if len(y_true_clean) == 0:
        print("  WARNING: No valid pixels!")
        return np.nan

    if metric == 'mse':
        return mean_squared_error(y_true_clean, y_pred_clean)
    else:
        return np.mean(np.abs(y_true_clean - y_pred_clean))


def feature_importance_simple(model, X_test, y_test, feature_names,
                            mask=None, n_repeats=5, metric='mse',
                            predict_fn=None,
                            model_label="deterministic model, dropout off"):
    """
    Permutation feature importance with robust shape handling, in one process
    and without checkpoints. The pipeline now uses the resumable version in
    utils/feature_importance.py; this is kept for quick interactive use.

    PREDICTIONS: `predict_fn(inputs) -> (N, H, W, 1)` produces every prediction
    that is scored (the baseline and each permuted input). By default it is a
    single model.predict() pass with training=False, i.e. the DETERMINISTIC
    model. Pass a utils.mc_predict.MCMeanPredictor to score the MC-Dropout
    predictive mean instead; it rewinds the dropout RNG on every call, so the
    baseline and all permuted runs share dropout masks and MC noise largely
    cancels in the error difference. `model_label` names whichever was used,
    for the log and the plot.
    """

    # First, get a prediction to understand output shape
    print("Checking shapes...")

    # Take a single sample from inputs for a quick shape check
    if isinstance(X_test, list):
        X_test_sample = [x[:1] for x in X_test]
    else:
        X_test_sample = X_test[:1]

    # also sample y_test (if it has a batch dimension) so that the two
    # shapes are comparable. this avoids confusion when y_test contains
    # the full validation set but y_pred_test only has the first element.
    if hasattr(y_test, 'shape') and len(y_test.shape) >= 1:
        y_test_sample = y_test[:1]
    else:
        y_test_sample = y_test

    # Shape check only: one cheap deterministic pass has the same output shape
    # as the MC mean.
    y_pred_test = model.predict(X_test_sample, verbose=0)

    print(f"y_test sample shape: {y_test_sample.shape}")
    print(f"y_pred shape:         {y_pred_test.shape}")

    # IMPORTANT: Reshape y_pred if needed to match the *sample* shape
    if y_test_sample.shape != y_pred_test.shape:
        print(f"WARNING: Shape mismatch detected!")
        print(f"  y_test sample: {y_test_sample.shape}")
        print(f"  y_pred:        {y_pred_test.shape}")

        # Common case: y_pred might be missing a channel dimension
        if len(y_test_sample.shape) == 4 and len(y_pred_test.shape) == 3:
            print("  -> y_pred is missing channel dimension, expanding...")
            # We'll handle this in masked_score
        elif len(y_test_sample.shape) == 3 and len(y_pred_test.shape) == 4:
            print("  -> y_test sample is missing channel dimension, expanding...")
            y_test = np.expand_dims(y_test, axis=-1)
            print(f"  New y_test shape: {y_test.shape}")

    # Handle mask
    if mask is None:
        # This fallback is only correct if y_test still carries NaNs at the
        # invalid pixels. In this pipeline it does NOT: nan_masking() already
        # replaced every NaN in the data channel with 0.0 and moved the
        # validity flag into channel 1, so ~np.isnan(y_test) comes back
        # all-True and the zero-filled out-of-domain pixels get scored as if
        # they were genuine 0 anomalies, silently deflating every score. Warn
        # loudly rather than returning a plausible-looking wrong number.
        mask = ~np.isnan(y_test)
        n_masked = int(mask.size - np.sum(mask))
        print(f"Created mask from NaNs: {np.sum(mask)} valid pixels")
        if n_masked == 0:
            print("  WARNING: the NaN-derived mask marks EVERY pixel valid. If the "
                  "target was already NaN-filled (channel 0 zero-filled, validity in "
                  "channel 1), pass that validity mask explicitly via `mask=` -- "
                  "otherwise invalid pixels are being scored as real zeros.")
    else:
        mask = mask.astype(bool)
        print(f"Using provided mask: {np.sum(mask)} valid pixels")

    print(f"Mask shape: {mask.shape}")

    if predict_fn is None:
        def predict_fn(X):
            return model.predict(X, verbose=0)
    print(f"Scoring predictions from: {model_label}")

    def compute_score(y_true, y_pred):
        return masked_score(y_true, y_pred, mask, metric=metric)

    # Baseline score
    print("\nComputing baseline score...")
    y_pred_baseline = predict_fn(X_test)
    print(f"Baseline prediction shape: {y_pred_baseline.shape}")
    baseline_score = compute_score(y_test, y_pred_baseline)
    print(f"Baseline {metric.upper()}: {baseline_score:.6f}")

    if np.isnan(baseline_score):
        raise ValueError("Baseline score is NaN - check your data!")

    # Initialize importance
    importances = {}

    # Permute each input branch in turn (including T2M at index 0)
    print(f"\nComputing importance for {len(X_test)} features...")
    for idx in range(0, len(X_test)):
        feature_name = feature_names[idx]
        print(f"\n[{idx}/{len(X_test)-1}] {feature_name}...")
        scores = []

        for rep in range(n_repeats):
            # Only the permuted input needs a new array; the others are read,
            # never written, so they can be passed through by reference
            # (copying all of them on every repeat was pure allocation churn).
            X_permuted = list(X_test)

            # Shuffle along the batch dimension.
            perm_idx = np.random.permutation(X_test[idx].shape[0])
            # Permute the WHOLE input at once, so the data channel, its paired
            # mask channel, and any further channels all come from the SAME
            # shuffled sample. Indexing the batch axis with perm_idx already
            # returns a fresh array, so X_test itself is left untouched.
            # (Permuting channel 0 and channel 1 separately by hand also hard-
            # coded a 2-channel layout: an IndexError on a 1-channel input, and
            # a silent no-op for any channel beyond the second.)
            X_permuted[idx] = X_test[idx][perm_idx]

            # Predict and score
            y_pred_perm = predict_fn(X_permuted)
            score_perm = compute_score(y_test, y_pred_perm)

            # Importance = increase in error
            importance = score_perm - baseline_score
            scores.append(importance)

            if (rep + 1) % max(1, n_repeats // 3) == 0:
                print(f"  Repeat {rep+1}/{n_repeats}: {importance:+.6f}")

        # Average importance, plus the spread across repeats so a gap between
        # two features can be read against the permutation noise.
        mean_imp = np.mean(scores)
        std_imp = np.std(scores)
        importances[feature_name] = mean_imp
        print(f"  -> Mean importance: {mean_imp:+.6f}  "
              f"(std over {n_repeats} repeats: {std_imp:.6f})")

    return importances, baseline_score

def plot_importance_simple(importances, baseline_score, save_path='feature_importance.png',
                           model_label="deterministic model, dropout off"):
    """Simple bar plot."""

    sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    features = [f[0] for f in sorted_features]
    scores = [f[1] for f in sorted_features]

    colors = ['#d62728' if s > 0 else '#2ca02c' for s in scores]

    plt.figure(figsize=(10, 6))
    plt.barh(features, scores, color=colors, alpha=0.7)
    plt.xlabel('Feature Importance (Increase in MSE)')
    plt.title(f'Permutation Feature Importance ({model_label})\n'
              f'Baseline MSE: {baseline_score:.4f}')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    plt.subplots_adjust(left=0.2, right=0.95, top=0.93, bottom=0.1)
    # Create directory if it doesn't exist
    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved to {save_path}")
