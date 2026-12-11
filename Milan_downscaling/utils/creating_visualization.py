import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
from utils.plots import plot_prediction_with_uncertainty, plot_spatial_comparison
import os


def creating_visualization(preds_da_sorted, ytest_da_sorted, PLOT_DIR, scale,
                           mean_test_denorm, test_times, ytest_denorm,
                           std_test_denorm, preds_denorm):

    print("Creating prediction visualizations...")

    # Valid-pixel mask built from the (index-order) arrays these plots actually
    # use — preds_denorm / ytest_denorm — so sea / out-of-domain pixels never
    # leak into displayed metrics or colour scales.
    valid_mask = np.isfinite(preds_denorm) & np.isfinite(ytest_denorm)

    # Skip uncertainty plots if MC Dropout is disabled
    if mean_test_denorm is not None:
        n = len(test_times)
        sample_indices = sorted({0, n // 2, max(n - 1, 0)})  # dedupe for tiny test sets
        for idx in sample_indices:
            plot_prediction_with_uncertainty(
                y_true=ytest_denorm,
                y_pred=mean_test_denorm,
                uncertainty=std_test_denorm,
                mask=valid_mask,
                idx=idx,
                out_path=os.path.join(PLOT_DIR, f'prediction_sample_{idx}.png'),
                title=f'Prediction - {test_times[idx]}',
                cmap_data='coolwarm',
                cmap_uncertainty='viridis',
                verbose=False
            )
    else:
        print("  Skipped (MC Dropout disabled - no uncertainty estimates)")

    print("Creating spatial comparison plot...")
    plot_spatial_comparison(
        y_true=ytest_denorm,
        y_pred=mean_test_denorm,
        mask=valid_mask,
        idx=len(test_times) // 2,
        out_path=os.path.join(PLOT_DIR, 'spatial_comparison.png'),
        title='Spatial Comparison - Middle Sample',
        verbose=True
    )

    # NOTE: the downscaled-vs-observed scatter is produced by
    # utils/scatter_plot.scatter_obs_vs_pred(), called separately from main.py
    # (Step 10). It is intentionally NOT duplicated here.

    print(f"✓ Visualizations saved to {PLOT_DIR}")
    return
