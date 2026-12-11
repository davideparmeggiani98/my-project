import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
from tensorflow.keras.layers import Reshape
from tensorflow.keras import Model as KerasModel
import scipy.ndimage
from scipy.ndimage import zoom
import os
import warnings

from utils.mc_predict import build_mc_explainer_model, assert_dropout_active, GatherOutputs

# cartopy + the Milan shapefile overlay are optional (same guard as
# utils/academic_visualizations.py): without them the spatial SHAP maps are
# drawn on the bare grid.
try:
    import cartopy.crs as ccrs
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    from utils.milan_boundaries import add_milan_boundaries
    _MAPS_AVAILABLE = True
except ImportError as _e:
    ccrs = None
    _MAPS_AVAILABLE = False
    print(f"  [INFO] cartopy/geopandas unavailable ({_e}) — spatial SHAP maps will be "
          "drawn without the Milan boundaries.")


def _zoom_grid(arr, zoom_factors, order):
    """
    Upsample a 2-D field with cell-centre alignment.

    scipy's zoom() defaults to grid_mode=False, which maps input index i to
    output i*(n_in-1)/(n_out-1). For a 7 -> 14 upsample that places coarse
    cell i at fine index 13i/6 ~= 2.167i instead of 2i+0.5: the field ends up
    stretched by ~8% and offset by half a coarse cell, so the spatial SHAP
    maps do not line up with the grid they are plotted against. grid_mode=True
    treats the samples as cells rather than points, which is the right
    convention for a regridded geophysical field.
    """
    try:
        return zoom(arr, zoom_factors, order=order, grid_mode=True, mode='nearest')
    except TypeError:
        # scipy < 1.6 has no grid_mode; fall back to the old point convention.
        return zoom(arr, zoom_factors, order=order)


def shap_library_plots(shap_values, X_explain, feature_names,
                       max_display=20, show=True, save_prefix=None):
    """Use SHAP's own plot functions to visualise results."""
    # handle list-of-lists returned by GradientExplainer
    if isinstance(shap_values, list) and len(shap_values) == 1 and isinstance(shap_values[0], list):
        shap_values = shap_values[0]

    # iterate through each input if necessary
    for idx, sv in enumerate(shap_values):
        name = feature_names[idx]
        data = X_explain[idx] if isinstance(X_explain, list) else X_explain

        # flatten spatial dimensions for summary plot if needed — data must
        # be flattened the same way so shapes agree for shap.summary_plot
        if isinstance(sv, np.ndarray) and sv.ndim > 2:
            n_samples = sv.shape[0]
            # shap.summary_plot expects (n_samples, n_features)
            samples = sv.reshape(n_samples, -1)
            # flatten data to match
            data_arr = data if isinstance(data, np.ndarray) else np.array(data)
            data = data_arr.reshape(n_samples, -1)
            display_names = [f"{name}_{i}" for i in range(samples.shape[1])]
        else:
            samples = sv
            display_names = None

        plt.figure(figsize=(8, 6))
        shap.summary_plot(samples, data, feature_names=display_names,
                          show=False, max_display=max_display)
        if save_prefix:
            # Create directory if it doesn't exist
            save_dir = os.path.dirname(save_prefix)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir)
            plt.savefig(f"{save_prefix}_{name}_summary.png", dpi=600,
                        bbox_inches='tight')
        if show:
            plt.show()
        plt.close()

        # dependence plots can be added here if desired; the user may
        # pick specific flattened feature indices.


def build_shap_explainer_model(model, mc_passes_per_draw=None, output_pixel_idx=None):
    """
    Model handed to shap.GradientExplainer: inputs -> flattened output vector.

    mc_passes_per_draw=None : the DETERMINISTIC model (dropout off).
    mc_passes_per_draw=k>=1 : the MC-Dropout predictive mean, k passes per draw.
    output_pixel_idx        : flat indices of the output pixels to explain
                              (None: all of them).
    """
    if mc_passes_per_draw is not None:
        return build_mc_explainer_model(model, n_passes=mc_passes_per_draw,
                                        output_idx=output_pixel_idx)

    shape = model.output_shape
    if isinstance(shape, list):
        shape = shape[0]
    # output_shape is like (None, H, W, C) or (None, N)
    if len(shape) < 3 and output_pixel_idx is None:
        return model
    out = model.output
    if len(shape) >= 3:  # gridded output, as an image
        out = Reshape((-1,))(out)
    if output_pixel_idx is not None:
        out = GatherOutputs(output_pixel_idx, name="sampled_output_pixels")(out)
    return KerasModel(model.inputs, out)


def compute_shap_reduced(model, X_background, X_explain, feature_names,
                         mc_passes_per_draw=None, nsamples=100,
                         output_pixel_idx=None, batch_size=None, rseed=None):
    """
    Run GradientExplainer and collapse the output axis.

    Returns (shap_mag, shap_signed, shap_group, shap_group_valid).
    shap_mag / shap_signed: one array per model input, each shaped like that
    input, holding mean_j |shap_ij| and mean_j shap_ij over the explained
    output pixels j (see the comment at the collapse below).
    shap_group / shap_group_valid: one (n_samples,) array per model input,
    mean_j |sum_{i in input} shap_ij| -- the feature-level importance -- over
    all of the input's pixels and channels, and over its data channel on
    valid pixels only.

    WHICH MODEL IS EXPLAINED: see build_shap_explainer_model().

    nsamples: expected-gradients draws per explained sample (shap's
    `nsamples`). More draws lower the sampling noise, which matters because
    importances take |attribution| and noise biases that upward.

    output_pixel_idx: flat indices (row-major over the H x W output) of the
    output pixels to explain. GradientExplainer computes one gradient per
    output, so its cost is proportional to how many outputs it explains.
    Attributions for output j do not depend on which other outputs are
    explained, so mean_j |shap_ij| over a uniform random subset of output
    pixels is an unbiased estimate of the mean over the pixels it was drawn
    from, at a fraction of the cost.

    batch_size: GradientExplainer batch (None: nsamples, i.e. one gradient
    call per explained sample and output). rseed: seeds shap's random
    background / interpolation draws.
    """
    if mc_passes_per_draw is None:
        print("Explaining the deterministic model (dropout off)...")
    else:
        # ------------------------------------------------------------------
        # Explain the MC-Dropout mean.
        #
        # GradientExplainer computes expected gradients,
        #   phi_i = E_{x', a}[ (x_i - x'_i) * df(x' + a (x - x')) / dx_i ],
        # averaging over `nsamples` random (background x', interpolation a)
        # draws. For the MC mean f_bar = E_m[f_m] over dropout masks m the
        # gradient is linear, grad f_bar = E_m[grad f_m], so drawing fresh
        # dropout masks for every draw is an UNBIASED estimate of the MC
        # mean's attribution -- no inner T=200 loop is needed, and
        # mc_passes_per_draw=1 is enough: extra passes per draw only lower
        # variance, which extra draws (nsamples) do too.
        #
        # The wrapper must keep dropout on although shap (TF >= 2.16) calls it
        # as model(x, training=False); utils/mc_predict.py explains why a
        # plain wrapper would not, and assert_dropout_active() checks it here
        # by calling the wrapper exactly the way shap does.
        # ------------------------------------------------------------------
        print(f"Wrapping model for MC-Dropout SHAP: dropout forced on, "
              f"{mc_passes_per_draw} pass(es) averaged per gradient draw...")

    explainer_model = build_shap_explainer_model(model, mc_passes_per_draw, output_pixel_idx)
    if mc_passes_per_draw is not None:
        spread = assert_dropout_active(explainer_model, X_explain)
        print(f"  dropout active under training=False: max |difference| between "
              f"two calls = {spread:.4g}")
    print(f"  explainer output shape: {explainer_model.output_shape}"
          + ("" if output_pixel_idx is None
             else f" ({len(output_pixel_idx)} sampled output pixels)"))

    batch_size = int(batch_size) if batch_size else int(nsamples)
    print(f"Initializing SHAP GradientExplainer (background {X_background[0].shape[0]}, "
          f"batch_size {batch_size})...")
    explainer = shap.GradientExplainer(explainer_model, X_background, batch_size=batch_size)

    print(f"Computing SHAP values for {X_explain[0].shape[0]} samples, "
          f"nsamples={nsamples}...")
    shap_values = explainer.shap_values(X_explain, nsamples=nsamples, rseed=rseed)

    if isinstance(shap_values, list) and len(shap_values) == 1 and isinstance(shap_values[0], list):
        shap_values = shap_values[0]

    # GradientExplainer defaults to ranked_outputs=None, which for a
    # multi-output model explains EVERY output individually. Since the model
    # was wrapped with a flattening Reshape((-1,)) layer above for a large
    # spatial output, a shap version that indexes its result by OUTPUT (one
    # entry per explained pixel) rather than by model INPUT would silently
    # mis-index feature_names[idx] below instead of crashing clearly. Fail
    # loudly here with an actionable message instead.
    assert isinstance(shap_values, list) and len(shap_values) == len(feature_names), (
        f"Unexpected SHAP output structure: expected a list of {len(feature_names)} "
        f"arrays (one per model input: {feature_names}), but got "
        f"{('a list of length ' + str(len(shap_values))) if isinstance(shap_values, list) else type(shap_values)}. "
        "This typically happens when a shap version returns one entry per "
        "explained output instead of one per model input."
    )

    # ------------------------------------------------------------------
    # Collapse the output axis.
    #
    # Because of the flattening wrapper above, GradientExplainer returns one
    # array per model input of shape (n_samples, H, W, C, n_outputs): every
    # explained output pixel is attributed separately.
    #
    # The magnitude MUST be taken BEFORE the output axis is collapsed:
    #       mean_j |shap_ij|     <- effect on ANY output pixel  (importance)
    # and NOT
    #       |mean_j shap_ij|     <- effect on the DOMAIN-MEAN prediction
    #
    # The second form is what this code used to do, and it is the wrong
    # target for a super-resolution model. Since sum_i shap_ij = f_j(x) -
    # E[f_j(x)], averaging the SIGNED values over j yields exactly the SHAP
    # decomposition of the spatially averaged prediction. That:
    #   (a) divides any spatially localized predictor by ~n_outputs -- a
    #       coarse pixel that lifts all 364 outputs by `a` scores `a`, while a
    #       fine pixel that lifts only its own output by `b` scores b/364; and
    #   (b) cancels the positive-centre / negative-surround response that IS
    #       the fine-scale sharpening this model exists to produce.
    # Fine-resolution predictors (LST_fine) were being suppressed by up to
    # ~n_outputs, which is why they looked negligible.
    #
    # Both reductions are kept: magnitudes drive the importance ranking, and
    # the signed mean is retained purely for the spatial maps, where it
    # answers the different but legitimate question "which way does this pixel
    # push the domain mean" (over the explained output pixels).
    #
    # FEATURE-LEVEL importance (shap_group) needs a third order of
    # operations: sum the SIGNED attributions over the input's own pixels and
    # channels first, per output pixel j, then take |.|, then mean over j:
    #       mean_j |sum_{i in input} shap_ij|
    # The inner sum is the input's total contribution to output j -- the
    # quantity SHAP's additivity is about (sum over all inputs and i of
    # shap_ij = f_j(x) - E[f_j(x)]). Summing mean_j |shap_ij| over i instead
    # (the per-pixel magnitude above) is not additive: +/- contributions
    # that cancel inside the network still all count, and an input with more
    # pixels accumulates more of them. With 4x the pixels of the coarse inputs
    # and largely self-cancelling fine-scale attributions, LST_fine was ranked
    # first by that sum although PFI finds it the least important input.
    # Taking |.| per output j before averaging still keeps localized effects
    # (point (a) above): a fine pixel lifting its own output by b adds b there.
    # ------------------------------------------------------------------
    shap_mag = []
    shap_signed = []
    shap_group = []
    shap_group_valid = []
    for i, sv in enumerate(shap_values):
        sv = np.asarray(sv)
        in_shape = X_explain[i].shape  # (n_samples, H, W, C)
        if sv.shape[:len(in_shape)] != in_shape:
            raise ValueError(
                f"SHAP array for input {i} ({feature_names[i]}) has shape {sv.shape}, "
                f"whose leading axes do not match the input shape {in_shape}. "
                "Cannot identify which trailing axes are the model outputs."
            )
        out_axes = tuple(range(len(in_shape), sv.ndim))
        in_axes = tuple(range(1, len(in_shape)))
        # Data channel on valid pixels only (channel 1 = mask, 1 = valid); an
        # input without a mask channel counts all of its values.
        if len(in_shape) == 4 and in_shape[-1] == 2:
            valid = (np.asarray(X_explain[i])[..., 1] > 0)
            valid = valid.reshape(valid.shape + (1,) * len(out_axes))
            sv_valid = np.where(valid, sv[:, :, :, 0], 0.0)
            valid_axes = (1, 2)
        else:
            sv_valid = sv
            valid_axes = in_axes
        if out_axes:
            shap_mag.append(np.mean(np.abs(sv), axis=out_axes))
            shap_signed.append(np.mean(sv, axis=out_axes))
            shap_group.append(np.mean(np.abs(np.sum(sv, axis=in_axes)),
                                      axis=tuple(range(1, sv.ndim - len(in_axes)))))
            shap_group_valid.append(np.mean(np.abs(np.sum(sv_valid, axis=valid_axes)),
                                            axis=tuple(range(1, sv_valid.ndim - len(valid_axes)))))
        else:
            shap_mag.append(np.abs(sv))
            shap_signed.append(sv)
            shap_group.append(np.abs(np.sum(sv, axis=in_axes)))
            shap_group_valid.append(np.abs(np.sum(sv_valid, axis=valid_axes)))

    print(f"SHAP values computed. Number of inputs: {len(shap_values)}")
    for i, sv in enumerate(shap_values):
        print(f"  Input {i} ({feature_names[i]}): raw SHAP shape = {np.asarray(sv).shape}"
              f" -> reduced to {shap_mag[i].shape}")

    return shap_mag, shap_signed, shap_group, shap_group_valid


def summarize_shap(shap_mag, shap_signed, X_explain, feature_names, output_shapes,
                   shap_group=None, shap_group_valid=None):
    """
    Per-feature importance and upsampled spatial maps from the reduced SHAP
    arrays of compute_shap_reduced() (possibly concatenated over chunks).

    Returned `importances` are the feature-level attribution
    mean_j |sum_{i in input} shap_ij| (shap_group, see compute_shap_reduced),
    averaged over the explained samples; `importances_valid` is the same over
    the data channel on valid pixels only (shap_group_valid).
    `importances_sum_abs` is the older per-pixel sum of mean_j |shap_ij| over
    each input's native pixels, kept for reference only: it is not additive
    and inflates inputs with many self-cancelling pixels (LST_fine). It is
    also what `importances` falls back to when shap_group is None (chunks
    written before shap_group existed).
    """
    importances_sum_abs = {}
    importances_sum_abs_valid = {}
    # Target output shape (used only for the spatial maps)
    target_H, target_W = output_shapes[0][:2]  # Coding_explanation.txt

    importances = {}
    importances_valid = {}
    shap_per_feature = {}

    for i, name in enumerate(feature_names):
        mag = shap_mag[i]     # (n_samples, H, W, C), already |.|-reduced
        sgn = shap_signed[i]  # (n_samples, H, W, C), signed
        original_input = X_explain[i]

        print(f"  [{name}] reduced SHAP shape: {mag.shape}")

        if mag.ndim >= 4 and mag.shape[-1] == 2:
            mag_data = mag[..., 0]        # (n_samples, H, W) - data channel
            mag_mask_ch = mag[..., 1]     # (n_samples, H, W) - mask channel
            sgn_data = sgn[..., 0]
            input_mask = original_input[..., 1]
            has_mask = True
            print(f"  [{name}] Extracted SHAP for data channel: {mag_data.shape}")
            print(f"  [{name}] Extracted mask from input: {input_mask.shape}")
            print(f"  [{name}] Valid pixels per sample: min={np.sum(input_mask, axis=(1,2)).min():.0f}, "
                  f"max={np.sum(input_mask, axis=(1,2)).max():.0f}, "
                  f"mean={np.sum(input_mask, axis=(1,2)).mean():.1f}")
        elif mag.ndim >= 4 and mag.shape[-1] == 1:
            mag_data = mag[..., 0]
            mag_mask_ch = None
            sgn_data = sgn[..., 0]
            input_mask = None
            has_mask = False
            print(f"  [{name}] Single channel (no mask): {mag_data.shape}")
        else:
            mag_data = mag
            mag_mask_ch = None
            sgn_data = sgn
            input_mask = None
            has_mask = False
            print(f"  [{name}] No channel structure: {mag_data.shape}")

        # ------------------------------------------------------------------
        # Importance, computed on the NATIVE input grid and as a SUM over that
        # input's own pixels -- not as a per-pixel mean of an upsampled map.
        #
        # SHAP values are additive contributions, so the quantity comparable
        # across inputs is the TOTAL attribution an input carries. A per-pixel
        # mean is a per-pixel intensity, which is not comparable between a
        # 7x13 coarse input and a 14x26 fine one: it rewards whichever input
        # packs the same total attribution into fewer pixels. Upsampling the
        # coarse map to the fine grid first does not fix this, because
        # interpolation approximately preserves the mean -- and it also feeds
        # interpolation artefacts into the reported number. Both are avoided
        # by summing before any resampling.
        # ------------------------------------------------------------------
        if has_mask:
            valid = input_mask > 0
            per_sample_total = np.sum(np.where(valid, mag_data, 0.0), axis=(1, 2))
        else:
            per_sample_total = np.sum(mag_data, axis=tuple(range(1, mag_data.ndim)))

        # The mask channel is part of this input branch, so its attribution
        # belongs to this feature as well. Dropping it (the previous
        # behaviour) specifically penalised inputs with heavy missingness --
        # LST_fine is ~61% invalid, and there the mask channel genuinely
        # carries where-is-there-data information the model uses. It is summed
        # over ALL pixels, since the mask is informative exactly where the data
        # channel is not.
        if mag_mask_ch is not None:
            mask_ch_total = np.sum(mag_mask_ch, axis=(1, 2))
        else:
            mask_ch_total = np.zeros_like(per_sample_total)

        importance_data_only = float(np.mean(per_sample_total))
        importance_mask_only = float(np.mean(mask_ch_total))
        importance = importance_data_only + importance_mask_only
        importances_sum_abs[name] = importance
        importances_sum_abs_valid[name] = importance_data_only

        n_native = int(np.prod(mag_data.shape[1:]))
        print(f"  [{name}] Sum of per-pixel |SHAP| per sample = {importance:.6f} "
              f"(data channel {importance_data_only:.6f} + mask channel "
              f"{importance_mask_only:.6f}), summed over {n_native} native pixels")

        if shap_group is not None:
            importances[name] = float(np.mean(shap_group[i]))
            importances_valid[name] = float(np.mean(shap_group_valid[i]))
            print(f"  [{name}] Feature-level |SHAP| per sample = {importances[name]:.6f} "
                  f"(data channel on valid pixels {importances_valid[name]:.6f})")
        else:
            importances[name] = importance
            importances_valid[name] = importance_data_only

        # ------------------------------------------------------------------
        # Spatial maps: upsample the SIGNED attribution to the target grid.
        # Used for plotting only -- the importance above is already final.
        # ------------------------------------------------------------------
        if sgn_data.ndim >= 3:
            H_shap, W_shap = sgn_data.shape[1:3]
            zoom_factors = (target_H / H_shap, target_W / W_shap)
            print(f"  [{name}] Upsampling SHAP map from ({H_shap},{W_shap}) to "
                  f"({target_H},{target_W}) — zoom ({zoom_factors[0]:.2f},{zoom_factors[1]:.2f})")
            upsampled_list = []
            mask_list = []

            for sample_idx in range(sgn_data.shape[0]):
                upsampled_list.append(_zoom_grid(sgn_data[sample_idx], zoom_factors, order=1))
                if has_mask:
                    mask_up = _zoom_grid(input_mask[sample_idx], zoom_factors, order=0)
                    mask_list.append((mask_up > 0.5).astype(float))

            upsampled_array = np.stack(upsampled_list, axis=0)
            upsampled_mask = (np.stack(mask_list, axis=0) if has_mask else None)

            if has_mask:
                masked_shap = np.where(upsampled_mask > 0, np.abs(upsampled_array), np.nan)
            else:
                masked_shap = np.abs(upsampled_array)

            shap_per_feature[name] = {'shap': upsampled_array,
                                      'mask': upsampled_mask,
                                      'masked_shap': masked_shap}
        else:
            # Flat vector input – no spatial upsampling needed.
            shap_per_feature[name] = {'shap': sgn_data,
                                      'mask': None,
                                      'masked_shap': np.abs(sgn_data)}

    if shap_group is None:
        print("  WARNING: no feature-level SHAP (shap_group) available; importances are "
              "the per-pixel |SHAP| sum, which over-ranks inputs with many pixels.")
    return importances, shap_per_feature, importances_valid, importances_sum_abs


def compute_shap_importance(model, X_data, feature_names, output_shapes, n_background=50, n_samples=50,
                            mc_passes_per_draw=None, nsamples=100, output_pixel_idx=None,
                            batch_size=None, rseed=None):
    """
    Compute SHAP-based feature importance for multi-input model, in one call.
    The pipeline uses the chunked, checkpointed version in
    utils/feature_importance.py; this is kept for quick interactive use.

    Handles inputs with mask channel:
    - Channel 0 = data (valid pixels have real values, invalid pixels = 0)
    - Channel 1 = mask (1 = valid pixel, 0 = invalid pixel)

    See compute_shap_reduced() for mc_passes_per_draw, nsamples,
    output_pixel_idx, batch_size and rseed, and summarize_shap() for what the
    returned importances mean.
    """

    # Guard against requesting more background/explanation samples than are
    # actually available — np.random.choice(..., replace=False) would raise a
    # generic ValueError deep inside this call otherwise. Clamp to what's
    # available and warn, rather than letting SHAP/numpy surface a confusing
    # low-level error.
    available = len(X_data[0])
    if available < 1:
        raise ValueError("compute_shap_importance: no samples available in X_data to explain.")
    if n_background > available:
        print(f"WARNING: requested n_background={n_background} exceeds available "
              f"samples ({available}); clamping n_background to {available}.")
        n_background = available
    if n_samples > available:
        print(f"WARNING: requested n_samples={n_samples} exceeds available "
              f"samples ({available}); clamping n_samples to {available}.")
        n_samples = available

    print(f"Background samples: {n_background}, Explanation samples: {n_samples}")

    # Select background and explanation samples. Draw them as one disjoint
    # sample where the pool allows it: two independent draws from the same
    # pool (the previous behaviour) let a sample appear in its own background,
    # which shrinks its attributions toward zero.
    if n_background + n_samples <= available:
        pool = np.random.choice(available, n_background + n_samples, replace=False)
        bg_idx, ex_idx = pool[:n_background], pool[n_background:]
    else:
        print(f"WARNING: n_background + n_samples ({n_background + n_samples}) exceeds "
              f"the available samples ({available}); background and explanation sets "
              "will overlap and attributions will be biased low.")
        bg_idx = np.random.choice(available, n_background, replace=False)
        ex_idx = np.random.choice(available, n_samples, replace=False)

    X_background = [x[bg_idx] for x in X_data]
    X_explain = [x[ex_idx] for x in X_data]  # Keep this for mask extraction

    shap_mag, shap_signed, shap_group, shap_group_valid = compute_shap_reduced(
        model, X_background, X_explain, feature_names,
        mc_passes_per_draw=mc_passes_per_draw, nsamples=nsamples,
        output_pixel_idx=output_pixel_idx, batch_size=batch_size, rseed=rseed,
    )
    importances, shap_per_feature, _, _ = summarize_shap(
        shap_mag, shap_signed, X_explain, feature_names, output_shapes,
        shap_group=shap_group, shap_group_valid=shap_group_valid)

    # Plotting must not be able to destroy the (expensive) computation: this
    # helper used to run before the return, so a matplotlib/shap failure threw
    # away every SHAP value and surfaced upstream as a one-line
    # "feature_importance skipped (non-fatal)".
    try:
        shap_library_plots(shap_signed, X_explain, feature_names,
                           max_display=30, show=False, save_prefix='figs/shap')
    except Exception as _e:
        print(f"  WARNING: shap_library_plots failed (non-fatal, importances kept): {_e}")

    # NOTE: the second return value is the SIGNED, output-averaged attribution
    # (one array per input, shaped like that input), not the raw 5-D
    # per-output array, which is far too large to hand around.
    return importances, shap_signed, shap_per_feature


def plot_shap_importance(importances, save_path='shap_importance.png',
                         model_label="deterministic model, dropout off", unit=None,
                         valid_data_only=False):
    """Bar plot of feature-level |SHAP| attribution, mean_j |sum_{i in input} shap_ij|."""

    sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    features = [f[0] for f in sorted_features]
    scores = [f[1] for f in sorted_features]

    if valid_data_only:
        summed_over = "the input's valid data pixels, mask channel excluded"
        title = 'Feature Importance via SHAP (GradientExplainer) - valid data only'
    else:
        summed_over = "all of the input's pixels and channels"
        title = 'Feature Importance via SHAP (GradientExplainer)'
    unit_txt = f' [{unit}]' if unit else ''

    plt.figure(figsize=(10, 6))
    plt.barh(features, scores, color='steelblue', alpha=0.8)
    plt.xlabel(f'Feature-level |SHAP| per sample{unit_txt} (signed SHAP summed over {summed_over})')
    plt.title(f'{title}\n'
              f'{model_label}; |summed attribution| averaged over explained output pixels')
    plt.subplots_adjust(left=0.2, right=0.95, top=0.93, bottom=0.1)
    # Create directory if it doesn't exist
    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")


def _signed_maps(sv):
    """(n_samples, H, W) signed attribution, NaN where the input carries no data."""
    maps = np.asarray(sv['shap'], dtype=float)
    if sv['mask'] is not None:
        maps = np.where(sv['mask'] > 0, maps, np.nan)
    return maps


def plot_shap_spatial(shap_per_feature, save_path='shap_spatial.png', lats=None, lons=None,
                      unit=None):
    """
    Spatial SHAP maps, one panel per input: the mean over all explained
    samples, each pixel averaged over the samples in which that input has data
    there. Useful to see WHERE each feature matters spatially.

    All panels share one symmetric colour scale, so attribution magnitudes can
    be compared across inputs.

    The maps show the SIGNED, output-averaged attribution, i.e. which way each
    input pixel pushes the mean prediction over the explained output pixels.
    That is a different quantity from the importance ranking (which uses
    |attribution| per output pixel) -- a pixel that sharpens local structure
    without moving that mean shows up here as near-zero.

    lats, lons : 1-D cell centres of the output grid, which every map is
                 upsampled to. With cartopy available the maps are drawn on
                 it with the Milan municipality and province boundaries.
    unit       : colour-bar unit of the attributions (e.g. "K").
    """
    names = list(shap_per_feature)
    n_cols = len(names)
    with warnings.catch_warnings():
        # a pixel with no data in any sample has an all-NaN mean: left blank
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fields = {name: np.nanmean(_signed_maps(sv), axis=0)
                  for name, sv in shap_per_feature.items()}
    n_samples = shap_per_feature[names[0]]['shap'].shape[0]

    # One scale for every panel: 99th percentile of |attribution| pooled over
    # all inputs, so a single outlier pixel does not wash out the rest.
    pooled = np.concatenate([f[np.isfinite(f)] for f in fields.values()])
    vmax = float(np.percentile(np.abs(pooled), 99)) if pooled.size else 1.0
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    below = bool(pooled.size) and pooled.min() < -vmax
    above = bool(pooled.size) and pooled.max() > vmax
    extend = {(False, False): "neither", (True, False): "min",
              (False, True): "max", (True, True): "both"}[(below, above)]

    geo = _MAPS_AVAILABLE and lats is not None and lons is not None
    if lats is not None and not _MAPS_AVAILABLE:
        print("  [INFO] cartopy/geopandas unavailable: spatial SHAP maps drawn without boundaries.")
    proj = extent = None
    if geo:
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        dlat = float(np.median(np.abs(np.diff(lats)))) if lats.size > 1 else 0.05
        dlon = float(np.median(np.abs(np.diff(lons)))) if lons.size > 1 else 0.05
        proj = ccrs.PlateCarree()
        # padded by one cell so the outermost cells show whole
        extent = [lons.min() - dlon, lons.max() + dlon, lats.min() - dlat, lats.max() + dlat]

        def _ticks(lo, hi):
            t = mticker.MaxNLocator(4).tick_values(lo, hi)
            return t[(t >= lo) & (t <= hi)]
        xticks, yticks = _ticks(extent[0], extent[1]), _ticks(extent[2], extent[3])

    # A fixed light style: a dark style set globally by an earlier figure
    # (utils/scatter_plot.py) turned blank cells black and would hide the navy
    # province boundary.
    with plt.style.context("default"):
        fig, axes = plt.subplots(1, n_cols, figsize=(5.0 * n_cols, 3.4), squeeze=False,
                                 subplot_kw={"projection": proj} if geo else {})
        axes = axes[0]
        boundaries_ok = True
        for c, name in enumerate(names):
            ax, field = axes[c], fields[name]
            if geo:
                im = ax.pcolormesh(lons, lats, field, cmap='RdBu_r', norm=norm,
                                   transform=proj, shading='auto')
                # Plain axis ticks rather than gridliner labels: with
                # cartopy 0.25 / matplotlib 3.11, gridliner labels give the
                # axes a non-finite tight bbox, and bbox_inches='tight' then
                # crops every map out of the saved figure.
                ax.set_xticks(xticks, crs=proj)
                ax.set_yticks(yticks, crs=proj)
                ax.xaxis.set_major_formatter(LongitudeFormatter())
                ax.yaxis.set_major_formatter(LatitudeFormatter())
                ax.tick_params(labelsize=7, labelleft=(c == 0))
                ax.gridlines(draw_labels=False, linewidth=0.3, color='grey',
                             alpha=0.5, linestyle='--')
                ax.set_extent(extent, crs=proj)
                if boundaries_ok:
                    try:
                        # one legend for the figure, under the middle panel
                        add_milan_boundaries(
                            ax, add_legend=(c == n_cols // 2),
                            legend_kwargs=dict(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                                               ncol=2, frameon=False, fontsize=8))
                    except Exception as _e:
                        boundaries_ok = False
                        print(f"  WARNING: Milan boundaries not drawn on the SHAP maps: {_e}")
            else:
                im = ax.imshow(field, cmap='RdBu_r', norm=norm)
                ax.axis('off')

            if not np.isfinite(field).any():
                ax.text(0.5, 0.5, "no valid pixels", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color="#555555")
            ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[c]})  {name} — mean of {n_samples} samples",
                         fontsize=9, fontweight="bold", pad=5)

        plt.subplots_adjust(wspace=0.12, left=0.04, right=0.9, top=0.9, bottom=0.12)
        # one colour bar for all panels, matching the height of the drawn maps
        fig.canvas.draw()
        y0, y1 = axes[-1].get_position().y0, axes[-1].get_position().y1
        cb = fig.colorbar(im, cax=fig.add_axes([0.915, y0, 0.012, y1 - y0]), extend=extend)
        cb.ax.tick_params(labelsize=7)
        cb.set_label(f"signed SHAP [{unit}]" if unit else "signed SHAP", fontsize=8)
        # Create directory if it doesn't exist
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        fig.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close(fig)
    print(f"Plot saved to {save_path} (shared colour scale ±{vmax:.2e}{' ' + unit if unit else ''})")
