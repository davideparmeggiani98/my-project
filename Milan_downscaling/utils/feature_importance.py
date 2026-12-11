"""
Permutation feature importance (PFI) and SHAP for the SRDRN MC-Dropout mean,
split into resumable units.

Each unit writes one checkpoint under `work_dir` and is skipped when that
checkpoint already exists, so a job killed by the wall-time limit loses at
most the unit it was working on:

  plan            plan.json + plan_indices.npz -- the settings and every random
                  index (PFI subset, SHAP background / explained samples,
                  explained output pixels). Created once; every other unit
                  reads it, so separate processes compute the same thing.
  PFI baseline    pfi/baseline.json
  PFI feature i   pfi/feature{i}_rep{r}.json, one file per permutation repeat
  SHAP chunk c    shap/chunk{c}_of{C}.npz
  merge           importances, the Step-8 cross-check and the plots

feature_importance() runs every unit in one process (main.py's
RUN_FEATURE_IMPORTANCE path). Finished units are saved in
<OUTPUT_DIR>/feature_importance, so an interrupted run resumes its own work.

Why the defaults are much cheaper than the old T=200 / all-pixels run, with
the same estimands:
  * T_pfi=50: PFI compares MC means of the same T on permuted and unpermuted
    inputs with shared dropout masks, so MC noise largely cancels in the
    difference. The baseline MSE itself is biased up only by the mean MC
    variance / T (normalized units), which is tiny next to the MSE; merge
    prints the comparison with the Step-8 T=200 mean.
  * n_pfi_samples=1500: PFI is scored on a subset of test time steps,
    stratified by month x hour so the seasonal and diurnal mix is kept.
  * n_output_pixels=40: SHAP explains a random subset of valid output pixels
    instead of all of them; see utils/SHAP.compute_shap_reduced.
  * shap_mc_passes_per_draw=1: already unbiased (see utils/SHAP.py).
"""
import json
import os
import time

import numpy as np

from utils.PFI import plot_importance_simple, masked_score
from utils.mc_predict import (MCMeanPredictor, DeterministicPredictor,
                              build_inference_model, seed_dropout_generators)

# SHAP is an optional, heavy dependency. Guard the import so a machine without
# it doesn't kill the whole pipeline at import time (main.py imports this
# module unconditionally); the SHAP units are simply skipped instead.
try:
    from utils.SHAP import (compute_shap_reduced, summarize_shap, shap_library_plots,
                            plot_shap_importance, plot_shap_spatial)
    _SHAP_AVAILABLE = True
except ImportError as _e:
    _SHAP_AVAILABLE = False
    print(f"  [INFO] SHAP unavailable ({_e}) — SHAP feature importance will be skipped.")


# Settings that decide WHAT is computed, including everything that decides
# which dropout masks are drawn. They are frozen into the plan.
FI_DEFAULTS = dict(
    use_mc=True,              # explain the MC-Dropout mean (False: deterministic model)
    seed=1234,                # dropout RNG and every random index in the plan
    # --- PFI ---
    T_pfi=50,                 # MC passes per PFI evaluation
    n_repeats=3,              # permutations per feature
    n_pfi_samples=1500,       # test time steps scored (0: all), stratified by month x hour
    mc_batch_size=512,        # samples x passes per forward call
    passes_per_call=1,        # dropout passes per forward call (tiles the batch)
    jit_compile=False,        # XLA for the MC step (True, False, "auto" = GPU only). Off because
                              # XLA has no ResizeBicubic kernel: the bicubic UpSampling2D can't compile
    precision="auto",         # "auto" (mixed_float16 on GPU, if verified), "float32", "mixed_float16"
    # --- SHAP ---
    n_background=50,
    n_explain=50,
    shap_nsamples=100,        # expected-gradients draws per explained sample
    n_output_pixels=40,       # output pixels explained (0: every valid output pixel)
    shap_mc_passes_per_draw=1,
    shap_batch_size=0,        # GradientExplainer batch (0: shap_nsamples)
    n_shap_chunks=1,          # explained samples split into this many checkpoints
    # --- PFI sample restriction (the coverage test) ---
    # A cloud-gapped input (LST_fine is ~60% NaN) looks unimportant to PFI partly
    # because permuting it usually swaps one mostly-masked field for another. To
    # tell that apart from an intrinsic lack of information, score PFI only on
    # the time steps where the feature is actually observed: coverage_feature
    # names it, and a sample is kept when coverage_min <= valid fraction <=
    # coverage_max. "" (default) keeps every sample, i.e. the usual PFI.
    # Both ends are INCLUSIVE, so the low-coverage control (0 .. 0.2) keeps the
    # steps where the feature is absent altogether -- 2041 of the 7728 test
    # steps for LST_fine, and the purest no-information case there is. Pick
    # ranges that do not touch (0-0.2 against 0.8-1.0) to keep them disjoint.
    coverage_feature="",
    coverage_min=0.0,
    coverage_max=1.0,
)

# An output pixel counts as valid for SHAP if it is valid in at least this
# fraction of test time steps.
OUTPUT_PIXEL_MIN_VALID_FRACTION = 0.5


# ----------------------------------------------------------------------------
# Checkpoint files
# ----------------------------------------------------------------------------
def plan_path(work_dir):
    return os.path.join(work_dir, "plan.json")


def plan_indices_path(work_dir):
    return os.path.join(work_dir, "plan_indices.npz")


def pfi_baseline_path(work_dir):
    return os.path.join(work_dir, "pfi", "baseline.json")


def pfi_repeat_path(work_dir, feature_idx, repeat):
    return os.path.join(work_dir, "pfi", f"feature{feature_idx}_rep{repeat}.json")


def shap_chunk_path(work_dir, chunk, n_chunks):
    return os.path.join(work_dir, "shap", f"chunk{chunk:03d}_of{n_chunks:03d}.npz")


def _write_json(path, obj):
    # Write-then-rename, so a job killed mid-write never leaves a truncated
    # checkpoint that a later run would mistake for a finished unit.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _write_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
def resolve_settings(overrides=None):
    """(full settings, explicitly given settings). None means 'not given'."""
    given = {k: v for k, v in (overrides or {}).items() if v is not None}
    unknown = sorted(set(given) - set(FI_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown feature-importance settings {unknown}; "
                         f"valid: {sorted(FI_DEFAULTS)}")
    return {**FI_DEFAULTS, **given}, given


def _target_fingerprint(y_target):
    return {
        "shape": [int(d) for d in y_target.shape],
        "data_sum": float(np.sum(y_target[..., 0], dtype=np.float64)),
        "n_valid": int(np.sum(y_target[..., 1] == 1.0)),
    }


def _stratified_subset(n_total, n_pick, test_times, rng, eligible=None):
    """
    n_pick indices, allocated proportionally over month x hour strata. With
    *eligible*, only those samples can be drawn and the strata are counted
    inside that pool, so the subset keeps the POOL's month x hour mix (a
    coverage-restricted pool is seasonally skewed -- clear nights cluster -- and
    re-stratifying it to the full test set's mix is impossible, not merely
    different).
    """
    pool = np.arange(n_total) if eligible is None else np.sort(np.asarray(eligible))
    n_pool = int(pool.size)
    if not n_pick or n_pick >= n_pool:
        return pool
    if test_times is None:
        print("  [plan] no test_times: PFI subset drawn uniformly, not stratified.")
        return np.sort(rng.choice(pool, n_pick, replace=False))

    import pandas as pd
    times = pd.DatetimeIndex(np.asarray(test_times))[pool]
    strata = np.asarray(times.month) * 100 + np.asarray(times.hour)
    _, inverse, counts = np.unique(strata, return_inverse=True, return_counts=True)

    # Largest-remainder rounding of the proportional quotas.
    quota = counts * n_pick / n_pool
    alloc = np.floor(quota).astype(int)
    shortfall = n_pick - int(alloc.sum())
    alloc[np.argsort(-(quota - alloc), kind="stable")[:shortfall]] += 1

    picked = [rng.choice(pool[np.flatnonzero(inverse == k)], a, replace=False)
              for k, a in enumerate(alloc) if a > 0]
    return np.sort(np.concatenate(picked))


def sample_coverage(test_inputs, feature_names):
    """
    {feature: (N,) valid fraction per time step}, from each input's mask channel
    (channel 1, 1 = valid; see data/nan_masking.py). A feature with no mask
    channel is reported as fully covered.
    """
    out = {}
    for name, x in zip(feature_names, test_inputs):
        x = np.asarray(x)
        if x.ndim == 4 and x.shape[-1] >= 2:
            out[name] = (x[..., 1] == 1.0).mean(axis=tuple(range(1, x.ndim - 1)))
        else:
            out[name] = np.ones(x.shape[0], dtype=np.float64)
    return out


def _coverage_pool(cfg, coverage, n_test, test_times=None):
    """
    (eligible sample indices or None, description) for the coverage_* settings.
    *coverage* is the sample_coverage() mapping; None means it was not supplied.
    """
    name = str(cfg.get("coverage_feature") or "")
    if not name:
        return None, None
    lo, hi = float(cfg.get("coverage_min", 0.0)), float(cfg.get("coverage_max", 1.0))
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"need 0 <= coverage_min <= coverage_max <= 1, got {lo} and {hi}")
    if coverage is None:
        raise ValueError(f"coverage_feature={name!r} needs the per-sample coverage; "
                         "pass coverage=sample_coverage(test_inputs, feature_names)")
    if name not in coverage:
        raise ValueError(f"coverage_feature={name!r} is not one of {sorted(coverage)}")
    cov = np.asarray(coverage[name], dtype=np.float64)
    if cov.shape != (n_test,):
        raise ValueError(f"coverage[{name!r}] has shape {cov.shape}, expected ({n_test},)")

    eligible = np.flatnonzero((cov >= lo) & (cov <= hi))
    if eligible.size == 0:
        raise ValueError(f"no test step has {lo} <= {name} coverage <= {hi} "
                         f"(coverage runs {cov.min():.3f}..{cov.max():.3f})")
    info = {"feature": name, "min": lo, "max": hi,
            "n_eligible": int(eligible.size), "n_test": int(n_test),
            "mean_coverage_eligible": float(cov[eligible].mean()),
            "mean_coverage_all": float(cov.mean())}
    print(f"  [plan] {name} coverage in [{lo:.0%}, {hi:.0%}]: {eligible.size:,} of "
          f"{n_test:,} test steps ({100 * eligible.size / n_test:.1f}%), "
          f"mean coverage {info['mean_coverage_eligible']:.3f} "
          f"(all steps {info['mean_coverage_all']:.3f})")
    if test_times is not None:
        import pandas as pd
        months = pd.DatetimeIndex(np.asarray(test_times))[eligible].month
        info["month_counts"] = {int(m): int(c) for m, c in
                                zip(*np.unique(np.asarray(months), return_counts=True))}
    return eligible, info


def _shap_sample_indices(available, n_background, n_explain, rng):
    """Background and explained samples, disjoint when the pool allows it."""
    n_background = min(n_background, available)
    n_explain = min(n_explain, available)
    if n_background + n_explain <= available:
        pool = rng.choice(available, n_background + n_explain, replace=False)
        return pool[:n_background], pool[n_background:]
    # A sample inside its own background has its attributions shrunk toward 0.
    print(f"  [plan] WARNING: n_background + n_explain exceeds the {available} test "
          "samples; background and explained sets overlap (attributions biased low).")
    return (rng.choice(available, n_background, replace=False),
            rng.choice(available, n_explain, replace=False))


def _sample_output_pixels(y_target, n_pixels, rng):
    """Flat (row-major H x W) indices of valid output pixels to explain."""
    valid_frac = np.mean(y_target[..., 1] == 1.0, axis=0).reshape(-1)
    candidates = np.flatnonzero(valid_frac >= OUTPUT_PIXEL_MIN_VALID_FRACTION)
    if candidates.size == 0:
        print("  [plan] WARNING: no output pixel is valid in >= "
              f"{OUTPUT_PIXEL_MIN_VALID_FRACTION:.0%} of test steps; sampling from all.")
        candidates = np.arange(valid_frac.size)
    print(f"  [plan] {candidates.size} of {valid_frac.size} output pixels are valid "
          "SHAP candidates.")
    if not n_pixels or n_pixels >= candidates.size:
        return candidates
    return np.sort(rng.choice(candidates, n_pixels, replace=False))


def _print_plan(plan, idx):
    cfg = plan["config"]
    n_features = len(plan["feature_names"])
    n_pfi = int(idx["pfi_idx"].size)
    n_ex = int(idx["shap_explain_idx"].size)
    n_out = int(idx["output_pixel_idx"].size)
    print(f"\n[FI plan] {plan_path(plan['work_dir'])}")
    for k in FI_DEFAULTS:
        print(f"  {k:26s}= {cfg[k]}")
    cov = plan.get("coverage")
    if cov:
        print(f"  PFI samples restricted to {cov['min']:.0%} <= {cov['feature']} coverage "
              f"<= {cov['max']:.0%}: {cov['n_eligible']:,} of {cov['n_test']:,} test steps "
              f"eligible, {n_pfi:,} scored")
    if cfg["use_mc"]:
        pfi_cost = (1 + n_features * cfg["n_repeats"]) * cfg["T_pfi"] * n_pfi
        print(f"  PFI : (1 + {n_features} x {cfg['n_repeats']}) evaluations x T={cfg['T_pfi']} "
              f"x {n_pfi} test steps = {pfi_cost:,} forward sample-passes")
    mc = cfg["shap_mc_passes_per_draw"] if cfg["use_mc"] else 1
    shap_cost = n_ex * cfg["shap_nsamples"] * n_out * mc
    print(f"  SHAP: {n_ex} explained x {cfg['shap_nsamples']} draws x {n_out} output pixels "
          f"x {mc} pass(es) = {shap_cost:,} forward+backward sample-passes")


def create_plan(work_dir, y_target, feature_names, input_shapes, test_times=None,
                settings=None, coverage=None):
    cfg, _ = resolve_settings(settings)
    if int(cfg["n_shap_chunks"]) < 1:
        raise ValueError("n_shap_chunks must be >= 1")
    n_test = int(y_target.shape[0])
    seed = int(cfg["seed"])
    eligible, coverage_info = _coverage_pool(cfg, coverage, n_test, test_times)

    idx = {
        "pfi_idx": _stratified_subset(n_test, int(cfg["n_pfi_samples"]), test_times,
                                      np.random.default_rng([seed, 0]), eligible=eligible),
        "output_pixel_idx": _sample_output_pixels(y_target, int(cfg["n_output_pixels"]),
                                                  np.random.default_rng([seed, 2])),
    }
    idx["shap_background_idx"], idx["shap_explain_idx"] = _shap_sample_indices(
        n_test, int(cfg["n_background"]), int(cfg["n_explain"]),
        np.random.default_rng([seed, 1]))

    plan = {
        "version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "work_dir": os.path.abspath(work_dir),
        "config": cfg,
        "feature_names": list(feature_names),
        "input_shapes": [[int(d) for d in s] for s in input_shapes],
        "output_hw": [int(y_target.shape[1]), int(y_target.shape[2])],
        "target_fingerprint": _target_fingerprint(y_target),
        "coverage": coverage_info,   # None unless coverage_feature is set
    }
    _write_npz(plan_indices_path(work_dir), **idx)
    _write_json(plan_path(work_dir), plan)  # written last: marks a complete plan
    _print_plan(plan, idx)
    return plan, idx


def load_plan(work_dir):
    if not os.path.exists(plan_path(work_dir)):
        return None
    plan = _read_json(plan_path(work_dir))
    # A plan written before a setting existed simply did not have it; filling in
    # the default keeps its finished checkpoints usable (the defaults are the
    # old behaviour).
    plan["config"] = {**FI_DEFAULTS, **plan["config"]}
    plan.setdefault("coverage", None)
    with np.load(plan_indices_path(work_dir)) as z:
        idx = {k: z[k] for k in z.files}
    return plan, idx


def get_plan(work_dir, y_target, feature_names, input_shapes, test_times=None,
             settings=None, create=False, coverage=None):
    """
    The plan in work_dir, checked against this test set and these settings;
    created if missing and create=True.
    """
    loaded = load_plan(work_dir)
    if loaded is None:
        if not create:
            raise FileNotFoundError(f"No feature-importance plan in {work_dir}; "
                                    "run the 'prepare' stage first.")
        return create_plan(work_dir, y_target, feature_names, input_shapes,
                           test_times=test_times, settings=settings, coverage=coverage)

    plan, idx = loaded
    problems = []
    if plan["feature_names"] != list(feature_names):
        problems.append(f"feature_names {plan['feature_names']} != {list(feature_names)}")
    if plan["input_shapes"] != [[int(d) for d in s] for s in input_shapes]:
        problems.append(f"input shapes {plan['input_shapes']} != {input_shapes}")
    fp, cur = plan["target_fingerprint"], _target_fingerprint(y_target)
    if (fp["shape"] != cur["shape"] or fp["n_valid"] != cur["n_valid"]
            or not np.isclose(fp["data_sum"], cur["data_sum"], rtol=1e-6)):
        problems.append(f"test target differs from the one the plan was made for "
                        f"({fp} vs {cur})")
    _, given = resolve_settings(settings)
    for k, v in given.items():
        if plan["config"].get(k) != v:
            problems.append(f"setting {k}={v!r} but the plan has {plan['config'].get(k)!r}")
    if problems:
        raise ValueError(
            f"The feature-importance plan in {work_dir} does not match this run:\n  - "
            + "\n  - ".join(problems)
            + f"\nIts checkpoints were computed for that plan. Delete {work_dir} to start "
              "over with the new data/settings.")

    print(f"[FI] Using existing plan {plan_path(work_dir)} (created {plan['created']}).")
    _print_plan(plan, idx)
    return plan, idx


def task_units(plan):
    """SLURM array order: PFI baseline, one PFI unit per feature, one per SHAP chunk."""
    units = [("pfi-baseline", None)]
    units += [("pfi-feature", i) for i in range(len(plan["feature_names"]))]
    units += [("shap", c) for c in range(int(plan["config"]["n_shap_chunks"]))]
    return units


def unit_status(work_dir, plan):
    """[(label, checkpoints done, checkpoints expected)] for every unit."""
    cfg = plan["config"]
    rows = []
    for kind, arg in task_units(plan):
        if kind == "pfi-baseline":
            label, paths = kind, [pfi_baseline_path(work_dir)]
        elif kind == "pfi-feature":
            label = f"pfi-feature {arg} ({plan['feature_names'][arg]})"
            paths = [pfi_repeat_path(work_dir, arg, r) for r in range(int(cfg["n_repeats"]))]
        else:
            label = f"shap chunk {arg}"
            paths = [shap_chunk_path(work_dir, arg, int(cfg["n_shap_chunks"]))]
        rows.append((label, sum(os.path.exists(p) for p in paths), len(paths)))
    return rows


# ----------------------------------------------------------------------------
# Units
# ----------------------------------------------------------------------------
_MASK_KEYS = ("estimator", "device", "jit_compile", "precision",
              "samples_per_call", "passes_per_call", "seed")


class FeatureImportanceRunner:
    """Runs the units of one plan on one test set. `model` may be None for merge."""

    def __init__(self, model, test_inputs, y_target, plan, idx, work_dir):
        self.model = model
        self.test_inputs = list(test_inputs)
        self.y_target = y_target
        self.plan = plan
        self.cfg = plan["config"]
        self.idx = idx
        self.work_dir = work_dir
        self.feature_names = plan["feature_names"]
        if len(self.test_inputs) != len(self.feature_names):
            raise ValueError(f"{len(self.test_inputs)} test inputs but "
                             f"{len(self.feature_names)} feature names")
        self._pfi_data = None
        self._predictor = None

    # --- PFI ----------------------------------------------------------------
    def _pfi_arrays(self):
        if self._pfi_data is None:
            sel = self.idx["pfi_idx"]
            y = self.y_target[sel]
            self._pfi_data = ([x[sel] for x in self.test_inputs], y[..., 0:1], y[..., 1] == 1.0)
        return self._pfi_data

    def _get_predictor(self):
        if self._predictor is not None:
            return self._predictor
        if self.model is None:
            raise RuntimeError("PFI units need the model")
        cfg = self.cfg
        X, _, mask = self._pfi_arrays()
        print(f"[PFI] {X[0].shape[0]} test steps, {int(mask.sum()):,} valid target pixels")
        if cfg["use_mc"]:
            model, precision = build_inference_model(self.model, cfg["precision"],
                                                     [x[:8] for x in X])
            predictor = MCMeanPredictor(
                model, T=int(cfg["T_pfi"]), batch_size=int(cfg["mc_batch_size"]),
                passes_per_call=int(cfg["passes_per_call"]), seed=int(cfg["seed"]),
                jit_compile=cfg["jit_compile"], precision=precision)
            if predictor.check_common_random_numbers(X):
                print("[MC] Common random numbers ON: baseline and permuted runs "
                      "share dropout masks.")
            else:
                print("[MC] WARNING: common random numbers OFF (dropout RNG could not "
                      "be rewound). Importances stay unbiased -- baseline and permuted "
                      "runs use the same T -- but carry extra MC noise; consider "
                      "raising n_repeats.")
        else:
            predictor = DeterministicPredictor(self.model, batch_size=int(cfg["mc_batch_size"]))
        self._predictor = predictor
        return predictor

    def _score(self, X):
        _, y, mask = self._pfi_arrays()
        predictor = self._get_predictor()
        t0 = time.time()
        score = float(masked_score(y, predictor(X), mask, metric="mse"))
        if not np.isfinite(score):
            raise ValueError("PFI score is NaN - check the data")
        return {"score": score, "seconds": round(time.time() - t0, 1), **predictor.info()}

    def run_pfi_baseline(self):
        path = pfi_baseline_path(self.work_dir)
        if os.path.exists(path):
            print(f"[PFI] baseline: done already ({path})")
            return _read_json(path)
        print("\n[PFI] Computing baseline score...")
        record = self._score(self._pfi_arrays()[0])
        _write_json(path, record)
        print(f"[PFI] baseline MSE = {record['score']:.6f} ({record['seconds']}s) -> {path}")
        return record

    def run_pfi_feature(self, feature_idx):
        name = self.feature_names[feature_idx]
        X, _, _ = self._pfi_arrays()
        n = X[0].shape[0]
        for r in range(int(self.cfg["n_repeats"])):
            path = pfi_repeat_path(self.work_dir, feature_idx, r)
            if os.path.exists(path):
                print(f"[PFI] {name} repeat {r}: done already")
                continue
            print(f"\n[PFI] {name} repeat {r + 1}/{self.cfg['n_repeats']}...")
            # The permutation depends only on (seed, feature, repeat), so a
            # resumed or parallel run draws the same one.
            perm = np.random.default_rng([int(self.cfg["seed"]), 10, feature_idx, r]).permutation(n)
            X_permuted = list(X)
            # Permute the WHOLE input at once, so the data channel, its paired
            # mask channel, and any further channels all come from the SAME
            # shuffled sample.
            X_permuted[feature_idx] = X[feature_idx][perm]
            record = {"feature_index": feature_idx, "feature": name, "repeat": r,
                      **self._score(X_permuted)}
            _write_json(path, record)
            print(f"[PFI] {name} repeat {r}: MSE = {record['score']:.6f} "
                  f"({record['seconds']}s)")

    # --- SHAP ---------------------------------------------------------------
    def run_shap_chunk(self, chunk):
        cfg = self.cfg
        n_chunks = int(cfg["n_shap_chunks"])
        if not 0 <= chunk < n_chunks:
            raise ValueError(f"SHAP chunk {chunk} out of range 0..{n_chunks - 1}")
        path = shap_chunk_path(self.work_dir, chunk, n_chunks)
        if os.path.exists(path):
            with np.load(path) as z:
                stale = z["explain_idx"].size > 0 and "group_0" not in z.files
            if not stale:
                print(f"[SHAP] chunk {chunk}: done already ({path})")
                return
            # Written before the feature-level importance (group_i) existed:
            # the collapsed arrays cannot give it back, so the chunk is redone.
            print(f"[SHAP] chunk {chunk}: {path} has no feature-level SHAP; recomputing")
        if not _SHAP_AVAILABLE:
            raise ImportError("shap is not installed; cannot run SHAP units")
        if self.model is None:
            raise RuntimeError("SHAP units need the model")

        explain_idx = np.array_split(self.idx["shap_explain_idx"], n_chunks)[chunk]
        if explain_idx.size == 0:
            _write_npz(path, explain_idx=explain_idx)
            return
        bg = self.idx["shap_background_idx"]
        X_background = [x[bg] for x in self.test_inputs]
        X_explain = [x[explain_idx] for x in self.test_inputs]
        seed = int(cfg["seed"])
        print(f"\n[SHAP] chunk {chunk + 1}/{n_chunks}: {explain_idx.size} samples")

        seed_dropout_generators(self.model, seed + 1000 + chunk)
        t0 = time.time()
        shap_mag, shap_signed, shap_group, shap_group_valid = compute_shap_reduced(
            self.model, X_background, X_explain, self.feature_names,
            mc_passes_per_draw=(int(cfg["shap_mc_passes_per_draw"]) if cfg["use_mc"] else None),
            nsamples=int(cfg["shap_nsamples"]),
            output_pixel_idx=self.idx["output_pixel_idx"],
            batch_size=int(cfg["shap_batch_size"]) or None,
            rseed=seed + chunk,
        )
        arrays = {"explain_idx": explain_idx, "seconds": np.float64(time.time() - t0)}
        for i in range(len(self.feature_names)):
            arrays[f"mag_{i}"] = shap_mag[i].astype(np.float32)
            arrays[f"signed_{i}"] = shap_signed[i].astype(np.float32)
            arrays[f"group_{i}"] = shap_group[i].astype(np.float32)
            arrays[f"group_valid_{i}"] = shap_group_valid[i].astype(np.float32)
        _write_npz(path, **arrays)
        print(f"[SHAP] chunk {chunk}: {time.time() - t0:.1f}s -> {path}")

    # --- merge --------------------------------------------------------------
    def merge(self, plot_dir, scaler_high=None, reference_mc_mean=None,
              lats=None, lons=None, test_times=None, skip_shap=False):
        """
        Merge whatever is complete; return the list of missing checkpoints.
        lats/lons (output grid) put the spatial SHAP maps on a map with the
        Milan boundaries; test_times dates the single-sample SHAP map.
        scaler_high (target scaler) also puts the SHAP numbers and maps in K;
        without it they stay in standardized target units.
        skip_shap: PFI only, so a run that never scheduled the SHAP units does
        not report them as missing (a coverage test needs PFI alone).
        """
        os.makedirs(plot_dir, exist_ok=True)
        missing = self._merge_pfi(plot_dir, scaler_high, reference_mc_mean)
        if not skip_shap:
            missing += self._merge_shap(plot_dir, scaler_high=scaler_high, lats=lats, lons=lons,
                                        test_times=test_times)
        return missing

    @staticmethod
    def _warn_mixed_backends(records, what):
        keys = {tuple(str(rec.get(k)) for k in _MASK_KEYS) for rec in records}
        if len(keys) > 1:
            print(f"[{what} merge] WARNING: checkpoints were computed with different "
                  f"backends {sorted(keys)} ({', '.join(_MASK_KEYS)}). Dropout masks "
                  "differ between them, so common random numbers do not hold across "
                  "those files: importances stay unbiased but are noisier.")
        if any(rec.get("common_random_numbers") is False for rec in records):
            print(f"[{what} merge] WARNING: some checkpoints ran with common random "
                  "numbers OFF.")

    def _merge_pfi(self, plot_dir, scaler_high, reference_mc_mean):
        cfg = self.cfg
        n_repeats = int(cfg["n_repeats"])
        needed = [pfi_baseline_path(self.work_dir)] + [
            pfi_repeat_path(self.work_dir, i, r)
            for i in range(len(self.feature_names)) for r in range(n_repeats)]
        missing = [p for p in needed if not os.path.exists(p)]
        if missing:
            print(f"\n[PFI merge] {len(missing)} checkpoint(s) missing -- PFI not merged:")
            for p in missing:
                print(f"  {p}")
            return missing

        base = _read_json(pfi_baseline_path(self.work_dir))
        records = [base]
        importances, spreads = {}, {}
        for i, name in enumerate(self.feature_names):
            reps = [_read_json(pfi_repeat_path(self.work_dir, i, r)) for r in range(n_repeats)]
            records += reps
            diffs = [rec["score"] - base["score"] for rec in reps]
            importances[name] = float(np.mean(diffs))
            spreads[name] = float(np.std(diffs))
        self._warn_mixed_backends(records, "PFI")

        n_steps = int(self.idx["pfi_idx"].size)
        model_label = (f"MC-Dropout mean, T={cfg['T_pfi']}, {n_steps} test steps"
                       if cfg["use_mc"] else f"deterministic model, {n_steps} test steps")
        cov = self.plan.get("coverage")
        if cov:
            model_label += (f", {cov['min']:.0%} <= {cov['feature']} coverage "
                            f"<= {cov['max']:.0%}")

        # Print results (like Random Forest)
        print(f"\nFeature Importances ({model_label}):")
        print("=" * 50)
        for feature, importance in sorted(importances.items(), key=lambda x: x[1], reverse=True):
            print(f"{feature:25s}: {importance:+.6f}  (std over {n_repeats} repeats: "
                  f"{spreads[feature]:.6f})")
        print("=" * 50)
        print(f"Baseline MSE: {base['score']:.6f}")

        # Cross-check the recomputed MC baseline against the Step-8 MC mean on
        # the same test steps. Both average dropout passes of the same model
        # (T_pfi vs Step 8's T), so they should agree to within MC noise. For
        # run 139853 the full-test-set Step-8 MSE_norm was 0.089001.
        if cfg["use_mc"] and reference_mc_mean is not None and scaler_high is not None:
            _, y, mask = self._pfi_arrays()
            y_true = y[..., 0]
            ref = np.asarray(reference_mc_mean[self.idx["pfi_idx"]], dtype=np.float64)
            if ref.shape != y_true.shape:
                print(f"[MC cross-check] skipped: reference shape {ref.shape} "
                      f"!= target shape {y_true.shape}")
            else:
                ref_norm = ((ref - float(scaler_high.mean_[0])) / float(scaler_high.scale_[0]))
                ref_mse = float(np.mean((ref_norm[mask] - y_true[mask]) ** 2))
                rel = abs(base["score"] - ref_mse) / ref_mse
                print(f"[MC cross-check] Step-8 MC mean MSE = {ref_mse:.6f} | "
                      f"recomputed PFI baseline = {base['score']:.6f} | "
                      f"relative difference = {100 * rel:.2f}% (same {n_steps} test steps)")
                if rel > 0.02:
                    print("[MC cross-check] WARNING: the two MC means differ by more "
                          "than MC noise explains -- check that the model and the "
                          "sample order match Step 8. (A T_pfi much smaller than "
                          "Step 8's T also raises the PFI baseline, by the mean MC "
                          "variance x (1/T_pfi - 1/T).)")

        _write_json(os.path.join(self.work_dir, "pfi_importances.json"), {
            "model_label": model_label, "baseline_mse": base["score"],
            "importance": importances, "std_over_repeats": spreads,
            "n_pfi_steps": n_steps, "coverage": cov,
        })
        # A coverage-restricted run must not overwrite the unrestricted figure.
        suffix = (f"_{cov['feature']}_cov{cov['min']:.0%}-{cov['max']:.0%}".replace("%", "")
                  if cov else "")
        plot_importance_simple(importances, base["score"],
                               os.path.join(plot_dir, f'feature_importance{suffix}.png'),
                               model_label=model_label)
        return []

    def _merge_shap(self, plot_dir, scaler_high=None, lats=None, lons=None, test_times=None):
        cfg = self.cfg
        n_chunks = int(cfg["n_shap_chunks"])
        paths = [shap_chunk_path(self.work_dir, c, n_chunks) for c in range(n_chunks)]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            print(f"\n[SHAP merge] {len(missing)} chunk(s) missing -- SHAP not merged:")
            for p in missing:
                print(f"  {p}")
            return missing
        if not _SHAP_AVAILABLE:
            print("\n[SHAP merge] skipped — shap not installed.")
            return []

        n_features = len(self.feature_names)
        chunks = []
        for p in paths:
            with np.load(p) as z:
                if z["explain_idx"].size:
                    chunks.append({k: z[k] for k in z.files})
        if not chunks:
            print("\n[SHAP merge] no explained samples.")
            return []
        explain_idx = np.concatenate([ch["explain_idx"] for ch in chunks])
        shap_mag = [np.concatenate([ch[f"mag_{i}"] for ch in chunks]) for i in range(n_features)]
        shap_signed = [np.concatenate([ch[f"signed_{i}"] for ch in chunks]) for i in range(n_features)]
        if all("group_0" in ch for ch in chunks):
            shap_group = [np.concatenate([ch[f"group_{i}"] for ch in chunks]) for i in range(n_features)]
            shap_group_valid = [np.concatenate([ch[f"group_valid_{i}"] for ch in chunks])
                                for i in range(n_features)]
        else:
            print("[SHAP merge] WARNING: chunk(s) written before the feature-level SHAP "
                  "existed; re-run the shap stage to recompute them.")
            shap_group = shap_group_valid = None
        X_explain = [x[explain_idx] for x in self.test_inputs]

        # The model predicts STANDARDIZED t2m, so the checkpointed attributions
        # are in standardized units. Denormalization is linear, and SHAP values
        # scale with the output, so one factor puts every attribution -- and
        # every sum or mean of them -- in K.
        if scaler_high is None:
            to_k, unit = 1.0, "standardized t2m"
            print("[SHAP merge] no target scaler: attributions left in standardized units.")
        else:
            s = float(np.ravel(scaler_high.scale_)[0])
            # StandardScaler: y = z * scale_ + mean_; MinMaxScaler: y = (z - min_) / scale_
            to_k = 1.0 / s if hasattr(scaler_high, "data_min_") else s
            unit = "K"
            print(f"[SHAP merge] attributions converted to K: x {to_k:.6f} K per standardized unit")
        shap_mag = [m * to_k for m in shap_mag]
        shap_signed = [m * to_k for m in shap_signed]
        if shap_group is not None:
            shap_group = [m * to_k for m in shap_group]
            shap_group_valid = [m * to_k for m in shap_group_valid]

        importances, shap_per_feature, importances_valid, importances_sum_abs = summarize_shap(
            shap_mag, shap_signed, X_explain, self.feature_names, [tuple(self.plan["output_hw"])],
            shap_group=shap_group, shap_group_valid=shap_group_valid)

        n_out = int(self.idx["output_pixel_idx"].size)
        if cfg["use_mc"]:
            shap_label = (f"MC-Dropout mean, {cfg['shap_mc_passes_per_draw']} pass(es) per draw, "
                          f"{n_out} output px")
        else:
            shap_label = f"deterministic model, {n_out} output px"

        # Units: feature-level |SHAP| per sample (in `unit`): the input's
        # signed attributions summed over its pixels and channels per output
        # pixel, |.|, averaged over the explained output pixels and samples.
        # Comparable across inputs on different grids; not comparable to the
        # PFI numbers (which are in standardized MSE units).
        print(f"\nSHAP Feature Importances ({shap_label}; feature-level |SHAP| per sample, {unit}):")
        print("=" * 50)
        for feature, importance in sorted(importances.items(), key=lambda x: x[1], reverse=True):
            print(f"{feature:25s}: {importance:.6f}  (valid data pixels only: "
                  f"{importances_valid[feature]:.6f})")

        # Compute normalized importances and percentages
        total_importance = sum(importances.values())
        print("\nNormalized Feature Importances (%):")
        print("=" * 50)
        for feature, importance in sorted(importances.items(), key=lambda x: x[1], reverse=True):
            percentage = (importance / total_importance) * 100
            print(f"{feature:25s}: {percentage:6.2f}%")

        print(f"\nTotal Importance: {total_importance:.6f}")

        _write_json(os.path.join(self.work_dir, "shap_importances.json"), {
            "model_label": shap_label, "unit": unit, "per_standardized_unit": to_k,
            "importance": importances,
            "percent": {k: 100 * v / total_importance for k, v in importances.items()},
            "importance_valid_data_only": importances_valid,
            "feature_level": shap_group is not None,
            "importance_sum_abs_per_pixel": importances_sum_abs,
            "n_explained": int(explain_idx.size), "n_output_pixels": n_out,
        })

        # Global importance bar chart
        plot_shap_importance(importances, os.path.join(plot_dir, 'shap_importance.png'),
                             model_label=shap_label, unit=unit)

        # Spatial maps — this is the key advantage over PFI! Mean over the
        # explained samples, on one colour scale shared by all inputs.
        plot_shap_spatial(shap_per_feature,
                          save_path=os.path.join(plot_dir, 'shap_spatial.png'),
                          lats=lats, lons=lons, unit=unit)
        try:
            shap_library_plots(shap_signed, X_explain, self.feature_names,
                               max_display=30, show=False, save_prefix='figs/shap')
        except Exception as _e:
            print(f"  WARNING: shap_library_plots failed (non-fatal, importances kept): {_e}")
        return []


def feature_importance(X_test_high_target, model, test_inputs, feature_names, plot_dir=".",
                       work_dir=None, test_times=None, scaler_high=None,
                       reference_mc_mean=None, lats=None, lons=None,
                       run_pfi=True, run_shap=True, **settings):
    """
    PFI + SHAP in one process, resumable from the checkpoints in work_dir.

    Parameters
    ----------
    X_test_high_target : (N, H, W, 2) target, data + validity mask channels
    test_inputs        : model inputs, same sample order
    work_dir           : checkpoint directory (default <plot_dir>/feature_importance)
    test_times         : (N,) datetimes, for the month x hour stratified PFI subset
    scaler_high        : target scaler, only needed for the Step-8 cross-check
    reference_mc_mean  : Step-8 MC mean in K, (N, H, W), same sample order
    lats, lons         : 1-D output-grid coordinates, for the spatial SHAP maps
    **settings         : overrides of FI_DEFAULTS; must match an existing plan
    """
    work_dir = work_dir or os.path.join(plot_dir, "feature_importance")

    # Extract the spatial mask from your test data
    spatial_mask = (X_test_high_target[..., 1] == 1.0)  # Shape: (time, lat, lon)
    print(f"Spatial mask: {np.sum(spatial_mask):,} valid pixels out of {spatial_mask.size:,}")

    plan, idx = get_plan(work_dir, X_test_high_target, feature_names,
                         [tuple(x.shape[1:]) for x in test_inputs],
                         test_times=test_times, settings=settings, create=True,
                         coverage=sample_coverage(test_inputs, feature_names))
    runner = FeatureImportanceRunner(model, test_inputs, X_test_high_target, plan, idx, work_dir)

    if run_pfi:
        runner.run_pfi_baseline()
        for i in range(len(feature_names)):
            runner.run_pfi_feature(i)
    if run_shap:
        if _SHAP_AVAILABLE:
            for c in range(int(plan["config"]["n_shap_chunks"])):
                runner.run_shap_chunk(c)
        else:
            print("\n[SHAP] skipped — shap not installed.")

    runner.merge(plot_dir, scaler_high=scaler_high, reference_mc_mean=reference_mc_mean,
                 lats=lats, lons=lons, test_times=test_times)
    return
