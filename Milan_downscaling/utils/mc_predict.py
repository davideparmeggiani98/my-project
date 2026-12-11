"""
MC-Dropout helpers for feature importance (PFI and SHAP on the MC mean).

Three things make "run the model with dropout on" subtle on this stack
(TF 2.17 / Keras 3):

1. Common random numbers (PFI). PFI scores a DIFFERENCE between the error of
   the MC mean on permuted and on unpermuted inputs. If both MC means are
   built from the same dropout masks, the MC sampling noise largely cancels
   in that difference. Keras 3 dropout layers draw from per-layer
   SeedGenerator state variables, which tf.random.set_seed() does NOT reset,
   so the generators' states are set explicitly and rewound before every MC
   evaluation.

2. Common random numbers ACROSS PROCESSES. The PFI baseline and the permuted
   runs may be computed in different SLURM jobs, each loading the .keras file
   afresh. A SeedGenerator built with seed=None (every dropout layer here)
   takes its initial state from Python's `random` module, so without
   intervention each process starts from a different dropout RNG state.
   seed_dropout_generators() sets every state from a fixed seed, so all
   processes draw the same masks.

3. Forcing dropout on under an explicit training=False (SHAP). For TF >= 2.16
   shap's GradientExplainer calls the explained model as
   model(x, training=False), and a Keras 3 Functional model pushes an explicit
   outer `training` value into every layer whose call() accepts one --
   overriding a training=True baked in when the graph was built. A naive
   wrapper would therefore explain the deterministic model while claiming to
   explain the MC mean. MCDropoutMean.call() deliberately has NO `training`
   argument, so nothing can be injected, and it calls the wrapped model with
   training=True itself.
"""
import time

import numpy as np
import tensorflow as tf


# Largest max |float16 - float32| difference between deterministic
# predictions, in normalized target units (1 unit ~ 10 K, so ~0.05 K), that is
# accepted before the mixed-precision clone is rejected in favour of float32.
MIXED_PRECISION_MAX_ABS_DIFF = 5e-3


def _to_numpy(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def has_gpu():
    return bool(tf.config.list_logical_devices("GPU"))


def _seed_generators(model):
    """All Keras 3 SeedGenerators reachable from `model`, deduplicated."""
    try:
        layers = list(model._flatten_layers(include_self=True, recursive=True))
    except Exception:
        layers = [model] + list(getattr(model, "layers", []))

    found, seen = [], set()
    for layer in layers:
        candidates = list(getattr(layer, "_seed_generators", None) or [])
        own = getattr(layer, "seed_generator", None)
        if own is not None:
            candidates.append(own)
        for gen in candidates:
            if id(gen) not in seen and hasattr(gen, "state"):
                seen.add(id(gen))
                found.append(gen)
    return found


def seed_dropout_generators(model, seed):
    """
    Set every dropout SeedGenerator reachable from `model` to a state that
    depends only on `seed` (and the layer's position in the graph), and return
    how many generators were set.

    Generator k gets state [seed * 1000 + k, 0]. Keras advances only the second
    element on each draw, so distinct first elements keep the layers' random
    streams from overlapping.
    """
    tf.random.set_seed(int(seed))
    generators = _seed_generators(model)
    for k, gen in enumerate(generators):
        new_state = np.zeros_like(_to_numpy(gen.state))
        new_state.reshape(-1)[0] = (int(seed) * 1000 + k) % (2 ** 31)
        gen.state.assign(new_state)
    return len(generators)


def clone_with_dtype_policy(model, policy):
    """Functional clone of `model` whose layers compute in `policy`, same weights."""
    import keras

    def _clone(layer):
        config = layer.get_config()
        # Plain ops in the graph (the RCAB's sigmoid and multiply) are not
        # Layers, take no dtype and compute in their inputs' dtype.
        if isinstance(layer, keras.layers.Layer):
            config["dtype"] = policy
        return layer.__class__.from_config(config)

    clone = keras.models.clone_model(model, clone_function=_clone)
    clone.set_weights(model.get_weights())
    return clone


def build_inference_model(model, precision, X_check):
    """
    Model to run the PFI MC passes with, and the precision it computes in.

    precision : 'float32', 'mixed_float16', or 'auto' (mixed_float16 when a
                GPU is visible; float32 on CPU, where float16 kernels are not
                faster).

    A float16 clone is only used if its deterministic predictions on X_check
    agree with the float32 model to within MIXED_PRECISION_MAX_ABS_DIFF;
    otherwise -- or if cloning fails -- the float32 model is returned.
    """
    if precision == "auto":
        precision = "mixed_float16" if has_gpu() else "float32"
    if precision == "float32":
        return model, "float32"
    if precision != "mixed_float16":
        raise ValueError(f"precision must be 'auto', 'float32' or 'mixed_float16', got {precision!r}")

    try:
        clone = clone_with_dtype_policy(model, "mixed_float16")
        ref = _to_numpy(model(X_check, training=False)).astype(np.float64)
        got = _to_numpy(clone(X_check, training=False)).astype(np.float64)
        diff = float(np.max(np.abs(ref - got)))
    except Exception as e:
        print(f"  [precision] mixed_float16 clone failed ({type(e).__name__}: "
              f"{str(e)[:300]}); using float32.")
        return model, "float32"

    if not np.isfinite(diff) or diff > MIXED_PRECISION_MAX_ABS_DIFF:
        print(f"  [precision] mixed_float16 deviates from float32 by max |diff| = "
              f"{diff:.3g} (> {MIXED_PRECISION_MAX_ABS_DIFF:g}); using float32.")
        return model, "float32"
    print(f"  [precision] using mixed_float16 (max |diff| vs float32 = {diff:.3g} "
          f"normalized units on {X_check[0].shape[0]} samples).")
    return clone, "mixed_float16"


class MCMeanPredictor:
    """
    Callable returning the MC-Dropout predictive mean over T passes, in the
    model's (normalized) output space, as float32 (N, H, W, C).

    Same estimator as the pipeline's Step-8 MC mean (the average of T forward
    passes with dropout on), computed faster:
      * the forward pass is a tf.function, XLA-compiled when jit_compile is on,
        instead of an eager model call per batch;
      * the running sum per sample stays on the device, with one transfer per
        batch rather than one per pass;
      * passes_per_call > 1 runs several dropout passes in one call by tiling
        the batch;
      * the last batch is padded to full size, so the compiled function always
        sees the same input shape.
    Denormalization is affine, so averaging in normalized space and converting
    afterwards gives the same mean as averaging in Kelvin.

    Every call rewinds the dropout RNG to the same starting state, and the
    batch layout depends only on (N, batch_size, passes_per_call), so two calls
    on inputs with the same number of samples use identical dropout masks per
    sample index (common random numbers). The model has no BatchNorm, so
    neither padding nor batch composition can change a prediction.

    batch_size counts samples x passes per forward call.
    """

    def __init__(self, model, T, batch_size=512, passes_per_call=1, seed=1234,
                 jit_compile="auto", precision="float32", verbose_prefix="PFI"):
        if int(T) < 1:
            raise ValueError(f"MCMeanPredictor: T must be >= 1, got {T}.")
        self.model = model
        self.T = int(T)
        self.passes_per_call = max(1, min(int(passes_per_call), self.T))
        self.samples_per_call = max(1, int(batch_size) // self.passes_per_call)
        self.seed = int(seed)
        self.precision = precision
        self.verbose_prefix = verbose_prefix
        self.jit_compile = has_gpu() if jit_compile == "auto" else bool(jit_compile)
        self.common_random_numbers = None

        full, rest = divmod(self.T, self.passes_per_call)
        self._groups = [self.passes_per_call] * full + ([rest] if rest else [])
        self._step = self._make_step(self.jit_compile)
        self._compiled = False

        if seed_dropout_generators(model, self.seed) == 0:
            print(f"  [{verbose_prefix}] WARNING: no Keras 3 SeedGenerators found; dropout "
                  "masks rely on tf.random.set_seed alone and may differ between processes.")
        self._generators = _seed_generators(model)
        self._states = [_to_numpy(g.state).copy() for g in self._generators]

    def info(self):
        """Everything that decides which dropout masks a call draws."""
        return {
            "estimator": "mc_mean",
            "T": self.T,
            "device": "GPU" if has_gpu() else "CPU",
            "jit_compile": bool(self.jit_compile),
            "precision": self.precision,
            "samples_per_call": self.samples_per_call,
            "passes_per_call": self.passes_per_call,
            "seed": self.seed,
            "common_random_numbers": self.common_random_numbers,
        }

    def _make_step(self, jit_compile):
        model = self.model

        def step(xs, n_passes):
            # n_passes is a Python int: one trace per distinct value (at most two).
            if n_passes > 1:
                xs = [tf.tile(x, [n_passes] + [1] * (x.shape.rank - 1)) for x in xs]
            out = tf.cast(model(xs, training=True), tf.float64)
            if n_passes > 1:
                # tf.tile stacks whole copies of the batch, so axis 0 of the
                # reshape is the pass index.
                out = tf.reshape(out, [n_passes, -1] + out.shape[1:].as_list())
                out = tf.reduce_sum(out, axis=0)
            return out

        return tf.function(step, jit_compile=jit_compile)

    def _batches(self, X):
        """Yield (input tensors padded to samples_per_call, number of real samples)."""
        n = int(X[0].shape[0])
        spc = self.samples_per_call
        for start in range(0, n, spc):
            stop = min(start + spc, n)
            parts = []
            for x in X:
                xb = x[start:stop]
                if stop - start < spc:
                    pad = np.repeat(xb[-1:], spc - (stop - start), axis=0)
                    xb = np.concatenate([xb, pad], axis=0)
                parts.append(tf.convert_to_tensor(xb))
            yield parts, stop - start

    def _ensure_compiled(self, xb):
        """Trace/compile the step once; fall back to no XLA if compilation fails."""
        if self._compiled:
            return
        t0 = time.time()
        try:
            for g in sorted(set(self._groups)):
                self._step(xb, g)
        except Exception as e:
            if not self.jit_compile:
                raise
            print(f"  [{self.verbose_prefix}] XLA compilation failed ({type(e).__name__}: "
                  f"{str(e)[:300]}); falling back to tf.function without jit_compile.")
            self.jit_compile = False
            self._step = self._make_step(False)
            for g in sorted(set(self._groups)):
                self._step(xb, g)
        self._compiled = True
        print(f"  [{self.verbose_prefix}] MC step ready (jit_compile={self.jit_compile}, "
              f"precision={self.precision}, {self.samples_per_call} samples x "
              f"{self.passes_per_call} pass(es) per call) in {time.time() - t0:.1f}s")

    def rewind(self):
        """Reset the dropout RNG to the state set at construction."""
        tf.random.set_seed(self.seed)
        for gen, state in zip(self._generators, self._states):
            gen.state.assign(state)

    def __call__(self, X):
        t0 = time.time()
        out = []
        for b, (xb, n_real) in enumerate(self._batches(X)):
            if b == 0:
                self._ensure_compiled(xb)  # compiling runs the step, drawing masks...
                self.rewind()              # ...so rewind only afterwards
            acc = None
            for g in self._groups:
                s = self._step(xb, g)
                acc = s if acc is None else acc + s
            out.append((acc / self.T).numpy()[:n_real].astype(np.float32))
        print(f"  [{self.verbose_prefix}] MC mean over T={self.T} passes, "
              f"{X[0].shape[0]} samples, in {time.time() - t0:.1f}s")
        return np.concatenate(out, axis=0)

    def check_common_random_numbers(self, X):
        """
        Check on the first batch that (a) dropout is really active and
        (b) rewinding reproduces identical masks, using the same compiled step
        as the real evaluations.

        Returns True if common random numbers are in effect. Raises if dropout
        is inactive, because the "MC mean" would then silently be the
        deterministic prediction.
        """
        xb, _ = next(self._batches([x[:self.samples_per_call] for x in X]))
        self._ensure_compiled(xb)
        g = self._groups[0]

        deterministic = _to_numpy(self.model(xb, training=False)).astype(np.float64)
        self.rewind()
        first = self._step(xb, g).numpy() / g
        self.rewind()
        second = self._step(xb, g).numpy() / g
        self.rewind()

        # Tolerances, not exact equality: XLA and eager kernels differ in the
        # last float32 digits, while 15% spatial dropout moves outputs by ~0.1.
        if np.max(np.abs(first - deterministic)) < 1e-3:
            raise RuntimeError(
                "MCMeanPredictor: the dropout-active step returned the deterministic "
                "prediction -- dropout is not active, so an 'MC mean' would just be "
                "the deterministic model."
            )
        self.common_random_numbers = bool(np.max(np.abs(first - second)) <= 1e-6)
        return self.common_random_numbers


class DeterministicPredictor:
    """The deterministic model (dropout off), with the MCMeanPredictor interface."""

    def __init__(self, model, batch_size=512):
        self.model = model
        self.batch_size = int(batch_size)

    def info(self):
        return {"estimator": "deterministic", "device": "GPU" if has_gpu() else "CPU",
                "batch_size": self.batch_size}

    def __call__(self, X):
        return self.model.predict(X, batch_size=self.batch_size, verbose=0)


class MCDropoutMean(tf.keras.layers.Layer):
    """
    Average of `n_passes` dropout-active forward passes of `base`, for use
    inside a gradient explainer.

    call() intentionally takes no `training` argument (see the module
    docstring): that is what stops an outer model(x, training=False) from
    switching the wrapped model's dropout off.
    """

    def __init__(self, base, n_passes=1, **kwargs):
        super().__init__(**kwargs)
        if int(n_passes) < 1:
            raise ValueError(f"MCDropoutMean: n_passes must be >= 1, got {n_passes}.")
        self.base = base
        self.n_passes = int(n_passes)
        self._out_tail = tuple(int(d) for d in base.output_shape[1:])

    def build(self, input_shape):
        self.built = True

    def call(self, inputs):
        n = self.n_passes
        if n == 1:
            return self.base(inputs, training=True)
        # tf.repeat keeps copies of a sample adjacent ([x0, x0, ..., x1, x1,
        # ...]), so the reshape below groups exactly the n passes of each one.
        tiled = [tf.repeat(x, n, axis=0) for x in inputs]
        out = self.base(tiled, training=True)
        out = tf.reshape(out, (-1, n) + self._out_tail)
        return tf.reduce_mean(out, axis=1)

    def compute_output_shape(self, input_shape):
        first = input_shape[0] if isinstance(input_shape[0], (list, tuple)) else input_shape
        return (first[0],) + self._out_tail


class GatherOutputs(tf.keras.layers.Layer):
    """Keep only the given columns of a flattened (batch, H*W*C) output."""

    def __init__(self, indices, **kwargs):
        super().__init__(**kwargs)
        self._indices = tuple(int(i) for i in indices)

    def call(self, x):
        return tf.gather(x, tf.constant(self._indices, dtype=tf.int32), axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], len(self._indices))

    def get_config(self):
        return {**super().get_config(), "indices": list(self._indices)}


def build_mc_explainer_model(model, n_passes=1, output_idx=None):
    """
    Functional model: inputs -> MC-Dropout mean of `model` -> flattened vector
    (optionally only the columns in `output_idx`).

    Ends in a layer with a static width because shap reads the output from
    model.layers[-1].output and needs its size to enumerate outputs.
    """
    inputs = [
        tf.keras.Input(shape=tuple(t.shape[1:]), dtype=t.dtype,
                       name=f"mc_explain_input_{k}")
        for k, t in enumerate(model.inputs)
    ]
    mean = MCDropoutMean(model, n_passes=n_passes, name="mc_dropout_mean")(inputs)
    out = tf.keras.layers.Reshape((-1,), name="mc_mean_flat")(mean)
    if output_idx is not None:
        out = GatherOutputs(output_idx, name="sampled_output_pixels")(out)
    return tf.keras.Model(inputs, out, name="mc_mean_explainer")


def assert_dropout_active(explainer_model, X, n=4):
    """
    Call the wrapper exactly as shap does -- model(x, training=False) -- twice
    and require different outputs. Returns the max absolute difference.
    """
    subset = [x[:n] for x in X]
    first = _to_numpy(explainer_model(subset, training=False))
    second = _to_numpy(explainer_model(subset, training=False))
    if np.array_equal(first, second):
        raise RuntimeError(
            "MC SHAP wrapper returned identical outputs on two calls with "
            "training=False: dropout is OFF, so SHAP would explain the "
            "deterministic model rather than the MC mean."
        )
    return float(np.max(np.abs(first - second)))
