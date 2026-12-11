"""Live behavioral decision variable (DV) for closed-loop probe trials.

The model predicts P(left choice) every step from the current agent pose (the
action sent to Unity: unity x, unity z, heading in degrees; Unity echoes it in
``state[0:3]``). This is the exact signal the offline ``base_analysis.DataFrame``
is built from, so the features here reproduce the offline ones:

* unity (x, z) -> physical (x, y) with the same mapping as
  ``dj_pipeline/vr4mice/analysis/analysis.py::create_data_frame``;
* velocity from the timepoint ``velocity_window_s`` back; while the trial is
  younger than that, from the trial's first sample, as soon as it is at least
  ``MIN_VELOCITY_SPAN_S`` (one 20 ms resampled bin offline) back;
* heading encoded as sin/cos (robust to the 0/360 wrap).

The task converts P(left) into P(target) = probability of choosing the current
target side, which is what the probe thresholds apply to.

The model is a logistic regression trained offline by
``dj_pipeline/vr4mice/live_dv/model.py`` and exported as ``.npz``; only numpy
is needed here.

``.npz`` format (written by ``export_live_dv_model``):
    coef (n_features,), intercept (), scaler_mean (n_features,),
    scaler_scale (n_features,), feature_names (n_features,) str,
    unity_arena_size (4,), physical_arena_size (), velocity_window_s ();
    any extra keys are kept as metadata.
"""

import collections
import pathlib
from typing import Dict, Optional, Sequence, Union

import numpy as np

FEATURE_NAMES = (
    "x",
    "y",
    "velocity_x",
    "velocity_y",
    "head_dir_sin",
    "head_dir_cos",
)

MIN_VELOCITY_SPAN_S = 0.02  # offline resampling period

_REQUIRED_KEYS = (
    "coef",
    "intercept",
    "scaler_mean",
    "scaler_scale",
    "feature_names",
    "unity_arena_size",
    "physical_arena_size",
    "velocity_window_s",
)


def unity_to_physical(
    x_unity: float,
    z_unity: float,
    unity_arena_size: Sequence[float],
    physical_arena_size: float = 27.0,
):
    """Map unity (x, z) to physical (x, y), mirroring ``create_data_frame``."""
    x_half = abs(unity_arena_size[0])
    x = np.interp(
        x_unity, [-x_half, x_half], [-physical_arena_size, physical_arena_size]
    )
    y = np.interp(
        z_unity,
        [unity_arena_size[2], unity_arena_size[3]],
        [-physical_arena_size, physical_arena_size],
    )
    return float(x), float(y)


class LiveDVModel:
    """Streaming logistic-regression DV evaluated on the Unity agent pose."""

    def __init__(
        self,
        coef: Sequence[float],
        intercept: float,
        scaler_mean: Sequence[float],
        scaler_scale: Sequence[float],
        feature_names: Sequence[str] = FEATURE_NAMES,
        unity_arena_size: Sequence[float] = (-9, 9, -10, -2),
        physical_arena_size: float = 27.0,
        velocity_window_s: float = 0.02,
        metadata: Optional[Dict] = None,
    ):
        self.feature_names = tuple(str(f) for f in feature_names)
        unknown = set(self.feature_names) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unsupported DV features: {sorted(unknown)}")
        n = len(self.feature_names)
        self.coef = np.asarray(coef, dtype=float).reshape(-1)
        self.scaler_mean = np.asarray(scaler_mean, dtype=float).reshape(-1)
        self.scaler_scale = np.asarray(scaler_scale, dtype=float).reshape(-1)
        for name, arr in [
            ("coef", self.coef),
            ("scaler_mean", self.scaler_mean),
            ("scaler_scale", self.scaler_scale),
        ]:
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
        self.intercept = float(np.asarray(intercept).reshape(-1)[0])
        self.unity_arena_size = np.asarray(unity_arena_size, dtype=float)
        self.physical_arena_size = float(physical_arena_size)
        self.velocity_window_s = float(velocity_window_s)
        self.metadata = metadata or {}
        self._history = collections.deque(maxlen=256)  # (t, x, y)

    # ------------------------------------------------------------------ I/O
    @classmethod
    def load(cls, path: Union[str, pathlib.Path]) -> "LiveDVModel":
        path = pathlib.Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"DV model file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in _REQUIRED_KEYS if k not in data.files]
            if missing:
                raise KeyError(f"DV model {path} is missing keys: {missing}")
            kwargs = {k: data[k] for k in _REQUIRED_KEYS}
            metadata = {k: data[k] for k in data.files if k not in _REQUIRED_KEYS}
        kwargs["feature_names"] = [str(f) for f in kwargs["feature_names"]]
        for k in ("physical_arena_size", "velocity_window_s"):
            kwargs[k] = float(kwargs[k])
        return cls(**kwargs, metadata=metadata)

    # ------------------------------------------------------------ streaming
    def reset(self):
        """Clear history; call at every trial start (velocity stays within trial)."""
        self._history.clear()

    def _velocity(self):
        t_now, x_now, y_now = self._history[-1]
        target = t_now - self.velocity_window_s + 1e-9  # float tolerance
        ref = None
        for sample in reversed(self._history):
            if sample[0] <= target:
                ref = sample
                break
        if ref is None:  # trial younger than the window: from its first sample
            ref = self._history[0]
            if ref[0] > t_now - MIN_VELOCITY_SPAN_S + 1e-9:
                return None  # no previous timepoint yet
        dt = t_now - ref[0]
        return (x_now - ref[1]) / dt, (y_now - ref[2]) / dt

    def features(self, x: float, y: float, vx: float, vy: float, heading_deg: float):
        """Feature vector (in ``self.feature_names`` order) from physical pose."""
        rad = np.deg2rad(heading_deg)
        values = {
            "x": x,
            "y": y,
            "velocity_x": vx,
            "velocity_y": vy,
            "head_dir_sin": np.sin(rad),
            "head_dir_cos": np.cos(rad),
        }
        return np.array([values[f] for f in self.feature_names], dtype=float)

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        """P(left) for one feature vector or a (n, n_features) array."""
        z = (np.asarray(feats, dtype=float) - self.scaler_mean) / self.scaler_scale
        logit = z @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-logit))

    def update(
        self, t: float, x_unity: float, z_unity: float, heading_deg: float
    ) -> float:
        """Add the current pose sample; return P(left), or NaN if not available.

        NaN is returned until a previous timepoint of the trial at least
        ``MIN_VELOCITY_SPAN_S`` back exists for the velocity.
        """
        x, y = unity_to_physical(
            x_unity, z_unity, self.unity_arena_size, self.physical_arena_size
        )
        self._history.append((float(t), x, y))
        vel = self._velocity()
        if vel is None:
            return float("nan")
        feats = self.features(x, y, vel[0], vel[1], heading_deg)
        return float(self.predict_proba(feats))


def proba_target(p_left: float, object_on_left: float) -> float:
    """P(choosing the current target side) from P(left)."""
    return p_left if object_on_left == 1.0 else 1.0 - p_left
