"""Train and export the live decision-variable (DV) model for probe trials.

The rig task (``mouse_task/task_active_sensing.py``, probe variants in
``mouse_task/configs/tasks/*_probe.yaml``) predicts P(left choice) every step,
converts it to P(target) (probability of choosing the current target side) and
fires a probe (switch / unveil) when P(target) reaches a threshold. This module
trains that model offline on previous sessions and exports it as an ``.npz``
that ``mouse_task/live_dv.py::LiveDVModel`` loads with numpy only.

Feature parity with the rig is the main constraint:

* the source is ``base_analysis.DataFrame`` (Unity ``state`` x/z/heading mapped
  to physical +/-27 coordinates, resampled at 20 ms), i.e. the same signal the
  rig uses live (the current pose sent to Unity);
* features are the current x, y, sin/cos heading and the velocity from the
  previous timepoint (causal backward difference over ``velocity_window_s``,
  instead of the stored centered ``np.gradient``);
* all in-trial samples are used (``iti == 0``: trial onset to report, including
  the start box); ``trial_length`` (trial progress) is not used since it is
  unknown live. Results are aligned on ``y``;
* by default the model is fit on J-shaped trials only (``trial_shapes``, same
  rule as ``analysis.get_jshaped_trials``) and evaluated on all held-out trials,
  since whether a trial will be J-shaped is not known live.

It knows nothing about probes: the probe thresholds, the trigger gate and the
evaluation are in ``evaluation.py``. Run everything (fetch or load data, train,
export, evaluation and report) with ``python -m vr4mice.live_dv.train``.
"""

import logging
import pathlib
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import sklearn.linear_model
import sklearn.model_selection
import sklearn.preprocessing

logger = logging.getLogger(__name__)

# Must match mouse_task/live_dv.py::FEATURE_NAMES
FEATURE_NAMES = (
    "x",
    "y",
    "velocity_x",
    "velocity_y",
    "head_dir_sin",
    "head_dir_cos",
)

# Paper data: contrast task (white and black target, i.e. normal and inverted
# probe tasks), dual and multi occluder stages, included sessions of the
# behavioral cohort (decision.ExperimentMember / InclusionStatus, vr4mice.Batch).
PAPER_SETS = ("contrast_white_target", "contrast_black_target")
PAPER_STAGES = ("dual_occlusion", "multi_occlusion")
PAPER_BATCH = "batch1"
DEFAULT_UNITY_ARENA_SIZE = (-9.0, 9.0, -10.0, -2.0)
PHYSICAL_ARENA_SIZE = 27.0
RESAMPLING_PERIOD_S = 0.02
DEFAULT_VELOCITY_WINDOW_S = 0.06  # 3 samples back: averages live DLC jitter
# J-shaped trials (analysis.get_jshaped_trials defaults)
JSHAPED_MAX_DURATION_S = 5.0
JSHAPED_MAX_TORTUOSITY = 5.0

DATAFRAME_COLUMNS = [
    "dataset",
    "trial",
    "x",
    "y",
    "head_dir",
    "iti",
    "time_elapsed",
    "object_on_left",
    "trial_left_choice",
]
# Fetched too, used only to split the evaluation (not a model feature)
OPTIONAL_COLUMNS = ["aperture"]


# ----------------------------------------------------------------- features


def build_dv_features(
    df: pd.DataFrame,
    velocity_window_s: float = DEFAULT_VELOCITY_WINDOW_S,
    resampling_period_s: float = RESAMPLING_PERIOD_S,
) -> pd.DataFrame:
    """Build causal, rig-compatible DV features from ``base_analysis.DataFrame`` rows.

    Args:
        df: Per-step DataFrame rows (one or several sessions) with at least
            ``DATAFRAME_COLUMNS``.
        velocity_window_s: Backward-difference span for velocity; shorter
            (back to the trial's first sample) during the first
            ``velocity_window_s`` of the trial.
        resampling_period_s: Sampling period of ``df`` (20 ms in the pipeline).

    Returns:
        One row per in-trial sample with ``dataset``, ``trial``,
        ``time_elapsed``, ``trial_onset``, ``trial_left_choice``, ``object_on_left`` (target side
        at trial onset), ``FEATURE_NAMES`` and ``aperture`` if ``df`` has it.
    """
    missing = [c for c in DATAFRAME_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing columns: {missing}")
    lag = max(1, int(round(velocity_window_s / resampling_period_s)))

    extra = [c for c in OPTIONAL_COLUMNS if c in df.columns]
    out = df[DATAFRAME_COLUMNS + extra].copy()
    out = out.sort_values(["dataset", "trial", "time_elapsed"]).reset_index(drop=True)
    out = out[out["iti"] == 0]
    grouped = out.groupby(["dataset", "trial"], sort=False)

    # Reference sample ``lag`` back, or the trial's first sample while the
    # trial is younger than the window (as on the rig): the DV exists from the
    # second sample of the trial (20 ms) whatever the window.
    k = grouped.cumcount().to_numpy()
    ref = np.arange(len(out)) - np.minimum(k, lag)
    t, x, y = (out[c].to_numpy(dtype=float) for c in ("time_elapsed", "x", "y"))
    dt = t - t[ref]
    dt[k == 0] = np.nan  # first sample: no previous timepoint
    vx = pd.Series((x - x[ref]) / dt, index=out.index)
    vy = pd.Series((y - y[ref]) / dt, index=out.index)
    rad = np.deg2rad(out["head_dir"].astype(float))

    feats = pd.DataFrame(
        {
            "dataset": out["dataset"].values,
            "trial": out["trial"].values,
            "time_elapsed": out["time_elapsed"].values,
            # first in-trial sample, before samples without velocity are dropped
            "trial_onset": grouped["time_elapsed"].transform("first").values,
            "trial_left_choice": out["trial_left_choice"].astype(int).values,
            "object_on_left": grouped["object_on_left"].transform("first").values,
            "x": out["x"].values,
            "y": out["y"].values,
            "velocity_x": vx.values,
            "velocity_y": vy.values,
            "head_dir_sin": np.sin(rad).values,
            "head_dir_cos": np.cos(rad).values,
        }
    )
    if "aperture" in extra:  # trial's slit size, rounded as in the pipeline
        feats["aperture"] = (
            grouped["aperture"].transform("first").astype(float).round(2).values
        )
    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats.dropna(subset=list(FEATURE_NAMES)).reset_index(drop=True)


def trial_shapes(
    df: pd.DataFrame,
    max_duration_s: float = JSHAPED_MAX_DURATION_S,
    max_tortuosity: float = JSHAPED_MAX_TORTUOSITY,
) -> pd.DataFrame:
    """Per-trial duration, tortuosity and J-shaped flag.

    Same computation as ``analysis.create_data_frame`` (``trial_duration``,
    ``trial_tortuosity``) and ``analysis.get_jshaped_trials`` (J-shaped if
    duration <= 5 s and tortuosity <= 5; the others are "wandering").

    Args:
        df: Per-step DataFrame rows with ``DATAFRAME_COLUMNS``.

    Returns:
        One row per trial: ``dataset``, ``trial``, ``trial_duration``,
        ``trial_tortuosity``, ``is_j_shaped``.
    """
    d = df[["dataset", "trial", "x", "y", "iti", "time_elapsed"]]
    d = d.sort_values(["dataset", "time_elapsed"]).reset_index(drop=True)
    session = d.groupby("dataset")
    # like create_data_frame: step lengths over the whole session
    d = d.assign(distance=np.hypot(session["x"].diff(), session["y"].diff()))
    in_trial = d[d["iti"] == 0].groupby(["dataset", "trial"])
    out = in_trial.agg(
        t_first=("time_elapsed", "first"),
        t_last=("time_elapsed", "last"),
        path=("distance", "sum"),
        end_x=("x", "last"),
        end_y=("y", "last"),
    ).join(
        d.groupby(["dataset", "trial"]).agg(
            init_x=("x", "first"), init_y=("y", "first")
        )
    )
    out["trial_duration"] = out["t_last"] - out["t_first"]
    out["trial_tortuosity"] = out["path"] / np.hypot(
        out["init_x"] - out["end_x"], out["init_y"] - out["end_y"]
    )
    out["is_j_shaped"] = (out["trial_duration"] <= max_duration_s) & (
        out["trial_tortuosity"] <= max_tortuosity
    )
    return out.reset_index()[
        ["dataset", "trial", "trial_duration", "trial_tortuosity", "is_j_shaped"]
    ]


def add_trial_shapes(feats: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_j_shaped`` (from ``trial_shapes``) to the feature rows."""
    out = feats.merge(
        shapes[["dataset", "trial", "is_j_shaped"]], on=["dataset", "trial"], how="left"
    )
    out["is_j_shaped"] = out["is_j_shaped"].fillna(False).astype(bool)
    return out


def _train_mask(feats: pd.DataFrame, jshaped_only: bool) -> np.ndarray:
    if not jshaped_only:
        return np.ones(len(feats), dtype=bool)
    if "is_j_shaped" not in feats:
        raise KeyError("jshaped_only needs is_j_shaped (see add_trial_shapes)")
    return feats["is_j_shaped"].to_numpy(dtype=bool)


# ----------------------------------------------------------------- training
def _fit(X: np.ndarray, y: np.ndarray, max_iter: int, random_state: Optional[int]):
    scaler = sklearn.preprocessing.StandardScaler().fit(X)
    clf = sklearn.linear_model.LogisticRegression(
        max_iter=max_iter, random_state=random_state
    ).fit(scaler.transform(X), y)
    return scaler, clf


def cross_validate(
    feats: pd.DataFrame,
    jshaped_only: bool = False,
    max_iter: int = 1000,
    random_state: Optional[int] = 0,
):
    """Leave-one-session-out CV, as ``regression.predict_decision(per_session=True)``.

    Args:
        feats: Output of ``build_dv_features`` (plus ``is_j_shaped`` if
            ``jshaped_only``).
        jshaped_only: Fit each fold on the J-shaped trials of the training
            sessions only. The held-out session is always predicted on all its
            trials, as live.

    Returns:
        The features with ``proba_left``, ``accuracy`` and ``proba_target``
        columns, the per-fold coefficients (``[intercept, *coef]`` rows) and
        scaler parameters.
    """
    if feats["dataset"].nunique() < 2:
        raise ValueError("Leave-one-session-out CV needs at least 2 sessions")
    X = feats[list(FEATURE_NAMES)].to_numpy(dtype=float)
    y = feats["trial_left_choice"].to_numpy(dtype=int)
    train_ok = _train_mask(feats, jshaped_only)
    proba = np.empty(len(feats))
    coefs, scalers = [], []
    logo = sklearn.model_selection.LeaveOneGroupOut()
    for train, test in logo.split(X, y, feats["dataset"].to_numpy()):
        train = train[train_ok[train]]
        scaler, clf = _fit(X[train], y[train], max_iter, random_state)
        proba[test] = clf.predict_proba(scaler.transform(X[test]))[:, 1]
        coefs.append(np.concatenate([[clf.intercept_[0]], clf.coef_[0]]))
        scalers.append({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})
    cv = feats.copy()
    cv["proba_left"] = proba
    cv["accuracy"] = ((proba > 0.5).astype(int) == y).astype(float)
    cv["proba_target"] = np.where(cv["object_on_left"] == 1, proba, 1 - proba)
    return cv, np.vstack(coefs), scalers


def fit_final_model(
    feats: pd.DataFrame,
    jshaped_only: bool = False,
    max_iter: int = 1000,
    random_state: Optional[int] = 0,
) -> Dict[str, np.ndarray]:
    """Fit scaler + logistic regression on all sessions (the deployed model)."""
    mask = _train_mask(feats, jshaped_only)
    X = feats.loc[mask, list(FEATURE_NAMES)].to_numpy(dtype=float)
    y = feats.loc[mask, "trial_left_choice"].to_numpy(dtype=int)
    scaler, clf = _fit(X, y, max_iter, random_state)
    return {
        "coef": clf.coef_[0].astype(float),
        "intercept": np.asarray(clf.intercept_[0], dtype=float),
        "scaler_mean": scaler.mean_.astype(float),
        "scaler_scale": scaler.scale_.astype(float),
    }


def predict_proba_numpy(model: Dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """P(left) exactly as computed live by ``mouse_task.live_dv.LiveDVModel``."""
    z = (np.asarray(X, dtype=float) - model["scaler_mean"]) / model["scaler_scale"]
    return 1.0 / (1.0 + np.exp(-(z @ model["coef"] + float(model["intercept"]))))


# ------------------------------------------------------------------ reports


# ------------------------------------------------------------------- export
def export_live_dv_model(
    path,
    model: Dict[str, np.ndarray],
    unity_arena_size: Sequence[float] = DEFAULT_UNITY_ARENA_SIZE,
    physical_arena_size: float = PHYSICAL_ARENA_SIZE,
    velocity_window_s: float = DEFAULT_VELOCITY_WINDOW_S,
    datasets: Iterable[str] = (),
    git_commit: str = "",
    cv_accuracy: float = np.nan,
    metadata: Optional[Dict] = None,
) -> pathlib.Path:
    """Write the ``.npz`` read by ``mouse_task.live_dv.LiveDVModel.load``.

    ``metadata`` values (numbers or strings) are stored as extra keys, which
    the rig keeps as ``LiveDVModel.metadata``.
    """
    extra = {k: np.asarray(v) for k, v in (metadata or {}).items()}
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        coef=np.asarray(model["coef"], dtype=float),
        intercept=np.asarray(model["intercept"], dtype=float),
        scaler_mean=np.asarray(model["scaler_mean"], dtype=float),
        scaler_scale=np.asarray(model["scaler_scale"], dtype=float),
        feature_names=np.array(FEATURE_NAMES),
        unity_arena_size=np.asarray(unity_arena_size, dtype=float),
        physical_arena_size=np.asarray(physical_arena_size, dtype=float),
        velocity_window_s=np.asarray(velocity_window_s, dtype=float),
        datasets=np.array(sorted(datasets), dtype=str),
        git_commit=np.asarray(str(git_commit)),
        cv_accuracy=np.asarray(cv_accuracy, dtype=float),
        **extra,
    )
    return path


# ---------------------------------------------------------------- DB access
def interpolation_to_unity_arena_size(interp: dict) -> tuple:
    """Invert ``create_data_frame``'s stored ``interpolation`` dict.

    Two stored formats exist. Current: ``{x_min, z_max, z_min,
    physical_arena_size}``. Older (2024 sessions): the same values under shifted
    keys, ``{x_min, x_max: <z_max>, z_min, z_max: <physical size>}``.
    """
    x = float(interp["unity_arena_size_x_min"])
    if "physical_arena_size" in interp:
        z_max = interp["unity_arena_size_z_max"]
    else:
        z_max = interp["unity_arena_size_x_max"]
    return (-x, x, float(z_max), float(interp["unity_arena_size_z_min"]))


def connect_readonly(schemas: Sequence[str] = ("vr4mice", "base_analysis", "decision")):
    """Connect with the ``DJ_HOST`` / ``DJ_USER`` / ``DJ_PWD`` env vars, read-only.

    Unlike ``base_actions.connect`` (``create_tables=True``, credentials from
    ``sys.argv``), this only opens virtual modules, which never declare schemas
    or tables, so it is safe on any database (local or AWS).

    Returns:
        ``{schema_name: dj.VirtualModule}``.
    """
    import os

    import datajoint as dj

    dj.config["database.host"] = os.environ["DJ_HOST"]
    dj.config["database.user"] = os.environ["DJ_USER"]
    dj.config["database.password"] = os.environ["DJ_PWD"]
    dj.conn()
    return {
        name: dj.VirtualModule(name, name, create_schema=False, create_tables=False)
        for name in schemas
    }


def dataset_batches(datasets: Sequence[str], batch_starts: Dict[str, str]) -> pd.Series:
    """Batch of each dataset from the date in its name (``vr4mice.DatasetBatch`` rule).

    A dataset belongs to the batch with the latest ``start_date`` that is still
    <= its experiment date (``mouse_name_doe_attempt``). Unparsable names: None.
    """
    starts = sorted(
        (pd.Timestamp(d), name) for name, d in batch_starts.items()
    )  # (start, name)
    out = {}
    for dataset in datasets:
        try:
            doe = pd.Timestamp(dataset.split("_")[1])
        except (IndexError, ValueError):
            out[dataset] = None
            continue
        names = [name for start, name in starts if start <= doe]
        out[dataset] = names[-1] if names else None
    return pd.Series(out, dtype=object)


def select_sessions(
    modules: Dict,
    sets: Sequence[str] = PAPER_SETS,
    stages: Sequence[str] = PAPER_STAGES,
    batch: Optional[str] = PAPER_BATCH,
    included_only: bool = True,
    mice: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Sessions as selected in the paper figures (read-only).

    ``decision.InclusionStatus * decision.ExperimentMember & {"included": 1}``
    restricted to the experiment sets and stages (as in
    ``notebooks/Paper_figures/Figure_4.ipynb`` / ``Figure_5b_decision.ipynb``),
    and to one batch (``vr4mice.Batch`` start dates applied to the date in the
    dataset name, as ``vr4mice.DatasetBatch`` does; works on databases where
    ``ExperimentMember`` has no ``batch_name`` yet).

    Returns:
        One row per session: ``dataset``, ``mouse``, ``set_name``,
        ``stage_name``, ``session_label``, ``batch_name``.
    """
    decision = modules["decision"]
    rel = (
        decision.ExperimentMember
        & [{"set_name": s} for s in sets]
        & [{"stage_name": s} for s in stages]
    )
    if included_only:
        # semantic_check=False: older deployments (e.g. AWS) have no lineage
        # metadata; both tables share the same `dataset` primary key.
        rel = rel.join(decision.InclusionStatus, semantic_check=False) & {"included": 1}
    attrs = ["dataset", "set_name", "stage_name", "session_label"]
    sessions = pd.DataFrame(rel.to_dicts())
    if sessions.empty:
        return pd.DataFrame(columns=attrs + ["batch_name", "mouse"])
    sessions = sessions[attrs].sort_values("dataset").reset_index(drop=True)
    starts = {
        r["batch_name"]: str(r["start_date"])
        for r in modules["vr4mice"].Batch.to_dicts()
    }
    sessions["batch_name"] = dataset_batches(sessions["dataset"], starts).values
    if batch:
        sessions = sessions[sessions["batch_name"] == batch]
    sessions["mouse"] = sessions["dataset"].str.split("_").str[0]
    if mice:
        sessions = sessions[sessions["mouse"].isin(mice)]
    return sessions.reset_index(drop=True)


def fetch_dataframes(modules: Dict, datasets: Sequence[str]):
    """Fetch ``base_analysis.DataFrame`` rows of the sessions (read-only).

    Sessions without a DataFrame row, or with a needed column empty, are
    skipped and reported.

    Returns:
        The concatenated per-step DataFrame, the sorted list of unity arena sizes
        found and ``{dataset: reason}`` for the skipped sessions.
    """
    table = modules["base_analysis"].DataFrame
    columns = [c for c in DATAFRAME_COLUMNS + OPTIONAL_COLUMNS if c != "dataset"]
    frames, arenas, skipped = [], set(), {}
    for dataset in datasets:
        rel = table & {"dataset": dataset}
        if not rel:
            skipped[dataset] = "no base_analysis.DataFrame row"
            continue
        names = [*columns, "interpolation"]
        row = dict(zip(names, rel.fetch1(*names)))
        empty = [c for c in columns if row[c] is None and c not in OPTIONAL_COLUMNS]
        if empty:
            skipped[dataset] = f"empty columns: {empty}"
            continue
        interp = row.pop("interpolation")
        for c in OPTIONAL_COLUMNS:
            if row[c] is None:
                del row[c]
        if isinstance(interp, dict):
            arenas.add(interpolation_to_unity_arena_size(interp))
        df = pd.DataFrame(row)
        df.insert(0, "dataset", dataset)
        frames.append(df)
        logger.info("Fetched %s (%d samples)", dataset, len(df))
    for dataset, reason in skipped.items():
        logger.warning("Skipped %s: %s", dataset, reason)
    if not frames:
        raise ValueError("No DataFrame rows for the selected sessions")
    return pd.concat(frames, ignore_index=True), sorted(arenas), skipped
