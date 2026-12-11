"""Evaluation of the live decision-variable (DV) model and of the probe trigger.

The probe settings (types, thresholds, rate, apertures) are read from the rig
task YAML only (``load_probe_config``); the simulated trigger fires like the rig
(first sample with P(target) >= threshold, not behind the start box).

All metrics use the leave-one-session-out predictions from
``model.cross_validate`` (each session predicted by a model that never saw
it), so they estimate how the deployed model will do on a new session.

One panel per figure (lab style: 3.5 x 3.5 in, labels 20 / ticks 15, trimmed
axes, individual points with the median on top), saved as transparent PNG and
SVG. The numbers behind each panel are printed when it is made.

The second part (``make_report``) is the report justifying the model choices
and characterising the probe thresholds (see its section below).
"""

import logging
import pathlib
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn.metrics  # noqa: E402

from vr4mice.live_dv import model  # noqa: E402

logger = logging.getLogger(__name__)

LABEL_SIZE, TICK_SIZE = 20, 15
POINT_COLOR, SUMMARY_COLOR = "0.6", "black"
CORRECT_COLOR, ERROR_COLOR = "#1f77b4", "#d62728"
FEATURE_DISPLAY = {
    "x": "x",
    "y": "y",
    "velocity_x": "$v_x$",
    "velocity_y": "$v_y$",
    "head_dir_sin": "sin(heading)",
    "head_dir_cos": "cos(heading)",
}


# ---------------------------------------------------------- probes and trigger
# The probe settings (types, thresholds, rate, apertures) are read from the rig
# task YAML only (``load_probe_config``), never duplicated here.
RIG_CONFIG_DIR = pathlib.Path(__file__).resolve().parents[3] / "mouse_task" / "configs"
PROBE_TASK = "mouse_discrim_occluders_probe"
# Grid of P(target) thresholds scanned in the report (make_report),
# in addition to the probe thresholds of the task
CANDIDATE_THRESHOLDS = (0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
TRIALS_PER_SESSION = 250
# Rig start box [left, right, top, bottom] in unity coordinates (common.yaml
# start_box); probes cannot fire behind it (task_active_sensing._not_behind_start_box)
DEFAULT_START_BOX = (-4.0, 4.0, -9.0, -5.0)
# Rig report boxes [left, right, top, bottom] in unity coordinates (common.yaml
# l_report_box / r_report_box)
DEFAULT_REPORT_BOXES = {
    "left": (-10.0, -5.0, -4.0, -2.0),
    "right": (5.0, 10.0, -4.0, -2.0),
}


def load_probe_config(
    task: str = PROBE_TASK, config_dir: pathlib.Path = RIG_CONFIG_DIR
) -> Dict[str, object]:
    """Probe settings of a rig task, read from its YAML only.

    ``configs/common.yaml`` merged with ``configs/tasks/<task>.yaml`` (as
    ``mouse_task.helpers.load_task_config``, without importing the rig package).

    Returns:
        ``conditions`` ((type, threshold) pairs, in the rig's draw order),
        ``thresholds`` (sorted unique), ``probe_prob``, ``hold_s`` (how long
        P(target) must stay above threshold) and ``apertures`` (the task's slit
        sizes, ``[min, max, n]`` expanded like the rig) and
        ``unveil_below_aperture`` (no unveil at or above it, ``conditions_at``).
    """
    import yaml

    config_dir = pathlib.Path(config_dir)
    common = config_dir / "common.yaml"
    task_path = config_dir / "tasks" / f"{task}.yaml"
    for path in (common, task_path):
        if not path.is_file():
            raise FileNotFoundError(f"Rig config not found: {path}")
    params = dict(yaml.safe_load(common.read_text()) or {})
    params.update((yaml.safe_load(task_path.read_text()) or {}).get("params") or {})
    conditions = tuple(
        (str(t), float(thr))
        for t in params["probe_types"]
        for thr in params[f"probe_thresholds_{t}"]
    )
    slits = [float(v) for v in params["slit_size"]]
    if len(slits) == 3:  # [min, max, n], as ActiveSensingTask
        slits = np.linspace(slits[0], slits[1], int(slits[2]))
    return {
        "task": task,
        "conditions": conditions,
        "thresholds": tuple(sorted({thr for _, thr in conditions})),
        "probe_prob": float(params["probe_prob"]),
        "hold_s": float(params["probe_hold_s"]),
        "unveil_below_aperture": float(params["probe_unveil_below_aperture"]),
        "apertures": tuple(round(float(a), 2) for a in slits),
    }


def conditions_at(probe: Dict[str, object], aperture: float) -> list:
    """Probe conditions drawn on a trial with this slit size, as the rig
    (``ActiveSensingTask._conditions_at``): no unveil at or above
    ``unveil_below_aperture``."""
    return [
        (t, thr)
        for t, thr in probe["conditions"]
        if t != "unveil" or float(aperture) < probe["unveil_below_aperture"]
    ]


def start_box_back_y(
    unity_arena_size: Sequence[float] = model.DEFAULT_UNITY_ARENA_SIZE,
    start_box: Sequence[float] = DEFAULT_START_BOX,
    physical_arena_size: float = model.PHYSICAL_ARENA_SIZE,
) -> float:
    """Physical y of the start box back edge (away from the screen): the probe gate.

    The rig cannot fire while the unity z is below ``min(start_box[2:4])``
    (behind the start box); this maps that z like ``create_data_frame``
    (-9 -> -20.25 with the default arena).
    """
    z_back = min(float(start_box[2]), float(start_box[3]))
    return float(
        np.interp(
            z_back,
            [unity_arena_size[2], unity_arena_size[3]],
            [-physical_arena_size, physical_arena_size],
        )
    )


def report_box_centers(
    unity_arena_size: Sequence[float] = model.DEFAULT_UNITY_ARENA_SIZE,
    report_boxes: Dict[str, Sequence[float]] = DEFAULT_REPORT_BOXES,
    physical_arena_size: float = model.PHYSICAL_ARENA_SIZE,
) -> Dict[str, tuple]:
    """Physical (x, y) centers of the report boxes, mapped (and clipped to the
    arena) like ``analysis.get_box_df``."""
    xs = [-unity_arena_size[1], unity_arena_size[1]]
    zs = [unity_arena_size[2], unity_arena_size[3]]
    phys = [-physical_arena_size, physical_arena_size]
    out = {}
    for side, (x0, x1, z0, z1) in report_boxes.items():
        x = np.interp([x0, x1], xs, phys).mean()
        y = np.interp([z0, z1], zs, phys).mean()
        out[side] = (float(x), float(y))
    return out


def add_trigger_gate(
    cv: pd.DataFrame, min_y: Optional[float], hold_s: float = 0.0
) -> pd.DataFrame:
    """Trigger rules of the rig, used by every simulated trigger below.

    ``can_fire``: the sample is not behind the start box (``y >= min_y``;
    ``None`` disables the gate). ``trigger_hold_s``: P(target) must stay >=
    threshold (and allowed) for this long before the probe fires
    (``probe_hold_s`` in the rig YAML).
    """
    out = cv.copy()
    out["can_fire"] = True if min_y is None else out["y"] >= min_y
    out["trigger_hold_s"] = float(hold_s)
    return out


def _held(time: np.ndarray, ok: np.ndarray, hold_s: float) -> np.ndarray:
    """``ok`` samples that have been ``ok`` without a break for >= ``hold_s``
    (samples of one trial, in time order), as the rig fires."""
    ok = np.asarray(ok, bool)
    starts = ok & ~np.r_[False, ok[:-1]]
    run_start = np.maximum.accumulate(np.where(starts, time, -np.inf))
    return ok & (time - run_start >= hold_s - 1e-9)


def trigger_samples(cv: pd.DataFrame, threshold: float) -> pd.Series:
    """Samples where the probe could fire: P(target) >= threshold, allowed
    (``can_fire``) and held for ``trigger_hold_s`` (``add_trigger_gate``); the
    probe fires on the first of them in each trial."""
    hit = cv["proba_target"] >= threshold
    if "can_fire" in cv.columns:
        hit &= cv["can_fire"].astype(bool)
    hold = float(cv["trigger_hold_s"].iloc[0]) if "trigger_hold_s" in cv else 0.0
    if hold <= 0 or not len(cv):
        return hit
    c = cv.sort_values(["dataset", "trial", "time_elapsed"])
    h = hit.loc[c.index]
    keys = [c["dataset"], c["trial"]]
    prev = h.groupby(keys).shift(fill_value=False).astype(bool)
    run_start = c["time_elapsed"].where(h & ~prev, -np.inf).groupby(keys).cummax()
    held = h & (c["time_elapsed"] - run_start >= hold - 1e-9)
    return held.reindex(cv.index)


def accuracy_by_y(cv: pd.DataFrame, bin_width: float = 4.0) -> pd.DataFrame:
    """CV accuracy and mean P(target) aligned on y (distance along the arena)."""
    edges = np.arange(
        np.floor(cv["y"].min()), np.ceil(cv["y"].max()) + bin_width, bin_width
    )
    binned = cv.assign(y_bin=pd.cut(cv["y"], edges, include_lowest=True))
    return (
        binned.groupby("y_bin", observed=True)
        .agg(
            n_samples=("accuracy", "size"),
            accuracy=("accuracy", "mean"),
            mean_proba_target=("proba_target", "mean"),
        )
        .reset_index()
    )


def threshold_reach_table(
    cv: pd.DataFrame,
    thresholds: Optional[Sequence[float]] = None,
    probe_prob: Optional[float] = None,
    trials_per_session: int = TRIALS_PER_SESSION,
    n_conditions: Optional[int] = None,
) -> pd.DataFrame:
    """How often the held-out P(target) reaches each threshold, and probe counts.

    For each trial the first sample with ``P(target) >= thr`` (and not behind
    the start box if ``cv`` has ``can_fire``, see ``add_trigger_gate``) is the
    simulated probe onset; there is no fallback, so trials that never reach it
    are lost. ``expected_probes_per_condition`` is per session, with probe
    trials split uniformly over ``n_conditions`` (type, threshold) conditions
    (pooled over apertures; the per-aperture rule, no unveil at the widest
    aperture, is in the report's ``probe_budget``).
    ``None`` arguments are read from the probe task (``load_probe_config``).
    """
    if thresholds is None or probe_prob is None or n_conditions is None:
        probe = load_probe_config()
        thresholds = probe["thresholds"] if thresholds is None else thresholds
        probe_prob = probe["probe_prob"] if probe_prob is None else probe_prob
        n_conditions = (
            len(probe["conditions"]) if n_conditions is None else n_conditions
        )
    rows = []
    n_trials = cv.groupby(["dataset", "trial"]).ngroups
    n_sessions = cv["dataset"].nunique()
    for thr in thresholds:
        crossed = cv[trigger_samples(cv, thr)]
        first = (
            crossed.sort_values("time_elapsed").groupby(["dataset", "trial"]).first()
        )
        frac = len(first) / n_trials if n_trials else np.nan
        chose_target = first["trial_left_choice"] == first["object_on_left"]
        rows.append(
            {
                "threshold": thr,
                "frac_trials_reached": frac,
                "median_y_at_crossing": first["y"].median(),
                "frac_chose_target_when_reached": chose_target.mean(),
                "expected_probes_per_condition": trials_per_session
                * probe_prob
                * frac
                / n_conditions,
                "n_trials": n_trials,
                "n_sessions": n_sessions,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- style
def new_panel(size=(3.5, 3.5), dpi=200):
    fig = plt.figure(figsize=size, dpi=dpi)
    return fig, fig.add_subplot(111)


def style_axes(ax, xlabel=None, ylabel=None, xrotation=0):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    sns.despine(ax=ax, trim=True, offset={"bottom": 40, "left": 15})
    if xrotation:  # after despine, which rebuilds the tick labels
        for label in ax.get_xticklabels():
            label.set_rotation(xrotation)
            label.set_horizontalalignment("right")
            label.set_rotation_mode("anchor")
    return ax


def save_panel(fig, name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight", transparent=True)
    plt.close(fig)


def _strip(ax, positions, groups, size=4, jitter=0.12, rng=None, color=POINT_COLOR):
    """Individual points (jittered) with the median highlighted on top."""
    rng = rng or np.random.default_rng(0)
    for pos, values in zip(positions, groups):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        xs = pos + rng.uniform(-jitter, jitter, values.size)
        ax.scatter(xs, values, s=size**2, color=color, alpha=0.7, lw=0, zorder=2)
        ax.plot(
            [pos - 0.25, pos + 0.25],
            [np.median(values)] * 2,
            color=SUMMARY_COLOR,
            lw=3,
            zorder=3,
        )


APERTURE_CMAP = "viridis"


def _apertures(df) -> list:
    """Sorted apertures (slit sizes) present, or [] without an aperture column."""
    if "aperture" not in getattr(df, "columns", []):
        return []
    return sorted(df["aperture"].dropna().unique())


def _aperture_colors(apertures) -> dict:
    colors = plt.get_cmap(APERTURE_CMAP)(np.linspace(0.0, 0.85, max(len(apertures), 1)))
    return {a: colors[i] for i, a in enumerate(apertures)}


def _aperture_legend(ax, colors, extra_handles=()):
    """Legend outside the axes: ``extra_handles`` first, then one entry per aperture."""
    from matplotlib.lines import Line2D

    prefix = "aperture " if extra_handles else ""
    handles = list(extra_handles) + [
        Line2D([], [], color=c, lw=2, marker="D", ms=5, label=f"{prefix}{a:g}")
        for a, c in colors.items()
    ]
    ax.legend(
        handles=handles,
        title=None if extra_handles else "Aperture",
        frameon=False,
        fontsize=TICK_SIZE - 4,
        title_fontsize=TICK_SIZE - 4,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )


def _aperture_medians(ax, positions, groups_by_aperture, colors, spread=0.3):
    """Median per aperture as coloured diamonds, side by side at each position.

    Args:
        groups_by_aperture: ``{aperture: [values at positions[0], ...]}``.
    """
    n = len(colors)
    for k, (a, color) in enumerate(colors.items()):
        offset = 0.0 if n == 1 else -spread + 2 * spread * k / (n - 1)
        for pos, values in zip(positions, groups_by_aperture.get(a, [])):
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                ax.scatter(
                    pos + offset,
                    np.median(values),
                    marker="D",
                    s=30,
                    color=color,
                    edgecolor="white",
                    lw=0.5,
                    zorder=4,
                    clip_on=False,  # medians at the axis limit (e.g. 1.0) stay whole
                )


def _y_edges(cv, bin_width):
    lo = np.floor(cv["y"].min() / bin_width) * bin_width
    hi = np.ceil(cv["y"].max() / bin_width) * bin_width
    return np.arange(lo, hi + bin_width, bin_width)


def _y_ticks(edges):
    return np.linspace(edges[0], edges[-1], 3)


# ------------------------------------------------------------- tables
def add_trial_columns(cv: pd.DataFrame) -> pd.DataFrame:
    """Mouse name and whether the trial was correct (chose the target)."""
    cv = cv.copy()
    cv["mouse"] = cv["dataset"].str.split("_").str[0]
    cv["correct"] = (cv["trial_left_choice"] == cv["object_on_left"]).astype(int)
    return cv


def session_summary(cv: pd.DataFrame) -> pd.DataFrame:
    """Per-session held-out accuracy and AUC (samples within trials)."""
    rows = []
    for dataset, g in cv.groupby("dataset"):
        auc = (
            sklearn.metrics.roc_auc_score(g["trial_left_choice"], g["proba_left"])
            if g["trial_left_choice"].nunique() == 2
            else np.nan
        )
        rows.append(
            {
                "dataset": dataset,
                "mouse": g["mouse"].iloc[0],
                "accuracy": g["accuracy"].mean(),
                "auc": auc,
                "n_trials": g["trial"].nunique(),
                "frac_correct_trials": g.groupby("trial")["correct"].first().mean(),
            }
        )
    return pd.DataFrame(rows)


def by_y(cv: pd.DataFrame, value: str, edges, extra_groups=()) -> pd.DataFrame:
    """Mean ``value`` per session (and extra groups) in y bins."""
    centers = (edges[:-1] + edges[1:]) / 2
    binned = cv.assign(
        y_center=pd.cut(cv["y"], edges, labels=centers, include_lowest=True).astype(
            float
        )
    )
    keys = ["dataset", *extra_groups, "y_center"]
    return binned.groupby(keys, observed=True)[value].mean().reset_index()


def first_crossings(cv: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Simulated probe onset: first sample of each trial with P(target) >=
    threshold, not behind the start box if ``cv`` has ``can_fire``."""
    crossed = cv[trigger_samples(cv, threshold)]
    return (
        crossed.sort_values("time_elapsed")
        .groupby(["dataset", "trial"], as_index=False)
        .first()
    )


def reach_per_session(
    cv: pd.DataFrame, thresholds: Sequence[float], by: Sequence[str] = ()
) -> pd.DataFrame:
    """Per session (and ``by`` groups, e.g. ``("aperture",)``) and threshold:
    fraction of trials reaching P(target) and fraction then choosing the target."""
    keys = ["dataset", *by]
    n_trials = cv.groupby(keys)["trial"].nunique()
    rows = []
    for thr in thresholds:
        first = first_crossings(cv, thr)
        stats = first.groupby(keys).agg(
            n_reached=("trial", "size"), frac_chose_target=("correct", "mean")
        )
        merged = n_trials.rename("n").to_frame().join(stats)
        for key, r in merged.iterrows():
            key = key if isinstance(key, tuple) else (key,)
            row = dict(zip(keys, key))
            reached = 0.0 if pd.isna(r["n_reached"]) else r["n_reached"]
            row.update(
                threshold=thr,
                frac_reached=reached / r["n"],
                frac_chose_target=r["frac_chose_target"],
            )
            rows.append(row)
    return pd.DataFrame(rows)


def session_aperture_accuracy(cv: pd.DataFrame) -> pd.DataFrame:
    """Held-out accuracy per session and aperture."""
    return cv.groupby(["dataset", "mouse", "aperture"])["accuracy"].mean().reset_index()


# -------------------------------------------------------------- panels
def plot_accuracy_by_y(cv, outdir, name="figure1_accuracy_by_y", bin_width=4.0):
    edges = _y_edges(cv, bin_width)
    per_session = by_y(cv, "accuracy", edges)
    pooled = per_session.groupby("y_center")["accuracy"].median()
    print(f"\n[{name}] held-out accuracy by y (median over sessions):")
    apertures = _apertures(cv)
    table = pooled.rename("all").to_frame()
    if apertures:
        per_ap = by_y(cv, "accuracy", edges, extra_groups=("aperture",))
        by_ap = per_ap.groupby(["aperture", "y_center"])["accuracy"].median()
        table = table.join(by_ap.unstack(0))
    print(table.round(3).to_string())

    fig, ax = new_panel()
    for _, g in per_session.groupby("dataset"):
        ax.plot(g["y_center"], g["accuracy"], color=POINT_COLOR, lw=0.8, alpha=0.6)
    ax.plot(pooled.index, pooled.values, color=SUMMARY_COLOR, lw=3)
    if apertures:
        colors = _aperture_colors(apertures)
        for a, color in colors.items():
            m = by_ap.loc[a]
            ax.plot(m.index, m.values, color=color, lw=1.8)
        _aperture_legend(ax, colors)
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    ax.set_xticks(_y_ticks(edges))
    ax.set_yticks([0.4, 0.7, 1.0])
    ax.set_ylim(0.4, 1.0)
    style_axes(ax, "y position", "Accuracy")
    save_panel(fig, name, outdir)
    return pooled


def plot_proba_target_by_y(
    cv, outdir, thresholds, name="figure2_ptarget_by_y", bin_width=4.0, min_y=None
):
    from matplotlib.lines import Line2D

    edges = _y_edges(cv, bin_width)
    per_session = by_y(cv, "proba_target", edges, extra_groups=("correct",))
    pooled = per_session.groupby(["correct", "y_center"])["proba_target"].median()
    print(f"\n[{name}] median P(target) by y, correct (1) vs error (0) trials:")
    print(pooled.unstack(0).round(3).to_string())
    apertures = _apertures(cv)
    if apertures:
        per_ap = by_y(cv, "proba_target", edges, extra_groups=("aperture", "correct"))
        by_ap = per_ap.groupby(["aperture", "correct", "y_center"])[
            "proba_target"
        ].median()
        print("per aperture (columns: aperture, correct):")
        print(by_ap.unstack([0, 1]).round(3).to_string())

    fig, ax = new_panel()
    for correct, color in [(1, CORRECT_COLOR), (0, ERROR_COLOR)]:
        sub = per_session[per_session["correct"] == correct]
        for _, g in sub.groupby("dataset"):
            ax.plot(g["y_center"], g["proba_target"], color=color, lw=0.6, alpha=0.3)
        if correct in pooled.index.get_level_values(0):
            m = pooled.loc[correct]
            label = "Correct" if correct else "Error"
            ax.plot(m.index, m.values, color=color, lw=3, label=label)
    if apertures:
        colors = _aperture_colors(apertures)
        for a, color in colors.items():
            for correct, ls in [(1, "-"), (0, "--")]:
                if (a, correct) in by_ap.index.droplevel(2):
                    m = by_ap.loc[(a, correct)]
                    ax.plot(m.index, m.values, color=color, lw=1.5, ls=ls)
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    for thr in thresholds:
        ax.axhline(thr, color="0.3", ls=":", lw=1)
    if min_y is not None:  # probes cannot fire left of it (behind the start box)
        ax.axvline(min_y, color="0.3", ls="-.", lw=1)
    ax.set_xticks(_y_ticks(edges))
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylim(0, 1)
    if apertures:
        _aperture_legend(
            ax,
            colors,
            extra_handles=[
                Line2D([], [], color=CORRECT_COLOR, lw=3, label="Correct"),
                Line2D([], [], color=ERROR_COLOR, lw=3, ls="--", label="Error"),
            ],
        )
    else:
        ax.legend(frameon=False, fontsize=TICK_SIZE - 3)
    style_axes(ax, "y position", "P(target)")
    save_panel(fig, name, outdir)
    return pooled


def plot_session_accuracy(
    sessions, outdir, name="figure3_session_accuracy", aperture_accuracy=None
):
    mice = sorted(sessions["mouse"].unique())
    print(f"\n[{name}] held-out accuracy per session:")
    print(sessions.round(3).to_string(index=False))
    print(
        "median accuracy %.3f, median AUC %.3f over %d sessions"
        % (sessions["accuracy"].median(), sessions["auc"].median(), len(sessions))
    )
    apertures = _apertures(aperture_accuracy)
    if apertures:
        print("median session accuracy per mouse and aperture:")
        print(
            aperture_accuracy.groupby(["mouse", "aperture"])["accuracy"]
            .median()
            .unstack()
            .round(3)
            .to_string()
        )

    fig, ax = new_panel(size=(max(3.5, 0.8 * len(mice) + 1.5), 3.5))
    _strip(
        ax,
        range(len(mice)),
        [sessions.loc[sessions["mouse"] == m, "accuracy"] for m in mice],
    )
    if apertures:
        colors = _aperture_colors(apertures)
        acc = aperture_accuracy
        _aperture_medians(
            ax,
            range(len(mice)),
            {
                a: [
                    acc.loc[(acc["mouse"] == m) & (acc["aperture"] == a), "accuracy"]
                    for m in mice
                ]
                for a in apertures
            },
            colors,
        )
        _aperture_legend(ax, colors)
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    ax.set_xticks(range(len(mice)))
    ax.set_xticklabels(mice)
    ax.set_yticks([0.4, 0.7, 1.0])
    ax.set_ylim(0.4, 1.0)
    style_axes(ax, None, "Accuracy", xrotation=45 if len(mice) > 3 else 0)
    save_panel(fig, name, outdir)


def calibration_table(cv: pd.DataFrame, keys=(), edges=None) -> pd.DataFrame:
    """Mean predicted vs observed P(left) per predicted bin, each trial counted once.

    Samples are weighted by 1 / (samples in their trial), so long trials (e.g.
    wandering ones) weigh as much as short ones: probes fire once per trial.
    """
    edges = np.linspace(0, 1, 11) if edges is None else edges
    w = 1.0 / cv.groupby(["dataset", "trial"])["trial"].transform("size")
    d = cv.assign(
        p_bin=pd.cut(cv["proba_left"], edges, include_lowest=True),
        _w=w,
        _wp=w * cv["proba_left"],
        _wy=w * cv["trial_left_choice"],
    )
    g = d.groupby([*keys, "p_bin"], observed=True)[["_w", "_wp", "_wy"]].sum()
    out = pd.DataFrame(
        {"pred": g["_wp"] / g["_w"], "obs": g["_wy"] / g["_w"], "n_trials": g["_w"]}
    )
    return out.reset_index()


def calibration_error(table: pd.DataFrame) -> float:
    """Expected calibration error of a ``calibration_table`` (trial-weighted)."""
    w = table["n_trials"]
    return float((w * (table["obs"] - table["pred"]).abs()).sum() / w.sum())


def plot_calibration(cv, outdir, name="figure4_calibration", n_bins=10):
    """Calibration with each trial counted once; J-shaped vs wandering if known."""
    from matplotlib.lines import Line2D

    edges = np.linspace(0, 1, n_bins + 1)
    has_shape = "is_j_shaped" in cv.columns
    per_session = calibration_table(cv, ("dataset",), edges)
    pooled = calibration_table(cv, (), edges)
    print(f"\n[{name}] predicted vs observed P(left), each trial counted once:")
    print(pooled.round(3).to_string(index=False))
    print(f"calibration error (trial-weighted): {calibration_error(pooled):.3f}")
    samples = cv.assign(p_bin=pd.cut(cv["proba_left"], edges, include_lowest=True))
    per_sample = samples.groupby("p_bin", observed=True).agg(
        pred=("proba_left", "mean"), obs=("trial_left_choice", "mean")
    )
    print("for reference, every sample counted once (long trials weigh more):")
    print(per_sample.round(3).to_string())
    if has_shape:
        by_shape = calibration_table(cv, ("is_j_shaped",), edges)
        for shape, t in by_shape.groupby("is_j_shaped"):
            print(
                f"{SHAPE_DISPLAY[bool(shape)]}: calibration error "
                f"{calibration_error(t):.3f}"
            )
            print(t[["p_bin", "pred", "obs"]].round(3).to_string(index=False))
    # aperture curves: J-shaped trials if known (the trials probes are meant for)
    apertures = _apertures(cv)
    if apertures:
        base = cv[cv["is_j_shaped"]] if has_shape else cv
        by_ap = calibration_table(base, ("aperture",), edges)
        which = "J-shaped trials" if has_shape else "all trials"
        print(f"observed P(left) per aperture ({which}, each trial counted once):")
        print(
            by_ap.pivot(index="p_bin", columns="aperture", values="obs")
            .round(3)
            .to_string()
        )

    fig, ax = new_panel()
    ax.plot([0, 1], [0, 1], color="0.3", ls="--", lw=1)
    ax.scatter(
        per_session["pred"], per_session["obs"], s=9, color=POINT_COLOR, alpha=0.6, lw=0
    )
    handles = []
    if has_shape:
        for shape in (True, False):
            t = by_shape[by_shape["is_j_shaped"] == shape]
            ls = "-" if shape else "--"
            ax.plot(
                t["pred"], t["obs"], color=SHAPE_COLOR[shape], lw=3, ls=ls, marker="o"
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color=SHAPE_COLOR[shape],
                    lw=3,
                    ls=ls,
                    label=SHAPE_DISPLAY[shape],
                )
            )
    else:
        ax.plot(pooled["pred"], pooled["obs"], color=SUMMARY_COLOR, lw=3, marker="o")
    if apertures:
        colors = _aperture_colors(apertures)
        for a, color in colors.items():
            g = by_ap[by_ap["aperture"] == a]
            ax.plot(g["pred"], g["obs"], color=color, lw=1.5, marker="D", ms=3)
        _aperture_legend(ax, colors, extra_handles=handles)
    elif handles:
        ax.legend(handles=handles, frameon=False, fontsize=TICK_SIZE - 3)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    style_axes(ax, "Predicted P(left)", "Observed P(left)")
    save_panel(fig, name, outdir)
    return pooled


def plot_threshold_reach(
    reach, thresholds, outdir, name="figure5_threshold_reach", reach_by_aperture=None
):
    summary = reach.groupby("threshold")["frac_reached"].median()
    print(f"\n[{name}] fraction of trials reaching P(target) threshold (median):")
    print(summary.round(3).to_string())
    apertures = _apertures(reach_by_aperture)
    if apertures:
        print("per aperture (median over sessions):")
        print(
            reach_by_aperture.groupby(["aperture", "threshold"])["frac_reached"]
            .median()
            .unstack()
            .round(3)
            .to_string()
        )

    fig, ax = new_panel()
    _strip(
        ax,
        range(len(thresholds)),
        [reach.loc[reach["threshold"] == t, "frac_reached"] for t in thresholds],
    )
    if apertures:
        colors = _aperture_colors(apertures)
        r = reach_by_aperture
        _aperture_medians(
            ax,
            range(len(thresholds)),
            {
                a: [
                    r.loc[(r["aperture"] == a) & (r["threshold"] == t), "frac_reached"]
                    for t in thresholds
                ]
                for a in apertures
            },
            colors,
        )
        _aperture_legend(ax, colors)
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels([f"{t:.2f}" for t in thresholds])
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylim(0, 1)
    style_axes(ax, "Threshold", "Trials reached")
    save_panel(fig, name, outdir)
    return summary


def plot_y_at_crossing(cv, thresholds, outdir, name="figure6_y_at_crossing"):
    firsts = [first_crossings(cv, t) for t in thresholds]
    groups = [f["y"] for f in firsts]
    print(f"\n[{name}] y at first threshold crossing:")
    for t, g in zip(thresholds, groups):
        print(f"  {t:.2f}: median {g.median():.1f}, n={len(g)}")
    apertures = _apertures(cv)
    if apertures:
        table = pd.DataFrame(
            {t: f.groupby("aperture")["y"].median() for t, f in zip(thresholds, firsts)}
        )
        print("median y per aperture (columns: threshold):")
        print(table.round(1).to_string())

    fig, ax = new_panel()
    _strip(ax, range(len(thresholds)), groups, size=2, jitter=0.2)
    if apertures:
        colors = _aperture_colors(apertures)
        _aperture_medians(
            ax,
            range(len(thresholds)),
            {a: [f.loc[f["aperture"] == a, "y"] for f in firsts] for a in apertures},
            colors,
        )
        _aperture_legend(ax, colors)
    lo = np.floor(cv["y"].min() / 10) * 10
    hi = np.ceil(cv["y"].max() / 10) * 10
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels([f"{t:.2f}" for t in thresholds])
    ax.set_yticks(np.linspace(lo, hi, 3))
    ax.set_ylim(lo, hi)
    style_axes(ax, "Threshold", "y at crossing")
    save_panel(fig, name, outdir)


def plot_chose_target_when_reached(
    reach,
    thresholds,
    outdir,
    name="figure7_chose_target_when_reached",
    reach_by_aperture=None,
):
    summary = reach.groupby("threshold")["frac_chose_target"].median()
    print(f"\n[{name}] P(mouse chose target | threshold reached), median:")
    print(summary.round(3).to_string())
    apertures = _apertures(reach_by_aperture)
    if apertures:
        print("per aperture (median over sessions):")
        print(
            reach_by_aperture.groupby(["aperture", "threshold"])["frac_chose_target"]
            .median()
            .unstack()
            .round(3)
            .to_string()
        )

    fig, ax = new_panel()
    _strip(
        ax,
        range(len(thresholds)),
        [reach.loc[reach["threshold"] == t, "frac_chose_target"] for t in thresholds],
    )
    for i, t in enumerate(thresholds):  # a calibrated model would sit near/above t
        ax.plot([i - 0.3, i + 0.3], [t, t], color="0.3", ls=":", lw=1)
    if apertures:
        colors = _aperture_colors(apertures)
        r = reach_by_aperture
        _aperture_medians(
            ax,
            range(len(thresholds)),
            {
                a: [
                    r.loc[
                        (r["aperture"] == a) & (r["threshold"] == t),
                        "frac_chose_target",
                    ]
                    for t in thresholds
                ]
                for a in apertures
            },
            colors,
        )
        _aperture_legend(ax, colors)
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels([f"{t:.2f}" for t in thresholds])
    ax.set_yticks([0.5, 0.75, 1.0])
    ax.set_ylim(0.5, 1.0)
    style_axes(ax, "Threshold", "Chose target")
    save_panel(fig, name, outdir)
    return summary


def plot_coefficients(coefs, outdir, name="figure8_coefficients"):
    names = list(model.FEATURE_NAMES)
    weights = np.asarray(coefs)[:, 1:]  # column 0 is the intercept
    print(f"\n[{name}] standardized coefficients over CV folds (median):")
    for n, w in zip(names, np.median(weights, axis=0)):
        print(f"  {n}: {w:.3f}")

    fig, ax = new_panel(size=(4.5, 3.5))
    _strip(ax, range(len(names)), weights.T)
    ax.axhline(0, color="0.3", ls="--", lw=1)
    lim = np.ceil(np.abs(weights).max())
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([FEATURE_DISPLAY[n] for n in names])
    ax.set_yticks([-lim, 0, lim])
    ax.set_ylim(-lim, lim)
    style_axes(ax, None, "Weight", xrotation=45)
    save_panel(fig, name, outdir)


STAGE_DISPLAY = {"dual_occlusion": "Dual", "multi_occlusion": "Multi"}


def plot_accuracy_by_stage(
    session_metrics,
    reach,
    thresholds,
    outdir,
    name="figure9_accuracy_by_stage",
    aperture_accuracy=None,
):
    """One model for all stages: held-out accuracy per session, by stage."""
    stages = sorted(session_metrics["stage_name"].dropna().unique())
    print(f"\n[{name}] held-out accuracy per stage (median over sessions):")
    print(
        session_metrics.groupby("stage_name")[["accuracy", "auc"]]
        .median()
        .round(3)
        .to_string()
    )
    by_stage = reach.merge(session_metrics[["dataset", "stage_name"]], on="dataset")
    print("fraction of trials reaching each threshold, per stage (median):")
    print(
        by_stage.groupby(["stage_name", "threshold"])["frac_reached"]
        .median()
        .unstack()
        .round(3)
        .to_string()
    )
    apertures = _apertures(aperture_accuracy)
    if apertures:
        acc = aperture_accuracy.merge(
            session_metrics[["dataset", "stage_name"]], on="dataset"
        )
        print("median session accuracy per stage and aperture:")
        print(
            acc.groupby(["stage_name", "aperture"])["accuracy"]
            .median()
            .unstack()
            .round(3)
            .to_string()
        )

    fig, ax = new_panel()
    _strip(
        ax,
        range(len(stages)),
        [
            session_metrics.loc[session_metrics["stage_name"] == s, "accuracy"]
            for s in stages
        ],
    )
    if apertures:
        colors = _aperture_colors(apertures)
        _aperture_medians(
            ax,
            range(len(stages)),
            {
                a: [
                    acc.loc[
                        (acc["stage_name"] == s) & (acc["aperture"] == a), "accuracy"
                    ]
                    for s in stages
                ]
                for a in apertures
            },
            colors,
        )
        _aperture_legend(ax, colors)
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([STAGE_DISPLAY.get(s, s) for s in stages])
    ax.set_yticks([0.4, 0.7, 1.0])
    ax.set_ylim(0.4, 1.0)
    style_axes(ax, None, "Accuracy")
    save_panel(fig, name, outdir)


SHAPE_DISPLAY = {True: "J-shaped", False: "wandering"}
SHAPE_COLOR = {True: SUMMARY_COLOR, False: ERROR_COLOR}


def trigger_by_shape(cv: pd.DataFrame, thresholds: Sequence[float]) -> pd.DataFrame:
    """Simulated trigger per trial shape: reach, y at first crossing, outcome.

    ``n_crossings`` counts separate upward crossings of the threshold in a
    trial (the probe only fires on the first one).
    """
    rows = []
    for thr in thresholds:
        hit = trigger_samples(cv, thr)
        onset = hit & ~hit.groupby([cv["dataset"], cv["trial"]]).shift(fill_value=False)
        per_trial = (
            cv.assign(_hit=hit, _onset=onset)
            .groupby(["dataset", "trial"])
            .agg(
                is_j_shaped=("is_j_shaped", "first"),
                reached=("_hit", "any"),
                n_crossings=("_onset", "sum"),
                correct=("correct", "first"),
            )
        )
        first = first_crossings(cv, thr).set_index(["dataset", "trial"])["y"]
        per_trial = per_trial.join(first.rename("y_first"))
        for shape, g in per_trial.groupby("is_j_shaped"):
            reached = g[g["reached"]]
            rows.append(
                {
                    "threshold": thr,
                    "trial_shape": SHAPE_DISPLAY[bool(shape)],
                    "n_trials": len(g),
                    "frac_reached": g["reached"].mean(),
                    "median_y_first_crossing": reached["y_first"].median(),
                    "frac_chose_target_if_reached": reached["correct"].mean(),
                    "crossings_per_reached_trial": reached["n_crossings"].mean(),
                }
            )
    return pd.DataFrame(rows)


def plot_accuracy_by_trial_shape(
    cv, thresholds, outdir, name="figure10_accuracy_by_trial_shape", bin_width=4.0
):
    """Held-out accuracy by y on J-shaped vs wandering trials, plus trigger table."""
    from matplotlib.lines import Line2D

    edges = _y_edges(cv, bin_width)
    per_session = by_y(cv, "accuracy", edges, extra_groups=("is_j_shaped",))
    pooled = per_session.groupby(["is_j_shaped", "y_center"])["accuracy"].median()
    print(f"\n[{name}] held-out accuracy by y (median over sessions):")
    print(pooled.unstack(0).rename(columns=SHAPE_DISPLAY).round(3).to_string())
    n = cv.groupby(["dataset", "trial"])["is_j_shaped"].first().value_counts()
    print("trials:", {SHAPE_DISPLAY[bool(k)]: int(v) for k, v in n.items()})
    table = trigger_by_shape(cv, thresholds)
    print("simulated trigger per trial shape:")
    print(table.round(3).to_string(index=False))
    apertures = _apertures(cv)
    if apertures:
        per_ap = by_y(cv, "accuracy", edges, extra_groups=("aperture", "is_j_shaped"))
        by_ap = per_ap.groupby(["aperture", "is_j_shaped", "y_center"])[
            "accuracy"
        ].median()
        print("per aperture (columns: aperture, J-shaped):")
        print(by_ap.unstack([0, 1]).round(3).to_string())
        trials = cv.groupby(["dataset", "trial"])[["aperture", "is_j_shaped"]].first()
        print("trials per aperture:")
        print(
            trials.value_counts()
            .unstack()
            .rename(columns=SHAPE_DISPLAY)
            .fillna(0)
            .astype(int)
            .to_string()
        )

    fig, ax = new_panel()
    for shape, g in pooled.groupby(level=0):
        ax.plot(
            g.index.get_level_values("y_center"),
            g.values,
            color=SHAPE_COLOR[bool(shape)],
            lw=3,
            ls="-" if shape else "--",
            label=SHAPE_DISPLAY[bool(shape)],
        )
    if apertures:
        colors = _aperture_colors(apertures)
        for a, color in colors.items():
            for shape in (True, False):
                if (a, shape) in by_ap.index.droplevel(2):
                    m = by_ap.loc[(a, shape)]
                    ax.plot(
                        m.index,
                        m.values,
                        color=color,
                        lw=1.5,
                        ls="-" if shape else "--",
                    )
        _aperture_legend(
            ax,
            colors,
            extra_handles=[
                Line2D([], [], color=SHAPE_COLOR[True], lw=3, label="J-shaped"),
                Line2D(
                    [], [], color=SHAPE_COLOR[False], lw=3, ls="--", label="wandering"
                ),
            ],
        )
    else:
        ax.legend(frameon=False, fontsize=TICK_SIZE - 3, loc="upper left")
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    ax.set_xticks(_y_ticks(edges))
    ax.set_yticks([0.4, 0.7, 1.0])
    ax.set_ylim(0.4, 1.0)
    style_axes(ax, "y position", "Accuracy")
    save_panel(fig, name, outdir)
    return table


# -------------------------------------------------------------- driver
def evaluate(
    cv: pd.DataFrame,
    coefs: np.ndarray,
    outdir,
    thresholds: Optional[Sequence[float]] = None,
    probe_prob: Optional[float] = None,
    sessions: Optional[pd.DataFrame] = None,
    min_y: Optional[float] = None,
) -> Dict[str, float]:
    """Make every evaluation panel in ``outdir`` and return summary metrics.

    ``sessions`` (``dataset``, ``stage_name``, from ``model.select_sessions``)
    adds the per-stage panel and metrics; an ``is_j_shaped`` column in ``cv``
    (``model.add_trial_shapes``) adds the J-shaped vs wandering panel; an
    ``aperture`` column adds per-aperture medians (coloured) to every panel
    except the coefficients. ``min_y`` (``start_box_back_y``) gates the
    simulated trigger like the rig: probes cannot fire behind the start box.
    ``thresholds`` / ``probe_prob`` default to the probe task's
    (``load_probe_config``).
    """
    probe = load_probe_config()
    thresholds = probe["thresholds"] if thresholds is None else thresholds
    probe_prob = probe["probe_prob"] if probe_prob is None else probe_prob
    cv = add_trial_columns(cv)
    cv = add_trigger_gate(cv, min_y, probe["hold_s"])
    if min_y is not None:
        print(f"Simulated probes cannot fire behind the start box (y < {min_y:.2f})")
    print(f"Simulated probes fire once P(target) held for {probe['hold_s']:g} s")
    thresholds = list(thresholds)
    per_session = session_summary(cv)
    reach = reach_per_session(cv, thresholds)
    # per-aperture overlays on every panel that can be split by aperture
    has_aperture = bool(_apertures(cv))
    reach_ap = (
        reach_per_session(cv, thresholds, by=("aperture",)) if has_aperture else None
    )
    acc_ap = session_aperture_accuracy(cv) if has_aperture else None

    plot_accuracy_by_y(cv, outdir)
    plot_proba_target_by_y(cv, outdir, thresholds, min_y=min_y)
    plot_session_accuracy(per_session, outdir, aperture_accuracy=acc_ap)
    plot_calibration(cv, outdir)
    plot_threshold_reach(reach, thresholds, outdir, reach_by_aperture=reach_ap)
    plot_y_at_crossing(cv, thresholds, outdir)
    plot_chose_target_when_reached(
        reach, thresholds, outdir, reach_by_aperture=reach_ap
    )
    plot_coefficients(coefs, outdir)  # one pooled model: nothing to split
    has_stage = sessions is not None and "stage_name" in getattr(
        sessions, "columns", []
    )
    if has_stage:
        session_metrics = per_session.merge(
            sessions[["dataset", "stage_name"]], on="dataset", how="left"
        )
        plot_accuracy_by_stage(
            session_metrics, reach, thresholds, outdir, aperture_accuracy=acc_ap
        )
    has_shape = "is_j_shaped" in cv.columns
    if has_shape:
        plot_accuracy_by_trial_shape(cv, thresholds, outdir)

    table = threshold_reach_table(cv, thresholds, probe_prob=probe_prob)
    print("\nExpected probe trials per condition per session (pooled):")
    print(table.round(3).to_string(index=False))

    auc = sklearn.metrics.roc_auc_score(cv["trial_left_choice"], cv["proba_left"])
    summary = {
        "cv_accuracy": float(cv["accuracy"].mean()),
        "cv_auc": float(auc),
        "calibration_error": calibration_error(calibration_table(cv)),
        "median_session_accuracy": float(per_session["accuracy"].median()),
        "min_session_accuracy": float(per_session["accuracy"].min()),
        "n_sessions": int(len(per_session)),
        "n_mice": int(per_session["mouse"].nunique()),
    }
    if has_stage:
        for stage, acc in (
            session_metrics.groupby("stage_name")["accuracy"].median().items()
        ):
            summary[f"median_session_accuracy_{stage}"] = float(acc)
    if has_shape:
        trials = cv.groupby(["dataset", "trial"])["is_j_shaped"].first()
        summary["frac_wandering_trials"] = float(1 - trials.mean())
        for shape, acc in cv.groupby("is_j_shaped")["accuracy"].mean().items():
            summary[f"cv_accuracy_{SHAPE_DISPLAY[bool(shape)]}"] = float(acc)
            summary[
                f"calibration_error_{SHAPE_DISPLAY[bool(shape)]}"
            ] = calibration_error(calibration_table(cv[cv["is_j_shaped"] == shape]))
    if has_aperture:
        for a, acc in acc_ap.groupby("aperture")["accuracy"].median().items():
            summary[f"median_session_accuracy_aperture_{a:g}"] = float(acc)
    print("\nSummary:", {k: round(v, 3) for k, v in summary.items()})
    print(f"Figures written to {outdir}")
    return summary


# ======================================================================
# Report
# ======================================================================
# Report justifying the live DV model and the probe thresholds.
#
# Every model decision is compared on held-out sessions (leave-one-session-out,
# ``model.cross_validate``):
#
# 1. which trials to train on (all vs J-shaped only),
# 2. the velocity window (previous timepoint 20 ms vs 60 to 200 ms back):
#    accuracy, and when the trigger fires after trial onset,
# 3. trigger y position: where P(target) first reaches the lowest threshold
#    without the gate (justifies the gate behind the start box),
#
# and each candidate threshold is characterised by the state of the mouse when
# the trigger would fire on J-shaped trials (the trials probes are meant for):
#
# 4. time after trial onset,
# 5. heading: angle between the running direction and the chosen reward box,
# 6. position (y) and aperture, i.e. what the mouse can see,
# 7. time left before the report,
# 8. change of mind after the trigger (no probe): the mouse reports the other
#    side although P(target) had reached the threshold,
# 9. probe budget (probes per threshold condition and aperture per session).
#
# One panel per figure (lab style) in ``outdir``, plus ``overview_live_dv_report``
# with all panels side by side for reading. The numbers behind each panel, the
# matched-control counts and minimal detectable effects are printed.

RATE_COLOR = {0.10: "#9467bd", 0.15: "#2ca02c"}
HEADING_LAG_S = 0.1  # running direction over the last 100 ms
MIN_STEP_CM = 0.5  # below this displacement the running direction is undefined
Z_ALPHA, Z_POWER = 1.96, 0.84  # two-sided 5 %, 80 % power
RATE_COLUMNS = ("other_side", "reversal")  # per-session fraction, not median


# -------------------------------------------------------------- per trial
def _lagged(a: np.ndarray, lag: int) -> np.ndarray:
    """``a`` shifted ``lag`` samples back, NaN where there is no past sample
    (also for trials shorter than ``lag``)."""
    out = np.full(len(a), np.nan)
    if len(a) > lag:
        out[lag:] = a[:-lag]
    return out


def trial_events(
    cv: pd.DataFrame,
    thresholds: Sequence[float],
    unity_arena_size=model.DEFAULT_UNITY_ARENA_SIZE,
    resampling_period_s: float = model.RESAMPLING_PERIOD_S,
) -> pd.DataFrame:
    """Per trial: onset, report, and the state at each trigger.

    ``cv`` needs the held-out ``proba_left`` / ``proba_target`` and the gate
    (``can_fire``, ``trigger_hold_s``: ``add_trigger_gate``). For each
    threshold the trigger is the first allowed sample where P(target) has been
    >= threshold for ``trigger_hold_s`` (as on the rig). After it, ``reversal`` means P(target) later falls below 0.5 and
    ``other_side`` that the mouse reports the distractor side (as the trigger
    only fires toward the target, this is a change of mind relative to the DV).
    """
    centers = report_box_centers(unity_arena_size)
    lag = max(1, int(round(HEADING_LAG_S / resampling_period_s)))
    cv = cv.sort_values(["dataset", "trial", "time_elapsed"])
    rows = []
    for (dataset, trial), t in cv.groupby(["dataset", "trial"], sort=False):
        time = t["time_elapsed"].to_numpy()
        x, y = t["x"].to_numpy(), t["y"].to_numpy()
        p_target = t["proba_target"].to_numpy()
        allowed = (
            t["can_fire"].to_numpy(bool) if "can_fire" in t else np.ones(len(t), bool)
        )
        hold = float(t["trigger_hold_s"].iloc[0]) if "trigger_hold_s" in t else 0.0
        chose_left = bool(t["trial_left_choice"].iloc[0])
        reward = np.array(centers["left" if chose_left else "right"])
        dx, dy = x - _lagged(x, lag), y - _lagged(y, lag)
        to_reward = reward[None, :] - np.c_[x, y]
        step = np.hypot(dx, dy)
        cos = (dx * to_reward[:, 0] + dy * to_reward[:, 1]) / (
            step * np.hypot(to_reward[:, 0], to_reward[:, 1])
        )
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        angle[~(step >= MIN_STEP_CM)] = np.nan
        row = {
            "dataset": dataset,
            "trial": trial,
            "mouse": dataset.split("_")[0],
            "is_j_shaped": bool(t["is_j_shaped"].iloc[0])
            if "is_j_shaped" in t
            else True,
            "aperture": float(t["aperture"].iloc[0]) if "aperture" in t else np.nan,
            "correct": bool(chose_left == bool(t["object_on_left"].iloc[0])),
            # true trial onset: the first samples (no velocity yet) are dropped
            "t_onset": (
                float(t["trial_onset"].iloc[0]) if "trial_onset" in t else time[0]
            ),
            "t_end": time[-1],
            "angle_end": np.nanmedian(angle[-lag:]) if len(angle) else np.nan,
        }
        ungated = np.flatnonzero(_held(time, p_target >= thresholds[0], hold))
        row["y_first_ungated"] = y[ungated[0]] if ungated.size else np.nan
        for thr in thresholds:
            k = np.flatnonzero(_held(time, (p_target >= thr) & allowed, hold))
            if k.size:
                k = k[0]
                row[f"t_{thr}"] = time[k]
                row[f"y_{thr}"] = y[k]
                row[f"angle_{thr}"] = angle[k]
                row[f"reversal_{thr}"] = bool((p_target[k:] < 0.5).any())
                row[f"other_side_{thr}"] = not row["correct"]
            else:
                row[f"t_{thr}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def per_session(events: pd.DataFrame, column: str, thresholds) -> pd.DataFrame:
    """Median (fraction for ``RATE_COLUMNS``) of ``<column>_<thr>`` per session
    over the trials where the trigger fired, and the trial counts."""
    out = []
    for thr in thresholds:
        col = f"{column}_{thr}" if column else None
        for dataset, g in events.groupby("dataset"):
            fired = g[g[f"t_{thr}"].notna()]
            if column == "from_onset":
                values = 1000 * (fired[f"t_{thr}"] - fired["t_onset"])
            elif column == "to_report":
                values = 1000 * (fired["t_end"] - fired[f"t_{thr}"])
            else:
                values = fired[col].astype(float)
            out.append(
                {
                    "dataset": dataset,
                    "threshold": thr,
                    "value": values.mean()
                    if column in RATE_COLUMNS
                    else values.median(),
                    "n": len(fired),
                }
            )
    return pd.DataFrame(out)


# -------------------------------------------------------------- comparisons
def heldout_variants(
    df: pd.DataFrame,
    cv_main: pd.DataFrame,
    velocity_window_s: float,
    windows: Sequence[float] = (0.02, 0.06, 0.1, 0.15, 0.2),
) -> Dict[str, pd.DataFrame]:
    """Leave-one-session-out predictions of the alternative models.

    ``cv_main`` is the deployed model (J-shaped trials, ``velocity_window_s``).
    """
    shapes = model.trial_shapes(df)
    out = {"J-shaped, %d ms" % round(1000 * velocity_window_s): cv_main}
    feats = model.add_trial_shapes(
        model.build_dv_features(df, velocity_window_s=velocity_window_s), shapes
    )
    out["all trials"], _, _ = model.cross_validate(feats, jshaped_only=False)
    for w in windows:
        if np.isclose(w, velocity_window_s):  # the deployed model, already in
            continue
        feats_w = model.add_trial_shapes(
            model.build_dv_features(df, velocity_window_s=w), shapes
        )
        out["J-shaped, %d ms" % round(1000 * w)], _, _ = model.cross_validate(
            feats_w, jshaped_only=True
        )
    return out


def session_calibration_error(cv: pd.DataFrame) -> pd.Series:
    """Per-session calibration error, each trial counted once."""
    return pd.Series(
        {
            dataset: calibration_error(calibration_table(g))
            for dataset, g in cv.groupby("dataset")
        }
    )


def session_auc(cv: pd.DataFrame) -> pd.Series:
    def auc(g):
        if g["trial_left_choice"].nunique() < 2:
            return np.nan
        return sklearn.metrics.roc_auc_score(g["trial_left_choice"], g["proba_left"])

    return pd.Series({dataset: auc(g) for dataset, g in cv.groupby("dataset")})


# -------------------------------------------------------------- panels
def _strip_panel(ax, groups, labels, size=4):
    """Points + black median."""
    _strip(ax, range(len(groups)), groups, size=size)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels)


def _threshold_groups(data, key):
    th = data["thresholds"]
    s = data[key]
    return th, [s.loc[s["threshold"] == t, "value"] for t in th]


def _ref_line(label, ls):
    from matplotlib.lines import Line2D

    return Line2D([], [], color="0.3", ls=ls, lw=1, label=label)


def _overlay_apertures(ax, data, by_aperture, positions, extra_handles=()):
    """Median per aperture (diamonds) at each position, plus the legend.

    ``by_aperture``: ``{aperture: [values at positions[0], ...]}``; a single
    value per position is drawn as is (pooled statistics).
    """
    apertures = data.get("apertures") or []
    if not apertures:
        if extra_handles:
            ax.legend(
                handles=list(extra_handles),
                frameon=False,
                fontsize=TICK_SIZE - 4,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
            )
        return
    colors = _aperture_colors(apertures)
    colors = {a: c for a, c in colors.items() if a in by_aperture}
    _aperture_medians(ax, positions, by_aperture, colors)
    _aperture_legend(ax, colors, extra_handles)


def _event_values(events, value):
    """``{aperture: [trial values at each threshold]}``; ``value(df, thr)``."""
    return lambda data: {
        a: [value(g, t) for t in data["thresholds"]]
        for a, g in events(data).groupby("aperture")
    }


def _fired(g, thr):
    return g[g[f"t_{thr}"].notna()]


def panel_training_trials(ax, data):
    groups = [data["calib"][k].values for k in data["calib"]]
    _strip_panel(ax, groups, list(data["calib"]))
    top = max(0.1, np.ceil(np.nanmax(np.concatenate(groups)) * 20) / 20)
    _overlay_apertures(
        ax,
        data,
        {
            a: [[data["calib_ap"][k].get(a, np.nan)] for k in data["calib"]]
            for a in data["apertures"]
        },
        range(len(groups)),
    )
    ax.set_yticks([0, top / 2, top])
    ax.set_ylim(0, top)
    return "Trained on", "Calibration error"


def _window_label(key):
    return key.split(", ")[1].split()[0]


def panel_velocity(ax, data):
    keys = list(data["auc"])
    groups = [data["auc"][k].values for k in keys]
    _strip_panel(ax, groups, [_window_label(k) for k in keys])
    _overlay_apertures(
        ax,
        data,
        {a: [data["auc_ap"][k].get(a, []) for k in keys] for a in data["apertures"]},
        range(len(keys)),
    )
    ax.set_yticks([0.5, 0.75, 1.0])
    ax.set_ylim(0.5, 1.0)
    return "Velocity window (ms)", "AUC (J-shaped)"


def panel_velocity_timing(ax, data):
    s = data["window_timing"]
    keys = list(dict.fromkeys(s["model"]))
    _strip_panel(
        ax,
        [s.loc[s["model"] == k, "value"] for k in keys],
        [_window_label(k) for k in keys],
    )
    _overlay_apertures(
        ax,
        data,
        {
            a: [data["window_timing_ap"][k].get(a, []) for k in keys]
            for a in data["apertures"]
        },
        range(len(keys)),
    )
    ax.set_yticks([0, 250, 500])
    ax.set_ylim(0, 500)
    return "Velocity window (ms)", f"Fire at {data['thr']:g}\nafter onset (ms)"


def panel_trigger_y(ax, data):
    ev_ = data["events"]
    j = ev_.loc[ev_["is_j_shaped"], "y_first_ungated"].dropna()
    w = ev_.loc[~ev_["is_j_shaped"], "y_first_ungated"].dropna()
    rng = np.random.default_rng(0)
    if len(j) > 1500:
        j = j.sample(1500, random_state=0)
    ax.axhspan(data["back_y"], data["front_y"], color="0.9", zorder=0)
    ax.axhline(data["back_y"], color="0.3", ls="-.", lw=1)
    _strip(ax, [0, 1], [j, w], size=2, jitter=0.25, rng=rng)
    from matplotlib.patches import Patch

    _overlay_apertures(
        ax,
        data,
        {
            a: [
                g.loc[g["is_j_shaped"], "y_first_ungated"],
                g.loc[~g["is_j_shaped"], "y_first_ungated"],
            ]
            for a, g in ev_.groupby("aperture")
        },
        [0, 1],
        extra_handles=(
            Patch(color="0.9", label="start box"),
            _ref_line("gate (box back)", "-."),
        ),
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["J-shaped", "wandering"])
    ax.set_yticks([-27, 0, 27])
    ax.set_ylim(-27, 27)
    return None, f"y at first P(target) ≥ {data['thr']:g}"


def _threshold_panel(ax, data, key, value, extra_handles=(), scale=1.0):
    th, groups = _threshold_groups(data, key)
    _strip_panel(ax, [scale * g for g in groups], [f"{t:g}" for t in th])
    by_ap = _event_values(lambda d: d["events_j"], value)(data)
    _overlay_apertures(
        ax,
        data,
        {a: [scale * np.asarray(v, float) for v in vals] for a, vals in by_ap.items()},
        range(len(th)),
        extra_handles,
    )
    return th


def panel_onset(ax, data):
    _threshold_panel(
        ax,
        data,
        "from_onset",
        lambda g, t: 1000 * (_fired(g, t)[f"t_{t}"] - _fired(g, t)["t_onset"]),
    )
    ax.set_yticks([0, 500, 1000, 1500])
    ax.set_ylim(0, 1500)
    return "Threshold", "Time after onset (ms)"


def panel_heading(ax, data):
    ax.axhline(data["angle_end"], color="0.3", ls=":", lw=1)
    _threshold_panel(
        ax,
        data,
        "angle",
        lambda g, t: _fired(g, t)[f"angle_{t}"],
        extra_handles=(_ref_line("at report", ":"),),
    )
    ax.set_yticks([0, 45, 90])
    ax.set_ylim(0, 90)
    return "Threshold", "Angle to reward (°)"


def panel_position(ax, data):
    ax.axhline(data["front_y"], color="0.3", ls="-.", lw=1)
    _threshold_panel(
        ax,
        data,
        "y",
        lambda g, t: _fired(g, t)[f"y_{t}"],
        extra_handles=(_ref_line("start box front", "-."),),
    )
    ax.set_yticks([0, 10, 20])
    ax.set_ylim(0, 20)
    return "Threshold", "y at fire"


def panel_to_report(ax, data):
    _threshold_panel(
        ax,
        data,
        "to_report",
        lambda g, t: 1000 * (_fired(g, t)["t_end"] - _fired(g, t)[f"t_{t}"]),
    )
    ax.set_yticks([0, 500, 1000])
    ax.set_ylim(0, 1000)
    return "Threshold", "Time to report (ms)"


def panel_change_of_mind(ax, data):
    # per aperture pooled over trials: per-session rates are mostly 0 at wide
    # apertures
    _threshold_panel(
        ax,
        data,
        "other_side",
        lambda g, t: [_fired(g, t)[f"other_side_{t}"].astype(float).mean()],
        scale=100,
    )
    ax.set_yticks([0, 15, 30])
    ax.set_ylim(0, 30)
    return "Threshold", "Change of mind (%)"


def _budget_columns(b):
    """(condition, aperture) pairs of the budget, in the task's order."""
    return list(dict.fromkeys(zip(b["condition"], b["aperture"])))


def panel_budget(ax, data):
    b = data["budget"]
    columns = _budget_columns(b)
    rates = sorted(b["rate"].unique())
    events = data["events_j"]
    probe = data["probe"]
    colors = _aperture_colors(data.get("apertures") or [])
    rng = np.random.default_rng(0)
    top = 4.0
    for i, (cond, a) in enumerate(columns):
        thr = float(cond.split()[1])
        n_allowed = len(conditions_at(probe, a))
        # that aperture's own reach, pooled over sessions
        g = events[events["aperture"] == a]
        for k, rate in enumerate(rates):
            pos = i + (k - (len(rates) - 1) / 2) * 0.35
            sel = (b["condition"] == cond) & (b["aperture"] == a) & (b["rate"] == rate)
            v = b.loc[sel, "per_aperture"]
            ax.scatter(
                pos + rng.uniform(-0.08, 0.08, len(v)),
                v,
                s=9,
                color=RATE_COLOR.get(rate, "0.6"),
                alpha=0.5,
                lw=0,
            )
            ax.plot(
                [pos - 0.12, pos + 0.12],
                [v.median()] * 2,
                color=RATE_COLOR.get(rate, "black"),
                lw=3,
            )
            if len(g) and a in colors:
                pooled = (
                    TRIALS_PER_SESSION
                    / len(probe["apertures"])
                    * rate
                    * g[f"t_{thr}"].notna().mean()
                    / n_allowed
                )
                ax.scatter(
                    pos + 0.15,
                    pooled,
                    marker="D",
                    s=30,
                    color=colors[a],
                    edgecolor="white",
                    lw=0.5,
                    zorder=4,
                    clip_on=False,
                )
                top = max(top, pooled)
            top = max(top, v.max() if len(v) else 0)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([f"{c}\n@ {a:g}" for c, a in columns])
    top = np.ceil(top)
    ax.set_yticks([0, top / 2, top])
    ax.set_ylim(0, top)
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([], [], color=RATE_COLOR.get(r, "black"), lw=3, label=f"{r:.0%}")
            for r in rates
        ]
        + [
            Line2D(
                [], [], color=colors[a], lw=0, marker="D", ms=5, label=f"pooled {a:g}"
            )
            for a in probe["apertures"]
            if a in colors
        ],
        title="Probe rate",
        frameon=False,
        fontsize=TICK_SIZE - 4,
        title_fontsize=TICK_SIZE - 4,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    return None, "Probes / aperture / session"


PANELS = [
    ("report1_training_trials", panel_training_trials, (3.5, 3.5)),
    ("report2_velocity_window", panel_velocity, (4.5, 3.5)),
    ("report3_velocity_window_timing", panel_velocity_timing, (4.5, 3.5)),
    ("report4_trigger_y_position", panel_trigger_y, (3.5, 3.5)),
    ("report5_time_after_onset", panel_onset, (4.5, 3.5)),
    ("report6_heading_to_reward", panel_heading, (4.5, 3.5)),
    ("report7_position", panel_position, (4.5, 3.5)),
    ("report8_time_to_report", panel_to_report, (4.5, 3.5)),
    ("report9_change_of_mind", panel_change_of_mind, (4.5, 3.5)),
    ("report10_probe_budget", panel_budget, (4.5, 3.5)),
]


# -------------------------------------------------------------- stats
def _mde_proportion(p0: float, n: float) -> float:
    """Smallest p1 > p0 detectable with n probes against a large control."""
    if not n or n <= 0:
        return np.nan
    for p1 in np.linspace(p0, 1, 2001)[1:]:
        z = (p1 - p0) * np.sqrt(n) - Z_ALPHA * np.sqrt(p0 * (1 - p0))
        if z >= Z_POWER * np.sqrt(p1 * (1 - p1)):
            return float(p1)
    return 1.0


def probe_budget(
    events: pd.DataFrame,
    probe: Dict[str, object],
    rates,
    trials_per_session: int = TRIALS_PER_SESSION,
) -> pd.DataFrame:
    """Expected probes per session for each condition and probe-task aperture.

    Trials are split evenly over the task's apertures; a probe trial at
    aperture ``a`` draws among ``conditions_at(probe, a)`` (no unveil at the
    widest), so a condition gets ``rate / n_allowed(a)`` of the trials at ``a``
    that reach its threshold. Each session's own reach rate; ``controls`` are
    the non-probe trials reaching the same threshold at that aperture.
    """
    apertures = probe["apertures"]
    rows = []
    for dataset, g in events.groupby("dataset"):
        for a in apertures:
            allowed = conditions_at(probe, a)
            for probe_type, thr in allowed:
                reach = g[f"t_{thr}"].notna().mean()
                trials = trials_per_session / len(apertures)
                for rate in rates:
                    rows.append(
                        {
                            "dataset": dataset,
                            "condition": f"{probe_type} {thr:g}",
                            "type": probe_type,
                            "threshold": thr,
                            "aperture": a,
                            "rate": rate,
                            "per_aperture": trials * rate * reach / len(allowed),
                            "controls_per_aperture": trials * (1 - rate) * reach,
                        }
                    )
    return pd.DataFrame(rows)


def print_stats(data):
    th = data["thresholds"]
    print(
        "\n[report1_training_trials] calibration error per session (each trial once):"
    )
    for k, v in data["calib"].items():
        print(f"  {k}: median {v.median():.3f}")
    print("  pooled, by trial shape:")
    print(data["calib_shape"].round(3).to_string())

    print("\n[report2-3_velocity_window] AUC on J-shaped trials, per session:")
    for k, v in data["auc"].items():
        print(f"  {k}: median {v.median():.3f}")
    print(data["window_trigger"].round(3).to_string(index=False))

    ev_ = data["events"]
    print(
        f"\n[report4_trigger_y_position] first P(target) >= {data['thr']:.1f} without "
        f"gate; start box y {data['back_y']:.2f}..{data['front_y']:.2f}"
    )
    for shape, g in ev_.groupby("is_j_shaped"):
        y = g["y_first_ungated"].dropna()
        print(
            f"  {'J-shaped' if shape else 'wandering'}: n={len(y)}, median y "
            f"{y.median():.1f}; behind box {np.mean(y < data['back_y']):.1%}, in box "
            f"{np.mean((y >= data['back_y']) & (y <= data['front_y'])):.1%}"
        )

    print("\n[report5-9] state at the trigger, J-shaped trials (median over sessions):")
    j = data["events_j"]
    rows = []
    for thr in th:
        fired = j[j[f"t_{thr}"].notna()]
        rows.append(
            {
                "threshold": thr,
                "reach": len(fired) / len(j),
                "after onset ms": data["from_onset"]
                .query("threshold == @thr")["value"]
                .median(),
                "angle to reward": data["angle"]
                .query("threshold == @thr")["value"]
                .median(),
                "y": data["y"].query("threshold == @thr")["value"].median(),
                "to report ms": data["to_report"]
                .query("threshold == @thr")["value"]
                .median(),
                "change of mind (other side)": fired[f"other_side_{thr}"].mean(),
                "DV back < 0.5": fired[f"reversal_{thr}"].mean(),
                "DV back < 0.5, same side": (
                    fired[f"reversal_{thr}"] & ~fired[f"other_side_{thr}"]
                ).mean(),
            }
        )
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(
        f"  reference: angle to reward at report {data['angle_end']:.0f}°; trial "
        f"duration {1000 * (j['t_end'] - j['t_onset']).median():.0f} ms"
    )
    print("  change of mind per aperture (J-shaped, pooled trials):")
    print(
        pd.DataFrame(
            {thr: j.groupby("aperture")[f"other_side_{thr}"].mean() for thr in th}
        )
        .round(3)
        .to_string()
    )
    print("  y at fire per aperture (J-shaped):")
    print(
        pd.DataFrame({thr: j.groupby("aperture")[f"y_{thr}"].median() for thr in th})
        .round(1)
        .to_string()
    )

    b = data["budget"]
    print(
        "\n[report10_probe_budget] per session and aperture (median over sessions), "
        f"no unveil at aperture >= {data['probe']['unveil_below_aperture']:g}:"
    )
    keys = ["condition", "aperture", "rate"]
    summary = b.groupby(keys, sort=False)[["per_aperture", "controls_per_aperture"]]
    print(summary.median().round(1).to_string())
    print("  minimal detectable effects after S sessions (5 % two-sided, 80 % power,")
    print("  against the matched controls, i.e. non-probe trials crossing the same")
    print("  threshold at the same aperture):")
    rows = []
    for (cond, a, rate), g in b.groupby(keys, sort=False):
        thr = float(cond.split()[1])
        at_a = j[j["aperture"] == a] if (j["aperture"] == a).any() else j
        fired = at_a[at_a[f"t_{thr}"].notna()]
        p0 = fired[f"other_side_{thr}"].mean()
        sd_ms = 1000 * (fired["t_end"] - fired[f"t_{thr}"]).std()
        per_ap = g["per_aperture"].median()
        for n_sessions in (5, 10, 20):
            n = per_ap * n_sessions
            rows.append(
                {
                    "condition": cond,
                    "aperture": a,
                    "rate": rate,
                    "sessions": n_sessions,
                    "probes": n,
                    "control: other side": p0,
                    "detectable other side": _mde_proportion(p0, n),
                    "time-to-report SD ms": sd_ms,
                    "detectable change ms": (
                        (Z_ALPHA + Z_POWER) * sd_ms / np.sqrt(n) if n else np.nan
                    ),
                }
            )
    print(pd.DataFrame(rows).round(3).to_string(index=False))


# -------------------------------------------------------------- driver
def ev_calibration(cv: pd.DataFrame) -> float:
    """Calibration error pooled over the trials of ``cv`` (each trial once)."""
    return calibration_error(calibration_table(cv))


def _by_aperture(cv: pd.DataFrame, stat) -> dict:
    """``{aperture: stat(rows of that aperture)}`` ({} without apertures)."""
    if "aperture" not in cv:
        return {}
    return {a: stat(g) for a, g in cv.groupby("aperture")}


def make_report(
    cv_main: pd.DataFrame,
    df: pd.DataFrame,
    outdir,
    unity_arena_size=model.DEFAULT_UNITY_ARENA_SIZE,
    velocity_window_s: float = model.DEFAULT_VELOCITY_WINDOW_S,
    probe_task: str = PROBE_TASK,
    thresholds: Sequence[float] = CANDIDATE_THRESHOLDS,
    probe_rates: Sequence[float] = (0.10,),
    variants: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, object]:
    """Compute, print and plot the report (see module docstring).

    Args:
        cv_main: Held-out predictions of the deployed model
            (``model.cross_validate``), with ``is_j_shaped`` and ``aperture``.
        df: The per-step DataFrame rows the features were built from (used to
            refit the alternative models).
        probe_task: Rig task whose YAML gives the probe conditions, rate and
            apertures (``load_probe_config``).
        thresholds: Grid of thresholds scanned, besides the task's.
        probe_rates: Probe rates compared in the budget, besides the task's.
        variants: Precomputed ``heldout_variants`` (skips the refits).
    """
    outdir = Path(outdir)
    probe = load_probe_config(probe_task)
    conditions = probe["conditions"]
    probe_rates = sorted(set(probe_rates) | {probe["probe_prob"]})
    thresholds = sorted(set(thresholds) | set(probe["thresholds"]))
    back_y = start_box_back_y(unity_arena_size)
    front_y = float(
        np.interp(
            max(DEFAULT_START_BOX[2:4]),
            [unity_arena_size[2], unity_arena_size[3]],
            [-model.PHYSICAL_ARENA_SIZE, model.PHYSICAL_ARENA_SIZE],
        )
    )
    if variants is None:
        variants = heldout_variants(df, cv_main, velocity_window_s)
    main_key = next(iter(variants))
    gated = {
        k: add_trigger_gate(add_trial_columns(v), back_y, probe["hold_s"])
        for k, v in variants.items()
    }

    # 1. training trials: deployed (J-shaped) vs all trials, same window
    calib = {
        "all": session_calibration_error(gated["all trials"]),
        "J-shaped": session_calibration_error(gated[main_key]),
    }
    calib_shape = pd.DataFrame(
        {
            name: {
                ("J-shaped" if s else "wandering"): calibration_error(
                    calibration_table(g)
                )
                for s, g in cv.groupby("is_j_shaped")
            }
            for name, cv in (
                ("all", gated["all trials"]),
                ("J-shaped", gated[main_key]),
            )
        }
    )
    apertures = _apertures(cv_main)
    calib_ap = {
        "all": _by_aperture(gated["all trials"], ev_calibration),
        "J-shaped": _by_aperture(gated[main_key], ev_calibration),
    }
    # 2. velocity window (J-shaped trials, J-shaped training)
    window_keys = [k for k in variants if k.startswith("J-shaped")]
    window_keys.sort(key=lambda k: int(k.split(", ")[1].split()[0]))
    auc = {k: session_auc(gated[k][gated[k]["is_j_shaped"]]) for k in window_keys}
    auc_ap = {
        k: _by_aperture(
            gated[k][gated[k]["is_j_shaped"]], lambda g: session_auc(g).dropna().values
        )
        for k in window_keys
    }
    thr0 = min(t for _, t in conditions)
    window_rows, window_timing, window_timing_ap = [], [], {}
    for k in window_keys:
        e = trial_events(gated[k][gated[k]["is_j_shaped"]], [thr0], unity_arena_size)
        fired = e[e[f"t_{thr0}"].notna()]
        timing = per_session(e, "from_onset", [thr0])
        window_timing.append(timing.assign(model=k))
        window_timing_ap[k] = {
            a: 1000 * (f[f"t_{thr0}"] - f["t_onset"]).values
            for a, f in fired.groupby("aperture")
        }
        window_rows.append(
            {
                "model": k,
                f"after onset ms @{thr0:g}": timing["value"].median(),
                f"to report ms @{thr0:g}": per_session(e, "to_report", [thr0])[
                    "value"
                ].median(),
                f"change of mind @{thr0:g}": fired[f"other_side_{thr0}"].mean(),
                f"DV back < 0.5 @{thr0:g}": fired[f"reversal_{thr0}"].mean(),
            }
        )

    # 3-8: deployed model
    events = trial_events(gated[main_key], thresholds, unity_arena_size)
    events_j = events[events["is_j_shaped"]]
    data = {
        "calib": calib,
        "calib_shape": calib_shape,
        "auc": auc,
        "window_trigger": pd.DataFrame(window_rows),
        "window_timing": pd.concat(window_timing, ignore_index=True),
        "window_timing_ap": window_timing_ap,
        "calib_ap": calib_ap,
        "auc_ap": auc_ap,
        "apertures": apertures,
        "events": events,
        "events_j": events_j,
        "thr": thr0,
        "back_y": back_y,
        "front_y": front_y,
        "thresholds": thresholds,
        "probe_task": probe_task,
        "from_onset": per_session(events_j, "from_onset", thresholds),
        "angle": per_session(events_j, "angle", thresholds),
        "y": per_session(events_j, "y", thresholds),
        "to_report": per_session(events_j, "to_report", thresholds),
        "other_side": per_session(events_j, "other_side", thresholds),
        "angle_end": float(events_j.groupby("dataset")["angle_end"].median().median()),
        "budget": probe_budget(events_j, probe, probe_rates),
        "probe": probe,
    }
    print_stats(data)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, outdir / "report_data.pkl")
    plot_report(data, outdir)
    return data


def _xrotation(xlabel, data) -> int:
    """Rotate threshold tick labels when there are too many to fit flat."""
    return 45 if xlabel == "Threshold" and len(data["thresholds"]) > 5 else 0


def plot_report(data: Dict[str, object], outdir) -> None:
    """Draw every panel and the overview from ``make_report``'s data (also
    saved as ``report_data.pkl``, to redraw without refitting)."""
    outdir = Path(outdir)
    for name, panel, size in PANELS:
        fig, ax = new_panel(size=size)
        xlabel, ylabel = panel(ax, data)
        style_axes(ax, xlabel, ylabel, xrotation=_xrotation(xlabel, data))
        save_panel(fig, name, outdir)

    ncols = 4
    nrows = int(np.ceil(len(PANELS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(26, 5 * nrows), dpi=100)
    for ax in axes.flat[len(PANELS) :]:
        ax.set_visible(False)
    for ax, (name, panel, _) in zip(axes.flat, PANELS):
        xlabel, ylabel = panel(ax, data)
        style_axes(ax, xlabel, ylabel, xrotation=_xrotation(xlabel, data))
        ax.set_title(name.split("_", 1)[1].replace("_", " "), fontsize=LABEL_SIZE)
    fig.tight_layout(w_pad=6, h_pad=4)
    save_panel(fig, "overview_live_dv_report", outdir)
    print(f"Report written to {outdir}")
