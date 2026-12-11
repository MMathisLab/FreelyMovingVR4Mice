"""Unit tests for the live DV (closed-loop probe trials), no database.

``dj_pipeline/vr4mice/live_dv/``:

* ``model.py``: features, training, export, rig parity;
* ``evaluation.py``: probe config from the rig YAML, trigger, evaluation
  figures and the report justifying the model and the thresholds;
* ``train.py``: the training script (cache, fetch, credentials).
"""

import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn.linear_model
import sklearn.preprocessing

LIVE_DV_DIR = Path(__file__).parents[2] / "dj_pipeline" / "vr4mice" / "live_dv"


def _load(name):
    """Import ``vr4mice.live_dv.<name>`` from its file (``vr4mice`` is mocked in
    conftest, so the real modules are registered by hand)."""
    package = sys.modules.setdefault(
        "vr4mice.live_dv", types.ModuleType("vr4mice.live_dv")
    )
    spec = importlib.util.spec_from_file_location(
        f"vr4mice.live_dv.{name}", LIVE_DV_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    setattr(package, name, module)
    spec.loader.exec_module(module)
    return module


dv_model = _load("model")
dv_eval = _load("evaluation")

# ======================================================== model.py
RIG_LIVE_DV = Path(__file__).parents[2] / "mouse_task" / "live_dv.py"


def _synthetic_df(n_sessions=3, n_trials=12, n_steps=40, dt=0.02, seed=0):
    """Trials running from the start box to the screen, drifting to the chosen side."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sessions):
        for trial in range(2, n_trials + 2):
            obj_left = int(rng.random() < 0.5)
            choice = obj_left if rng.random() < 0.8 else 1 - obj_left
            side = 1.0 if choice else -1.0
            for k in range(n_steps):
                frac = k / (n_steps - 1)
                rows.append(
                    {
                        "dataset": f"Mouse{s}_2025-01-0{s + 1}_1",
                        "trial": trial,
                        "time_elapsed": 100 * s + 5 * trial + k * dt,
                        "x": side * 15 * frac**2 + rng.normal(0, 0.3),
                        "y": -10 + 30 * frac,
                        "head_dir": (side * 30 * frac) % 360,
                        "iti": 0.0,
                        "object_on_left": obj_left,
                        "trial_left_choice": choice,
                    }
                )
            # a few ITI rows that must be ignored
            for k in range(3):
                rows.append(
                    {
                        **rows[-1],
                        "iti": 1.0,
                        "time_elapsed": rows[-1]["time_elapsed"] + dt,
                    }
                )
    return pd.DataFrame(rows)


class TestBuildFeatures:
    def test_current_pose_and_previous_timepoint_velocity(self):
        dt = 0.02
        df = pd.DataFrame(
            {
                "dataset": "A_2025-01-01_1",
                "trial": 2,
                "time_elapsed": np.arange(6) * dt,
                "x": np.arange(6) * 1.0,  # 50 units/s
                "y": np.full(6, 10.0),
                "head_dir": 90.0,
                "iti": 0.0,
                "object_on_left": 1,
                "trial_left_choice": 1,
            }
        )
        f = dv_model.build_dv_features(df, velocity_window_s=0.02)
        assert len(f) == 5  # first sample has no previous timepoint
        np.testing.assert_allclose(f["velocity_x"], 50.0)
        np.testing.assert_allclose(f["velocity_y"], 0.0)
        np.testing.assert_allclose(f["x"], np.arange(1, 6))  # current pose
        np.testing.assert_allclose(f["y"], 10.0)
        np.testing.assert_allclose(f["head_dir_sin"], 1.0, atol=1e-12)

    def test_velocity_does_not_cross_trials(self):
        df = _synthetic_df(n_sessions=1, n_trials=2, n_steps=5)
        f = dv_model.build_dv_features(df, velocity_window_s=0.02)
        assert (f.groupby("trial").size() == 4).all()

    def test_all_in_trial_samples_no_iti(self):
        df = _synthetic_df(n_sessions=1)
        f = dv_model.build_dv_features(df, velocity_window_s=0.02)
        n_trials = df["trial"].nunique()
        assert len(f) == (df["iti"] == 0).sum() - n_trials
        assert f["y"].min() < -9  # start-box samples are kept
        assert list(f.columns[-6:]) == list(dv_model.FEATURE_NAMES)

    def test_longer_window_starts_from_trial_onset(self):
        # 60 ms window: DV from the 2nd sample, velocity from the trial's first
        # sample until 3 samples of history exist, then 3 samples back
        df = pd.DataFrame(
            {
                "dataset": "a",
                "trial": 1,
                "time_elapsed": 0.02 * np.arange(6),
                "x": np.arange(6.0) ** 2,
                "y": 0.0,
                "head_dir": 0.0,
                "iti": 0.0,
                "object_on_left": 1,
                "trial_left_choice": 1,
            }
        )
        f = dv_model.build_dv_features(df, velocity_window_s=0.06)
        assert len(f) == 5
        x = np.arange(6.0) ** 2
        expected = [
            (x[1] - x[0]) / 0.02,
            (x[2] - x[0]) / 0.04,
            (x[3] - x[0]) / 0.06,
            (x[4] - x[1]) / 0.06,
            (x[5] - x[2]) / 0.06,
        ]
        np.testing.assert_allclose(f["velocity_x"], expected)
        np.testing.assert_allclose(f["trial_onset"], 0.0)

    def test_missing_columns(self):
        with pytest.raises(KeyError):
            dv_model.build_dv_features(pd.DataFrame({"x": [1.0]}))


class TestTrainingAndExport:
    @pytest.fixture
    def feats(self):
        return dv_model.build_dv_features(_synthetic_df())

    def test_numpy_proba_matches_sklearn(self, feats, tmp_path):
        model = dv_model.fit_final_model(feats)
        X = feats[list(dv_model.FEATURE_NAMES)].to_numpy()
        y = feats["trial_left_choice"].to_numpy()
        scaler = sklearn.preprocessing.StandardScaler().fit(X)
        clf = sklearn.linear_model.LogisticRegression(max_iter=1000, random_state=0)
        clf.fit(scaler.transform(X), y)
        expected = clf.predict_proba(scaler.transform(X))[:, 1]

        path = dv_model.export_live_dv_model(
            tmp_path / "m" / "dv.npz", model, datasets=feats["dataset"].unique()
        )
        with np.load(path) as loaded:
            np.testing.assert_allclose(
                dv_model.predict_proba_numpy(dict(loaded), X), expected, rtol=1e-6
            )
            assert list(loaded["feature_names"]) == list(dv_model.FEATURE_NAMES)
            assert loaded["datasets"].shape == (3,)
            for key in ["unity_arena_size", "physical_arena_size", "velocity_window_s"]:
                assert key in loaded.files

    def test_cross_validation_and_reports(self, feats):
        cv, coefs, scalers = dv_model.cross_validate(feats)
        assert coefs.shape == (3, len(dv_model.FEATURE_NAMES) + 1)
        assert cv["accuracy"].mean() > 0.7  # synthetic data is separable late in trial
        left = cv["object_on_left"] == 1
        np.testing.assert_allclose(
            cv.loc[left, "proba_target"], cv.loc[left, "proba_left"]
        )
        np.testing.assert_allclose(
            cv.loc[~left, "proba_target"], 1 - cv.loc[~left, "proba_left"]
        )

        by_y = dv_eval.accuracy_by_y(cv)
        assert by_y["n_samples"].sum() == len(cv)

        reach = dv_eval.threshold_reach_table(cv, thresholds=(0.7, 0.8, 0.9))
        fr = reach["frac_trials_reached"].to_numpy()
        assert ((fr >= 0) & (fr <= 1)).all()
        assert (np.diff(fr) <= 0).all()  # higher threshold, fewer trials
        row = reach.iloc[0]
        probe = dv_eval.load_probe_config()
        assert row["expected_probes_per_condition"] == pytest.approx(
            dv_eval.TRIALS_PER_SESSION
            * probe["probe_prob"]
            * row["frac_trials_reached"]
            / len(probe["conditions"])
        )
        assert row["n_sessions"] == 3

    def test_cv_needs_two_sessions(self, feats):
        one = feats[feats["dataset"] == feats["dataset"].iloc[0]]
        with pytest.raises(ValueError):
            dv_model.cross_validate(one)


def _with_wandering_trial(df, dataset, trial, n_steps=400, dt=0.02, seed=1):
    """Replace one trial by a long back-and-forth trajectory (wandering)."""
    rng = np.random.default_rng(seed)
    keep = df[~((df["dataset"] == dataset) & (df["trial"] == trial))]
    t0 = df.loc[
        (df["dataset"] == dataset) & (df["trial"] == trial), "time_elapsed"
    ].min()
    k = np.arange(n_steps)
    wander = pd.DataFrame(
        {
            "dataset": dataset,
            "trial": trial,
            "time_elapsed": t0 + k * dt,
            "x": 15 * np.sin(k / 15) + rng.normal(0, 0.3, n_steps),
            "y": -10 + 5 * np.sin(k / 40),
            "head_dir": (k * 3.0) % 360,
            "iti": 0.0,
            "object_on_left": 1,
            "trial_left_choice": 0,
        }
    )
    return pd.concat([keep, wander], ignore_index=True)


class TestTrialShapes:
    def test_jshaped_and_wandering(self):
        df = _synthetic_df(n_sessions=2)
        dataset = df["dataset"].iloc[0]
        df = _with_wandering_trial(df, dataset, trial=13)  # last trial
        shapes = dv_model.trial_shapes(df)
        assert len(shapes) == df.groupby(["dataset", "trial"]).ngroups
        wander = shapes[(shapes["dataset"] == dataset) & (shapes["trial"] == 13)]
        assert not wander["is_j_shaped"].iloc[0]
        assert wander["trial_duration"].iloc[0] > 5
        assert shapes["is_j_shaped"].sum() == len(shapes) - 1
        others = shapes[shapes["is_j_shaped"]]
        assert (others["trial_duration"] <= 5).all()
        assert (others["trial_tortuosity"] <= 5).all()

    def test_train_on_jshaped_only(self):
        df = _synthetic_df(n_sessions=3)
        for ds in df["dataset"].unique():
            df = _with_wandering_trial(df, ds, trial=13)
        feats = dv_model.build_dv_features(df)
        feats = dv_model.add_trial_shapes(feats, dv_model.trial_shapes(df))
        assert feats["is_j_shaped"].dtype == bool
        assert (~feats["is_j_shaped"]).any()

        cv_all, coefs_all, _ = dv_model.cross_validate(feats)
        cv_j, coefs_j, _ = dv_model.cross_validate(feats, jshaped_only=True)
        # every held-out sample is predicted, wandering trials included
        assert len(cv_j) == len(feats) and cv_j["proba_left"].notna().all()
        assert not np.allclose(coefs_all, coefs_j)

        model = dv_model.fit_final_model(feats, jshaped_only=True)
        j = feats[feats["is_j_shaped"]]
        X = j[list(dv_model.FEATURE_NAMES)].to_numpy()
        scaler = sklearn.preprocessing.StandardScaler().fit(X)
        clf = sklearn.linear_model.LogisticRegression(max_iter=1000, random_state=0)
        clf.fit(scaler.transform(X), j["trial_left_choice"].to_numpy())
        np.testing.assert_allclose(model["coef"], clf.coef_[0], rtol=1e-6)

    def test_jshaped_only_needs_shapes(self):
        feats = dv_model.build_dv_features(_synthetic_df())
        with pytest.raises(KeyError):
            dv_model.cross_validate(feats, jshaped_only=True)


def test_probe_config_read_from_rig_yaml(tmp_path):
    yaml = pytest.importorskip("yaml")
    (tmp_path / "tasks").mkdir()
    (tmp_path / "common.yaml").write_text(
        yaml.safe_dump(
            {
                "probe_prob": 0.0,
                "probe_types": ["switch", "unveil"],
                "probe_thresholds_switch": [0.55, 0.9],
                "probe_thresholds_unveil": [0.7],
                "probe_hold_s": 0.04,
                "probe_unveil_below_aperture": 9.0,
                "slit_size": [4.0, 10.0, 2],
            }
        )
    )
    (tmp_path / "tasks" / "t.yaml").write_text(
        yaml.safe_dump({"params": {"probe_prob": 0.2, "slit_size": [3.0, 9.0, 3]}})
    )
    probe = dv_eval.load_probe_config("t", tmp_path)
    assert probe["conditions"] == (("switch", 0.55), ("switch", 0.9), ("unveil", 0.7))
    assert probe["thresholds"] == (0.55, 0.7, 0.9)
    assert probe["probe_prob"] == 0.2
    assert probe["hold_s"] == 0.04
    assert dv_eval.conditions_at(probe, 3.0) == list(probe["conditions"])
    assert dv_eval.conditions_at(probe, 9.0) == [("switch", 0.55), ("switch", 0.9)]
    assert probe["apertures"] == (3.0, 6.0, 9.0)
    with pytest.raises(FileNotFoundError):
        dv_eval.load_probe_config("missing", tmp_path)


def test_rig_config_matches_pipeline_constants():
    yaml = pytest.importorskip("yaml")
    common = Path(__file__).parents[2] / "mouse_task" / "configs" / "common.yaml"
    if not common.exists():
        pytest.skip("rig package not mounted")
    cfg = yaml.safe_load(common.read_text())
    probe = dv_eval.load_probe_config()  # the real probe task
    assert probe["probe_prob"] > 0
    assert set(probe["conditions"]) == {
        (t, float(thr))
        for t in cfg["probe_types"]
        for thr in cfg[f"probe_thresholds_{t}"]
    }
    start = cfg["start_box"][:4]
    assert tuple(float(v) for v in start) == dv_eval.DEFAULT_START_BOX
    for side, key in (("left", "l_report_box"), ("right", "r_report_box")):
        box = tuple(float(v) for v in cfg[key])
        assert box == dv_eval.DEFAULT_REPORT_BOXES[side]


def test_report_box_centers():
    c = dv_eval.report_box_centers()
    # right box x 5..10 -> 15..27 (clipped), z -4..-2 -> 13.5..27
    assert c["right"] == pytest.approx((21.0, 20.25))
    assert c["left"] == pytest.approx((-21.0, 20.25))


def test_start_box_gate():
    # rig default start box z -9..-5: back edge z=-9 -> y = -27 + 54 * 1/8
    assert dv_eval.start_box_back_y() == pytest.approx(-20.25)
    cv = pd.DataFrame(
        {
            "dataset": "S",
            "trial": [1, 1, 1, 2, 2],
            "time_elapsed": [0, 1, 2, 0, 1],
            "y": [-25.0, -20.25, 10.0, -26.0, -21.0],
            "proba_target": [0.95, 0.75, 0.95, 0.99, 0.99],
            "trial_left_choice": 1,
            "object_on_left": 1,
        }
    )
    np.testing.assert_array_equal(
        dv_eval.trigger_samples(cv, 0.7), [True] * 5
    )  # no gate column: every sample
    gated = dv_eval.add_trigger_gate(cv, dv_eval.start_box_back_y())
    np.testing.assert_array_equal(
        dv_eval.trigger_samples(gated, 0.7), [False, True, True, False, False]
    )
    reach = dv_eval.threshold_reach_table(gated, thresholds=(0.7, 0.8))
    assert list(reach["frac_trials_reached"]) == [0.5, 0.5]
    assert list(reach["median_y_at_crossing"]) == [-20.25, 10.0]
    assert dv_eval.add_trigger_gate(cv, None)["can_fire"].all()


def test_trigger_hold_matches_rig_rule():
    # one trial, 20 ms samples: P(target) above 0.7 for 2 samples, a dip, then 3
    p = [0.8, 0.8, 0.6, 0.75, 0.72, 0.9, 0.95]
    cv = pd.DataFrame(
        {
            "dataset": "a",
            "trial": 1,
            "time_elapsed": 0.02 * np.arange(len(p)),
            "y": 0.0,
            "proba_target": p,
        }
    )
    first = lambda c: np.flatnonzero(dv_eval.trigger_samples(c, 0.7))[0]  # noqa: E731
    assert first(dv_eval.add_trigger_gate(cv, None, 0.0)) == 0
    assert first(dv_eval.add_trigger_gate(cv, None, 0.02)) == 1
    assert first(dv_eval.add_trigger_gate(cv, None, 0.04)) == 5  # as the rig test
    # rows out of time order give the same samples
    shuffled = dv_eval.add_trigger_gate(cv.sample(frac=1, random_state=0), None, 0.04)
    assert dv_eval.trigger_samples(shuffled, 0.7).sort_index().tolist() == (
        dv_eval.trigger_samples(dv_eval.add_trigger_gate(cv, None, 0.04), 0.7).tolist()
    )
    # trial_events uses the same rule
    held = dv_eval._held(cv["time_elapsed"].to_numpy(), np.array(p) >= 0.7, 0.04)
    assert np.flatnonzero(held)[0] == 5


def test_interpolation_inverse():
    interp = {
        "unity_arena_size_x_min": 9,
        "unity_arena_size_z_max": -10,
        "unity_arena_size_z_min": -2,
        "physical_arena_size": 27,
    }
    assert dv_model.interpolation_to_unity_arena_size(interp) == (
        -9.0,
        9.0,
        -10.0,
        -2.0,
    )


def test_interpolation_old_format():
    # 2024 sessions store the same mapping under shifted keys
    interp = {
        "unity_arena_size_x_min": 9,
        "unity_arena_size_x_max": -10,
        "unity_arena_size_z_min": -2,
        "unity_arena_size_z_max": 27,
    }
    assert dv_model.interpolation_to_unity_arena_size(interp) == (
        -9.0,
        9.0,
        -10.0,
        -2.0,
    )


@pytest.mark.skipif(not RIG_LIVE_DV.exists(), reason="rig package not mounted")
def test_feature_names_match_rig():
    tree = ast.parse(RIG_LIVE_DV.read_text())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) == "FEATURE_NAMES"
        ):
            assert tuple(ast.literal_eval(node.value)) == dv_model.FEATURE_NAMES
            return
    pytest.fail("FEATURE_NAMES not found in mouse_task/live_dv.py")


def test_dataset_batches_follow_start_dates():
    starts = {"batch1": "2000-01-01", "batch2": "2026-06-01"}
    batches = dv_model.dataset_batches(
        ["J729_2024-11-30_1", "M_2026-06-01_1", "M_2026-07-02_2", "bad"], starts
    )
    assert batches.to_dict() == {
        "J729_2024-11-30_1": "batch1",
        "M_2026-06-01_1": "batch2",
        "M_2026-07-02_2": "batch2",
        "bad": None,
    }


# ====================================== evaluation.py (and report), train.py
SCRIPT = LIVE_DV_DIR / "train.py"
FIGURES = [
    "figure1_accuracy_by_y",
    "figure2_ptarget_by_y",
    "figure3_session_accuracy",
    "figure4_calibration",
    "figure5_threshold_reach",
    "figure6_y_at_crossing",
    "figure7_chose_target_when_reached",
    "figure8_coefficients",
]


def _eval_df(n_mice=2, n_sessions=2, n_trials=15, n_steps=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mice):
        for s in range(n_sessions):
            dataset = f"Mouse{m}_2025-01-0{s + 1}_1"
            for trial in range(2, n_trials + 2):
                obj_left = int(rng.random() < 0.5)
                choice = obj_left if rng.random() < 0.8 else 1 - obj_left
                side = 1.0 if choice else -1.0
                aperture = 4.3 if rng.random() < 0.5 else 12.0
                for k in range(n_steps):
                    frac = k / (n_steps - 1)
                    rows.append(
                        {
                            "dataset": dataset,
                            "aperture": aperture,
                            "trial": trial,
                            "time_elapsed": 5 * trial + 0.02 * k,
                            "x": side * 15 * frac**2 + rng.normal(0, 1.0),
                            "y": -20 + 45 * frac,
                            "head_dir": (side * 30 * frac) % 360,
                            "iti": 0.0,
                            "object_on_left": obj_left,
                            "trial_left_choice": choice,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def cv_and_coefs():
    feats = dv_model.build_dv_features(_eval_df())
    cv, coefs, _ = dv_model.cross_validate(feats)
    return cv, coefs


def test_tables(cv_and_coefs):
    cv = dv_eval.add_trial_columns(cv_and_coefs[0])
    assert set(cv["mouse"]) == {"Mouse0", "Mouse1"}
    sessions = dv_eval.session_summary(cv)
    assert len(sessions) == 4
    assert sessions["accuracy"].between(0, 1).all()
    reach = dv_eval.reach_per_session(cv, [0.7, 0.9])
    assert len(reach) == 8
    lo = reach[reach.threshold == 0.7].set_index("dataset")["frac_reached"]
    hi = reach[reach.threshold == 0.9].set_index("dataset")["frac_reached"]
    assert (hi <= lo).all()
    first = dv_eval.first_crossings(cv, 0.7)
    assert (first["proba_target"] >= 0.7).all()
    assert not first.duplicated(["dataset", "trial"]).any()


def test_evaluate_writes_all_panels(cv_and_coefs, tmp_path):
    cv, coefs = cv_and_coefs
    summary = dv_eval.evaluate(cv, coefs, tmp_path, [0.7, 0.8, 0.9])
    for name in FIGURES:
        assert (tmp_path / f"{name}.png").is_file(), name
        assert (tmp_path / f"{name}.svg").is_file(), name
    assert summary["n_sessions"] == 4 and summary["n_mice"] == 2
    assert 0.5 < summary["cv_auc"] <= 1


def _load_script():
    spec = importlib.util.spec_from_file_location("vr4mice.live_dv.train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sessions(df):
    sessions = pd.DataFrame({"dataset": sorted(df["dataset"].unique())})
    sessions["mouse"] = sessions["dataset"].str.split("_").str[0]
    sessions["stage_name"] = np.where(
        sessions["dataset"].str.contains("01-01"), "dual_occlusion", "multi_occlusion"
    )
    return sessions


def test_aperture_overlays(cv_and_coefs, tmp_path, capsys):
    cv, coefs = cv_and_coefs
    assert set(cv["aperture"]) == {4.3, 12.0}  # carried by build_dv_features
    cv = dv_eval.add_trial_columns(cv)
    reach = dv_eval.reach_per_session(cv, [0.7, 0.8], by=("aperture",))
    assert len(reach) == 2 * cv.groupby(["dataset", "aperture"]).ngroups
    assert reach["frac_reached"].between(0, 1).all()
    # pooled per-session reach is the trial-weighted mean of the per-aperture ones
    pooled = dv_eval.reach_per_session(cv, [0.7])
    n = cv.groupby(["dataset", "aperture"])["trial"].nunique().rename("n")
    r7 = reach[reach.threshold == 0.7].join(n, on=["dataset", "aperture"])
    weighted = r7.groupby("dataset").apply(
        lambda g: (g.frac_reached * g.n).sum() / g.n.sum(), include_groups=False
    )
    np.testing.assert_allclose(
        pooled.set_index("dataset")["frac_reached"].loc[weighted.index], weighted
    )
    acc = dv_eval.session_aperture_accuracy(cv)
    assert set(acc["aperture"]) == {4.3, 12.0}

    summary = dv_eval.evaluate(cv, coefs, tmp_path, [0.7, 0.8])
    out = capsys.readouterr().out
    assert "per aperture" in out
    assert "median_session_accuracy_aperture_4.3" in summary
    assert "median_session_accuracy_aperture_12" in summary
    # without an aperture column the same panels are made, with no overlays
    summary = dv_eval.evaluate(
        cv.drop(columns="aperture"), coefs, tmp_path / "noap", [0.7, 0.8]
    )
    assert not any(k.startswith("median_session_accuracy_aperture") for k in summary)
    for name in FIGURES:
        assert (tmp_path / "noap" / f"{name}.png").is_file(), name


def test_calibration_counts_each_trial_once():
    # trial A: 1 sample, p=0.9, went left; trial B: 9 samples, p=0.9, went right
    cv = pd.DataFrame(
        {
            "dataset": ["S"] * 10,
            "trial": [1] + [2] * 9,
            "proba_left": [0.9] * 10,
            "trial_left_choice": [1] + [0] * 9,
        }
    )
    t = dv_eval.calibration_table(cv)
    assert len(t) == 1
    assert t["obs"].iloc[0] == pytest.approx(0.5)  # per sample it would be 0.1
    assert t["n_trials"].iloc[0] == pytest.approx(2)
    assert dv_eval.calibration_error(t) == pytest.approx(0.4)


def test_evaluate_stage_panel(cv_and_coefs, tmp_path):
    cv, coefs = cv_and_coefs
    summary = dv_eval.evaluate(cv, coefs, tmp_path, [0.7, 0.9], sessions=_sessions(cv))
    assert (tmp_path / "figure9_accuracy_by_stage.png").is_file()
    assert "median_session_accuracy_dual_occlusion" in summary
    assert "median_session_accuracy_multi_occlusion" in summary


def test_evaluate_trial_shape_panel(cv_and_coefs, tmp_path):
    cv, coefs = cv_and_coefs
    cv = cv.copy()
    # mark one trial per session as wandering
    first_trial = cv.groupby("dataset")["trial"].transform("min")
    cv["is_j_shaped"] = cv["trial"] != first_trial
    summary = dv_eval.evaluate(cv, coefs, tmp_path, [0.7, 0.8])
    assert (tmp_path / "figure10_accuracy_by_trial_shape.png").is_file()
    assert summary["frac_wandering_trials"] == pytest.approx(
        cv["dataset"].nunique() / cv.groupby(["dataset", "trial"]).ngroups
    )
    assert {"cv_accuracy_J-shaped", "cv_accuracy_wandering"} <= set(summary)
    table = dv_eval.trigger_by_shape(dv_eval.add_trial_columns(cv), [0.7])
    assert set(table["trial_shape"]) == {"J-shaped", "wandering"}
    assert (table["frac_reached"].between(0, 1)).all()


def _report_df():
    """Synthetic sessions with J-shaped and wandering trials, two apertures."""
    df = _eval_df(n_mice=2, n_sessions=2, n_trials=15)
    # one wandering trial per session: long and back and forth, last trial
    rows = []
    for ds in df["dataset"].unique():
        last = df.loc[df["dataset"] == ds, "trial"].max()
        t = df[(df["dataset"] == ds) & (df["trial"] == last)].iloc[0]
        k = np.arange(350)
        rows.append(
            pd.DataFrame(
                {
                    "dataset": ds,
                    "aperture": t["aperture"],
                    "trial": last + 1,
                    "time_elapsed": 5 * (last + 1) + 0.02 * k,
                    "x": 12 * np.sin(k / 12),
                    "y": -20 + 4 * np.sin(k / 30),
                    "head_dir": (k * 3.0) % 360,
                    "iti": 0.0,
                    "object_on_left": 1,
                    "trial_left_choice": 0,
                }
            )
        )
    return pd.concat([df, *rows], ignore_index=True)


def test_report_panels_and_stats(tmp_path, capsys):
    df = _report_df()
    feats = dv_model.add_trial_shapes(
        dv_model.build_dv_features(df), dv_model.trial_shapes(df)
    )
    assert (~feats["is_j_shaped"]).any()
    cv, _, _ = dv_model.cross_validate(feats, jshaped_only=True)
    data = dv_eval.make_report(cv, df, tmp_path)
    for name, _, _ in dv_eval.PANELS:
        assert (tmp_path / f"{name}.png").is_file(), name
        assert (tmp_path / f"{name}.svg").is_file(), name
    assert (tmp_path / "overview_live_dv_report.png").is_file()
    out = capsys.readouterr().out
    assert "minimal detectable effects" in out
    # trigger events: fired samples respect threshold and gate
    events = data["events"]
    probe = dv_eval.load_probe_config()  # probe task YAML
    assert set(data["thresholds"]) >= set(probe["thresholds"])
    fired = events[events["t_0.6"].notna()]
    assert (fired["y_0.6"] >= data["back_y"]).all()
    assert (fired["t_0.6"] >= fired["t_onset"]).all()
    # onset is the trial's first sample, not the first one with a velocity
    first = df[df["iti"] == 0].groupby(["dataset", "trial"])["time_elapsed"].min()
    onset = events.set_index(["dataset", "trial"])["t_onset"]
    np.testing.assert_allclose(onset, first.loc[onset.index])
    # change of mind: fired toward the target, reported the other side
    assert (fired["other_side_0.6"] == ~fired["correct"]).all()
    assert data["other_side"]["value"].between(0, 1).all()
    budget = data["budget"]
    assert set(budget["rate"]) == {0.10, probe["probe_prob"]}
    assert set(budget["aperture"]) == set(probe["apertures"])
    # no unveil at or above probe_unveil_below_aperture
    unveil = budget[budget["type"] == "unveil"]
    assert (unveil["aperture"] < probe["unveil_below_aperture"]).all()
    j = data["events_j"]
    for _, row in budget.iterrows():
        g = j[j["dataset"] == row["dataset"]]
        reach = g[f"t_{row['threshold']}"].notna().mean()
        allowed = dv_eval.conditions_at(probe, row["aperture"])
        expected = 250 / len(probe["apertures"]) * row["rate"] * reach / len(allowed)
        assert row["per_aperture"] == pytest.approx(expected)
    # redraw from the saved data
    saved = pd.read_pickle(tmp_path / "report_data.pkl")
    dv_eval.plot_report(saved, tmp_path / "redraw")
    assert (tmp_path / "redraw" / "overview_live_dv_report.png").is_file()


def test_lagged_short_trial():
    a = np.arange(3.0)
    assert np.isnan(dv_eval._lagged(a, 5)).all()
    np.testing.assert_array_equal(dv_eval._lagged(a, 1)[1:], [0.0, 1.0])


def test_mde_proportion():
    # more probes -> smaller detectable effect, always above baseline
    a = dv_eval._mde_proportion(0.05, 20)
    b = dv_eval._mde_proportion(0.05, 200)
    assert 0.05 < b < a <= 1
    assert np.isnan(dv_eval._mde_proportion(0.05, 0))


def test_script_from_cache_end_to_end(tmp_path):
    script = _load_script()
    cache = tmp_path / "training_data.pkl"
    df = _eval_df()
    script.save_cache(
        cache, df, [(-9.0, 9.0, -10.0, -2.0)], _sessions(df), {"database": "test"}
    )
    rig_copy = tmp_path / "rig" / "mouse_task" / "models" / "live_dv.npz"
    out = tmp_path / "out"
    script.main(
        [
            "--from-cache",
            str(cache),
            "--out-dir",
            str(out),
            "--copy-to",
            str(rig_copy),
        ]
    )
    assert (out / "live_dv.npz").is_file()
    assert len(list(out.glob("live_dv_*.npz"))) == 1
    assert len(list(out.glob("eval_*/figure*.png"))) == len(FIGURES) + 2
    assert len(list(out.glob("eval_*/report/report*.png"))) == len(dv_eval.PANELS)
    with np.load(rig_copy) as m:
        for key in [
            "coef",
            "intercept",
            "scaler_mean",
            "scaler_scale",
            "feature_names",
            "unity_arena_size",
            "physical_arena_size",
            "velocity_window_s",
            "cv_auc",
            "training_data",
            "selection",
        ]:
            assert key in m.files, key
        assert list(m["unity_arena_size"]) == [-9.0, 9.0, -10.0, -2.0]


class _FakeRel:
    def __init__(self, rows, key=None):
        self.rows, self.key = rows, key

    def __and__(self, key):
        return _FakeRel(self.rows, key["dataset"])

    def __bool__(self):
        return self.key in self.rows

    def fetch1(self, *names):
        row = self.rows[self.key]
        return tuple(row[n] for n in names)


def test_fetch_dataframes_skips_missing_and_empty():
    df = _eval_df(n_mice=1, n_sessions=1, n_trials=2)
    columns = dv_model.DATAFRAME_COLUMNS + dv_model.OPTIONAL_COLUMNS
    good = {c: df[c].tolist() for c in columns if c != "dataset"}
    interp = {
        "unity_arena_size_x_min": 9,
        "unity_arena_size_z_max": -10,
        "unity_arena_size_z_min": -2,
        "physical_arena_size": 27,
    }
    rows = {
        "A_2025-01-01_1": {**good, "interpolation": interp},
        "B_2025-01-01_1": {**good, "time_elapsed": None, "interpolation": interp},
        # aperture is optional: an empty one does not skip the session
        "D_2025-01-01_1": {**good, "aperture": None, "interpolation": interp},
    }

    class Modules(dict):
        pass

    modules = {"base_analysis": type("BA", (), {"DataFrame": _FakeRel(rows)})}
    out, arenas, skipped = dv_model.fetch_dataframes(
        modules,
        ["A_2025-01-01_1", "B_2025-01-01_1", "C_2025-01-01_1", "D_2025-01-01_1"],
    )
    assert set(out["dataset"]) == {"A_2025-01-01_1", "D_2025-01-01_1"}
    assert len(out) == 2 * len(df)
    assert out.loc[out["dataset"] == "A_2025-01-01_1", "aperture"].notna().all()
    assert out.loc[out["dataset"] == "D_2025-01-01_1", "aperture"].isna().all()
    assert arenas == [(-9.0, 9.0, -10.0, -2.0)]
    assert set(skipped) == {"B_2025-01-01_1", "C_2025-01-01_1"}


def test_load_credentials(tmp_path, monkeypatch):
    script = _load_script()
    for k in ("DJ_HOST", "DJ_USER", "DJ_PWD"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env-aws"
    env.write_text("# comment\nDJ_HOST=db.example:3306\nDJ_USER=reader\nDJ_PWD='x'\n")
    script.load_credentials(aws=True, env_file=env)
    import os

    assert os.environ["DJ_HOST"] == "db.example:3306"
    assert os.environ["DJ_PWD"] == "x"
    monkeypatch.setattr(script, "HERE", tmp_path / "nowhere")
    with pytest.raises(SystemExit):
        script.load_credentials(aws=True)


def test_dry_run_lists_sessions_without_fetching(tmp_path, monkeypatch, capsys):
    script = _load_script()
    df = _eval_df()
    monkeypatch.setattr(script, "load_credentials", lambda *a: None)
    monkeypatch.setattr(script.dv_model, "connect_readonly", lambda: {})
    monkeypatch.setattr(
        script.dv_model, "select_sessions", lambda *a, **k: _sessions(df)
    )

    def no_fetch(*a, **k):
        raise AssertionError("dry run must not fetch data")

    monkeypatch.setattr(script.dv_model, "fetch_dataframes", no_fetch)
    script.main(["--aws", "--dry-run", "--out-dir", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    assert "4 sessions, 2 mice" in printed
    assert not (tmp_path / "out").exists()
