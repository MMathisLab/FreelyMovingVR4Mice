# Description: Unit tests for closed-loop probe trials.
#
# Covers the numpy live decision-variable model (mouse_task/live_dv.py) and the
# probe scheduling / triggering logic in ActiveSensingTask. No Unity, DLC or
# Teensy needed: process_config is mocked, use_dlc=False, and the ML-Agents
# side channel is replaced by a MagicMock.

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import mouse_task
from mouse_task.live_dv import (
    FEATURE_NAMES,
    LiveDVModel,
    proba_target,
    unity_to_physical,
)

_MOCK_CONFIG = {"ar_env_unity_absolute_path": "mock_path"}
_ARENA = (-9, 9, -10, -2)


def _model_arrays(**overrides):
    n = len(FEATURE_NAMES)
    arrays = dict(
        coef=np.array([1.5, 0.3, 0.2, 0.0, 0.0, 0.0]),
        intercept=np.array(0.1),
        scaler_mean=np.zeros(n),
        scaler_scale=np.full(n, 10.0),
        feature_names=np.array(FEATURE_NAMES),
        unity_arena_size=np.array(_ARENA, dtype=float),
        physical_arena_size=np.array(27.0),
        velocity_window_s=np.array(0.02),
    )
    arrays.update(overrides)
    return arrays


def _write_model(path, **overrides):
    np.savez(path, **_model_arrays(**overrides))
    return path


class TestLiveDVModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _write_model(os.path.join(self.tmp.name, "dv.npz"))
        self.model = LiveDVModel.load(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unity_to_physical_matches_pipeline_mapping(self):
        # create_data_frame: x [-9, 9] -> [-27, 27]; z [-10, -2] -> [-27, 27]
        self.assertEqual(unity_to_physical(-9, -10, _ARENA), (-27.0, -27.0))
        self.assertEqual(unity_to_physical(9, -2, _ARENA), (27.0, 27.0))
        self.assertEqual(unity_to_physical(0, -6, _ARENA), (0.0, 0.0))

    def test_predict_proba_is_standardized_logistic(self):
        feats = np.array([5.0, 10.0, 3.0, -2.0, 0.5, 0.5])
        a = _model_arrays()
        z = (feats - a["scaler_mean"]) / a["scaler_scale"]
        expected = 1 / (1 + np.exp(-(z @ a["coef"] + 0.1)))
        self.assertAlmostEqual(float(self.model.predict_proba(feats)), expected)

    def test_needs_previous_timepoint(self):
        m = self.model
        m.reset()
        self.assertTrue(np.isnan(m.update(0.00, 0, -6, 0)))  # no previous sample
        self.assertTrue(np.isnan(m.update(0.01, 0, -6, 0)))  # < velocity window
        self.assertTrue(np.isfinite(m.update(0.02, 0, -6, 0)))
        m.reset()  # velocity never crosses trials
        self.assertTrue(np.isnan(m.update(0.04, 0, -6, 0)))

    def test_long_window_starts_from_trial_onset(self):
        # 60 ms window: DV from 20 ms, velocity from the trial's first sample
        # until 60 ms of history exist (same rule as build_dv_features)
        path = _write_model(
            os.path.join(self.tmp.name, "dv60.npz"), velocity_window_s=np.array(0.06)
        )
        m = LiveDVModel.load(path)
        m.reset()
        xu = np.arange(6.0) ** 2 / 10  # unity x
        t = 0.02 * np.arange(6)
        x = np.array([unity_to_physical(v, -6, _ARENA)[0] for v in xu])
        self.assertTrue(np.isnan(m.update(t[0], xu[0], -6, 0)))
        expected = [
            (x[1] - x[0]) / 0.02,
            (x[2] - x[0]) / 0.04,
            (x[3] - x[0]) / 0.06,
            (x[4] - x[1]) / 0.06,
            (x[5] - x[2]) / 0.06,
        ]
        for k in range(1, 6):
            p = m.update(t[k], xu[k], -6, 0)
            feats = m.features(x[k], 0.0, expected[k - 1], 0.0, 0)
            self.assertAlmostEqual(p, float(m.predict_proba(feats)))

    def test_current_pose_and_velocity(self):
        m = self.model
        m.reset()
        m.update(0.00, 0.0, -6, 0)
        p = m.update(0.02, 1.0, -4, 0)  # +3 physical x, +13.5 physical y in 20 ms
        feats = m.features(3.0, 13.5, 150.0, 675.0, 0)
        self.assertAlmostEqual(p, float(m.predict_proba(feats)))

    def test_heading_wraps(self):
        f1 = self.model.features(0, 0, 0, 0, 359.0)
        f2 = self.model.features(0, 0, 0, 0, -1.0)
        np.testing.assert_allclose(f1, f2)

    def test_proba_target(self):
        self.assertAlmostEqual(proba_target(0.8, 1.0), 0.8)
        self.assertAlmostEqual(proba_target(0.8, 0.0), 0.2)

    def test_load_rejects_missing_keys(self):
        bad = os.path.join(self.tmp.name, "bad.npz")
        a = _model_arrays()
        a.pop("scaler_scale")
        np.savez(bad, **a)
        with self.assertRaises(KeyError):
            LiveDVModel.load(bad)

    def test_load_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            LiveDVModel.load(os.path.join(self.tmp.name, "nope.npz"))


class TestProbeTask(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _write_model(os.path.join(self.tmp.name, "dv.npz"))

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, factory=mouse_task.DiscWithOcclProbeTask, **kwargs):
        kwargs.setdefault("use_dlc", False)
        kwargs.setdefault("dv_model_path", self.path)
        with patch(
            "mouse_task.task_active_sensing.process_config", return_value=_MOCK_CONFIG
        ):
            task = factory(teensy=MagicMock(), **kwargs)
        task.channel = MagicMock()
        return task

    def test_probe_task_params_from_yaml(self):
        from mouse_task.helpers import load_task_config

        cfg = load_task_config("mouse_discrim_occluders_probe")
        task = self._build()
        self.assertEqual(task.probe_prob, cfg["probe_prob"])
        self.assertEqual(task.probe_types, cfg["probe_types"])
        expected = {t: cfg[f"probe_thresholds_{t}"] for t in cfg["probe_types"]}
        self.assertEqual(task.probe_thresholds, expected)
        self.assertEqual(
            task.probe_conditions,
            [(t, thr) for t in cfg["probe_types"] for thr in expected[t]],
        )
        self.assertEqual(task.probe_hold_s, cfg["probe_hold_s"])
        self.assertIsInstance(task.dv_model, LiveDVModel)
        inv = self._build(mouse_task.InvDiscOcclProbeTask)
        self.assertEqual(inv.target_selection_param, 3.0)

    def test_non_probe_task_defaults_from_common(self):
        import inspect

        sig = inspect.signature(mouse_task.DiscWithOccludersTask.__init__)
        self.assertEqual(sig.parameters["probe_prob"].default, 0.0)
        self.assertEqual(sig.parameters["dv_model_path"].default, "models/live_dv.npz")
        # probes off: the model is not loaded, even if the file does not exist
        task = self._build(
            mouse_task.DiscWithOccludersTask, dv_model_path="does/not/exist.npz"
        )
        self.assertEqual(task.probe_prob, 0.0)
        self.assertIsNone(task.dv_model)
        task.state = np.zeros(13)
        self.assertTrue(np.isnan(task._update_dv([0, -6, 0, 0])))

    def test_direct_construction_without_probe_params(self):
        from mouse_task.task_active_sensing import ActiveSensingTask, _PROBE_KEYS
        from mouse_task.helpers import load_task_config

        kwargs = load_task_config("mouse_discrim_occluders")
        for k in _PROBE_KEYS:
            kwargs.pop(k)
        kwargs["use_dlc"] = False
        with patch(
            "mouse_task.task_active_sensing.process_config", return_value=_MOCK_CONFIG
        ):
            task = ActiveSensingTask(teensy=MagicMock(), **kwargs)
        self.assertEqual(task.probe_prob, 0.0)

    def test_probe_without_model_raises(self):
        with self.assertRaises(ValueError):
            self._build(dv_model_path="")
        with self.assertRaises(FileNotFoundError):
            self._build(dv_model_path=os.path.join(self.tmp.name, "missing.npz"))

    def test_relative_model_path_from_package(self):
        from mouse_task import task_active_sensing as tas

        with patch.object(tas, "_PACKAGE_DIR", tas.pathlib.Path(self.tmp.name)):
            task = self._build(dv_model_path="dv.npz")
        self.assertIsInstance(task.dv_model, LiveDVModel)
        self.assertEqual(task.dv_model_path, os.path.join(self.tmp.name, "dv.npz"))

    def test_bad_probe_params_raise(self):
        with self.assertRaises(ValueError):
            self._build(probe_types=["flip"])
        with self.assertRaises(ValueError):
            self._build(probe_thresholds_switch=[0.4])  # P(target) must be > 0.5
        with self.assertRaises(ValueError):
            self._build(probe_thresholds_unveil=[1.0])
        with self.assertRaises(ValueError):
            self._build(probe_prob=1.5)

    def test_probe_draw_rate_and_balance(self):
        np.random.seed(0)
        task = self._build()
        n = 6000
        for _ in range(n):
            task._draw_probe()
        is_probe = np.array(task.trial_is_probe)
        self.assertAlmostEqual(is_probe.mean(), 0.15, delta=0.02)
        types = np.array(task.trial_probe_type)[is_probe]
        thr = np.array(task.trial_probe_threshold)[is_probe]
        # the task's conditions (from the YAML), drawn uniformly
        conditions = list(zip(types, thr))
        self.assertEqual(set(conditions), set(task.probe_conditions))
        for cond in set(conditions):
            self.assertAlmostEqual(
                conditions.count(cond) / len(conditions),
                1 / len(task.probe_conditions),
                delta=0.05,
            )
        self.assertTrue(
            np.all(np.isnan(np.array(task.trial_probe_threshold)[~is_probe]))
        )
        self.assertEqual(len(task.trial_object_on_left), n)
        # probe_event is cleared at every trial start
        task.channel.set_float_parameter.assert_called_with("probe_event", 0.0)

    def test_no_unveil_at_widest_aperture(self):
        np.random.seed(2)
        task = self._build()
        self.assertEqual(list(task.slit_sizes), [4.3, 12.0])  # probe task
        self.assertEqual(task.probe_unveil_below_aperture, 12.0)  # common.yaml
        n = 4000
        for slit in (4.3, 12.0):
            first = len(task.trial_is_probe)
            for _ in range(n):
                task._draw_probe(slit)
            is_probe = np.array(task.trial_is_probe[first:])
            # the probe rate does not depend on the aperture
            self.assertAlmostEqual(is_probe.mean(), task.probe_prob, delta=0.02)
            types = set(np.array(task.trial_probe_type[first:])[is_probe])
            if slit < 12.0:
                self.assertEqual(types, {"switch", "unveil"})
            else:  # all probe trials at the widest aperture are switches
                self.assertEqual(types, {"switch"})
        # only unveil allowed and a wide aperture -> no probe at all
        only_unveil = self._build(probe_types=["unveil"])
        for _ in range(200):
            only_unveil._draw_probe(12.0)
        self.assertFalse(any(only_unveil.trial_is_probe))

    def test_thresholds_per_type_and_types_subset(self):
        task = self._build(
            probe_types=["switch"],
            probe_thresholds_switch=[0.7],
            probe_thresholds_unveil=[0.6],
        )
        self.assertEqual(task.probe_conditions, [("switch", 0.7)])
        self.assertEqual(task.probe_thresholds, {"switch": [0.7]})
        np.random.seed(1)
        for _ in range(200):
            task._draw_probe()
        fired = np.array(task.trial_is_probe)
        self.assertTrue(fired.any())
        self.assertEqual(set(np.array(task.trial_probe_type)[fired]), {"switch"})
        self.assertEqual(set(np.array(task.trial_probe_threshold)[fired]), {0.7})

    def test_no_probe_when_prob_zero(self):
        task = self._build(mouse_task.DiscWithOccludersTask)
        for _ in range(100):
            task._draw_probe()
        self.assertFalse(any(task.trial_is_probe))

    def _run_trial(
        self, task, armed, ptype, thr, p_lefts, obj_left=1.0, iti=0.0, zs=None, hold=0.0
    ):
        """One trial, 20 ms steps; ``zs`` is the unity z per step (default -4:
        past the start box); ``hold`` is ``probe_hold_s`` (0: first sample)."""
        zs = [-4.0] * len(p_lefts) if zs is None else zs
        task.probe_hold_s = hold
        task.object_on_left = obj_left
        task._draw_probe()
        task._probe_armed = armed
        task.trial_is_probe[-1] = armed
        task._probe_type = ptype if armed else ""
        task._probe_threshold = thr if armed else np.nan
        task.trial_probe_type[-1] = task._probe_type
        task.trial_probe_threshold[-1] = task._probe_threshold
        task.channel.reset_mock()
        task.dv_model = MagicMock()
        task.dv_model.update.side_effect = list(p_lefts)
        task.state = np.array([0.0, 0.0, 0.0, 1.0, iti] + [0.0] * 8)
        for z in zs:
            task.step += 1
            task.cur_time = task.step * 0.02
            task._update_dv(np.array([[1.0, z, 10.0, 0.0]]))

    def _probe_calls(self, task):
        return [
            c
            for c in task.channel.set_float_parameter.call_args_list
            if c.args[0] == "probe_event"
        ]

    def test_fires_once_when_target_prob_reaches_threshold(self):
        task = self._build()
        self._run_trial(task, True, "unveil", 0.7, [np.nan, 0.55, 0.69, 0.71, 0.95])
        self.assertTrue(task.trial_probe_fired[-1])
        self.assertAlmostEqual(task.trial_probe_fired_proba[-1], 0.71)
        calls = self._probe_calls(task)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[1] % 10, 2)  # unveil code
        self.assertEqual(task.trial_probe_fired_x[-1], 1.0)  # current pose
        self.assertEqual(task.trial_probe_fired_z[-1], -4.0)
        task.dv_model.update.assert_called_with(task.cur_time, 1.0, -4.0, 10.0)

    def test_fires_after_hold(self):
        task = self._build()
        # 0.04 s hold = 3 samples at 20 ms: a 2-sample spike does not fire,
        # the 3rd consecutive sample above threshold does
        self._run_trial(
            task, True, "switch", 0.7, [0.8, 0.8, 0.6, 0.75, 0.72, 0.9, 0.95], hold=0.04
        )
        self.assertTrue(task.trial_probe_fired[-1])
        self.assertEqual(task.trial_probe_fired_step[-1], task.step - 1)
        self.assertAlmostEqual(task.trial_probe_fired_proba[-1], 0.9)
        self.assertEqual(len(self._probe_calls(task)), 1)
        # never held long enough -> no probe
        self._run_trial(task, True, "switch", 0.7, [0.8, 0.8, 0.6, 0.8, 0.8], hold=0.04)
        self.assertFalse(task.trial_probe_fired[-1])
        # the time behind the start box does not count toward the hold
        self._run_trial(
            task,
            True,
            "switch",
            0.7,
            [0.9, 0.9, 0.9, 0.9],
            zs=[-10.0, -8.0, -8.0, -8.0],
            hold=0.04,
        )
        self.assertTrue(task.trial_probe_fired[-1])
        self.assertEqual(task.trial_probe_fired_step[-1], task.step)

    def test_bad_hold_raises(self):
        with self.assertRaises(ValueError):
            self._build(probe_hold_s=-0.01)

    def test_no_fire_behind_start_box(self):
        task = self._build()
        self.assertEqual(task.start_box[2:4], [-9, -5])  # back edge z = -9
        # confident from the start: behind the box (z < -9) it cannot fire,
        # inside the box (z -9..-5) it can
        self._run_trial(
            task,
            True,
            "switch",
            0.7,
            [0.9, 0.95, 0.92, 0.9],
            zs=[-10.0, -9.5, -8.0, -4.0],
        )
        self.assertTrue(task.trial_probe_fired[-1])
        self.assertEqual(task.trial_probe_fired_z[-1], -8.0)  # inside the start box
        self.assertAlmostEqual(task.trial_probe_fired_proba[-1], 0.92)
        self.assertEqual(len(self._probe_calls(task)), 1)
        # the DV is still computed and logged behind the start box
        self.assertEqual(task.dv_proba_left[-4:], [0.9, 0.95, 0.92, 0.9])
        # the back edge itself counts as in the box
        self._run_trial(task, True, "unveil", 0.7, [0.99], zs=[-9.0])
        self.assertTrue(task.trial_probe_fired[-1])
        # always behind the start box -> never fires
        self._run_trial(task, True, "unveil", 0.7, [0.99] * 3, zs=[-12.0, -10.0, -9.1])
        self.assertFalse(task.trial_probe_fired[-1])

    def test_threshold_is_for_target_side(self):
        task = self._build()
        # target on the right: P(left) = 0.95 means P(target) = 0.05 -> no fire
        self._run_trial(task, True, "switch", 0.7, [0.95, 0.9], obj_left=0.0)
        self.assertFalse(task.trial_probe_fired[-1])
        # P(left) = 0.2 -> P(target) = 0.8 -> fire
        self._run_trial(task, True, "switch", 0.7, [0.4, 0.2], obj_left=0.0)
        self.assertTrue(task.trial_probe_fired[-1])
        self.assertAlmostEqual(task.trial_probe_fired_proba[-1], 0.8)
        self.assertEqual(self._probe_calls(task)[0].args[1] % 10, 1)  # switch

    def test_probe_event_values_unique_across_trials(self):
        task = self._build()
        values = []
        for _ in range(3):
            self._run_trial(task, True, "switch", 0.7, [0.9])
            values.append(self._probe_calls(task)[0].args[1])
        self.assertEqual(len(set(values)), 3)

    def test_no_fire_below_threshold_or_non_probe(self):
        task = self._build()
        self._run_trial(task, True, "switch", 0.8, [0.6, 0.75, 0.15])
        self.assertFalse(task.trial_probe_fired[-1])
        self._run_trial(task, False, "switch", 0.7, [0.99, 0.01])
        self.assertFalse(task.trial_probe_fired[-1])
        self.assertEqual(self._probe_calls(task), [])

    def test_dv_not_computed_during_iti(self):
        task = self._build()
        self._run_trial(task, True, "switch", 0.7, [0.99, 0.99], iti=1.0)
        task.dv_model.update.assert_not_called()
        self.assertFalse(task.trial_probe_fired[-1])
        self.assertTrue(np.all(np.isnan(task.dv_proba_left[-2:])))

    def test_dv_logged_every_step(self):
        task = self._build()
        self._run_trial(task, False, "", np.nan, [0.5, 0.6, np.nan])
        np.testing.assert_allclose(task.dv_proba_left[-3:], [0.5, 0.6, np.nan])


if __name__ == "__main__":
    unittest.main()
