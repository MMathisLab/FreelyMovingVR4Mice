"""Unit tests for analysis/object_geometry.py (pure geometry, no data)."""

import numpy as np
import pandas as pd
import pytest

import object_geometry as sg

DEFAULT_ARENA = sg.ArenaMap([-9.0, 9.0, -10.0, -2.0])  # the rig default


class TestRangeBearing:
    def test_bearing_is_positive_to_the_right_of_the_gaze(self):
        # Facing the screen (heading 0, +y)
        distance, bearing = sg.range_bearing(0, 0, 0, [0, 10, -10, 0], [10, 10, 0, -10])
        assert bearing.tolist() == pytest.approx([0, 45, -90, -180])
        assert distance.tolist() == pytest.approx([10, np.hypot(10, 10), 10, 10])

    def test_turning_left_moves_sites_to_the_right(self):
        # heading_dir convention: positive = turned left, toward -x
        _, bearing = sg.range_bearing(0, 0, 90, [-10, 0], [0, 10])
        assert bearing.tolist() == pytest.approx([0, 90])

    def test_bearing_wraps_into_half_open_range(self):
        _, bearing = sg.range_bearing(0, 0, 170, 10, -10)  # 135 + 170 = 305
        assert bearing == pytest.approx(-55)
        assert sg.wrap_deg(180) == -180


class TestArenaMap:
    def test_default_map_matches_the_rig_scales(self):
        assert DEFAULT_ARENA.cm_per_x == pytest.approx(3)
        assert DEFAULT_ARENA.cm_per_z == pytest.approx(6.75)
        # The screen (Unity z = -2) is at y = 27 cm; the arena centre at 0
        assert DEFAULT_ARENA.to_arena(0, -2) == pytest.approx((0, 27))
        assert DEFAULT_ARENA.to_unity(0, 0) == pytest.approx((0, -6))

    def test_contrast_task_objects_land_behind_the_screen(self):
        x, y = DEFAULT_ARENA.to_arena([-4, 4], [3, 3])
        assert x.tolist() == pytest.approx([-12, 12])
        assert y.tolist() == pytest.approx([60.75, 60.75])
        # Shape tasks: spread 3, distance 4
        assert DEFAULT_ARENA.to_arena(3, 4) == pytest.approx((9, 67.5))

    def test_round_trip(self):
        x, y = np.array([-20.0, 3.5, 26.0]), np.array([-25.0, 0.0, 40.0])
        assert np.allclose(
            DEFAULT_ARENA.to_arena(*DEFAULT_ARENA.to_unity(x, y)), (x, y)
        )

    def test_heading_follows_the_anisotropic_scales(self):
        unity = DEFAULT_ARENA.heading_to_unity([0, 90, -90, 45])
        # 45 deg in cm: 1 cm along x is 1/3 unit, along y 1/6.75 unit
        expected_45 = np.rad2deg(np.arctan2(1 / 3, 1 / 6.75))
        assert unity.tolist() == pytest.approx([0, 90, -90, expected_45])

    def test_degenerate_bounds_are_refused(self):
        with pytest.raises(ValueError, match="Degenerate"):
            sg.ArenaMap([0, 0, -10, -2])


class TestSites:
    def test_objects_and_edges_per_trial(self):
        sites = sg.unity_sites(
            spread=4.0,
            object_z=[3, 3, 3],
            aperture=[4.3, 12.0, 8.0],
            slit_depth=[0.2, 0.2, 0.4],
            occlusion_type=[1, 1, 1],
        )
        assert sites["left_object"][0].tolist() == [-4, -4, -4]
        assert sites["right_object"][1].tolist() == [3, 3, 3]
        assert sites["right_edge"][0].tolist() == pytest.approx([2.15, 6, 4])
        assert sites["left_edge"][0].tolist() == pytest.approx([-2.15, -6, -4])
        assert sites["left_edge"][1].tolist() == pytest.approx([0.1, 0.1, 0.2])

    def test_trials_without_slit_walls_have_no_edges(self):
        sites = sg.unity_sites(4.0, 3, 4.3, 0.2, [0, np.nan, 1])
        for name in sg.EDGE_SITES:
            ux, uz = sites[name]
            assert np.isnan(ux[:2]).all() and np.isnan(uz[:2]).all()
            assert np.isfinite(ux[2]) and np.isfinite(uz[2])

    def test_central_wall_trials_have_the_same_slit_edges(self):
        # Unity draws the slit walls for every non-zero occlusion type
        sites = sg.unity_sites(4.0, 3, 4.3, 0.2, [1, 2])
        assert sites["left_edge"][0].tolist() == pytest.approx([-2.15, -2.15])
        assert sites["right_edge"][0].tolist() == pytest.approx([2.15, 2.15])
        assert sites["right_edge"][1].tolist() == pytest.approx([0.1, 0.1])

    def test_describe_sites_in_both_frames(self):
        sites = sg.unity_sites(4.0, 3.0, 4.3, 0.2, 1)
        sites = {k: (np.full(2, ux), np.full(2, uz)) for k, (ux, uz) in sites.items()}
        # Mouse at x = -12 cm (Unity -4), facing the screen: the left object
        # is straight ahead; the second sample has no pose
        out = sg.describe_sites(
            np.array([-12.0, np.nan]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            sites,
            {"left_port": (-19.0, 19.5), "right_port": (19.0, 16.6)},
            DEFAULT_ARENA,
        )
        assert out["left_object_bearing_deg"][0] == pytest.approx(0)
        assert out["left_object_bearing_unity_deg"][0] == pytest.approx(0)
        assert out["left_object_distance_cm"][0] == pytest.approx(60.75)
        assert out["left_object_distance_unity"][0] == pytest.approx(60.75 / 6.75)
        # The right object is to the right, 24 cm across = 8 Unity units
        assert out["right_object_bearing_deg"][0] > 0
        assert out["right_object_distance_unity"][0] == pytest.approx(np.hypot(8, 9))
        assert out["left_port_bearing_deg"][0] == pytest.approx(
            np.rad2deg(np.arctan2(-7, 19.5))
        )
        assert "left_port_distance_unity" not in out
        assert all(np.isnan(v[1]) for v in out.values())


def test_assign_roles_follows_the_target_side():
    df = pd.DataFrame(
        {
            "target_left": [1, 0, np.nan],
            "left_object_distance_cm": [1.0, 2.0, 3.0],
            "right_object_distance_cm": [10.0, 20.0, 30.0],
            "left_only": [0, 0, 0],
        }
    )
    out = sg.assign_roles(df)
    assert out["target_object_distance_cm"].tolist()[:2] == [1, 20]
    assert out["distractor_object_distance_cm"].tolist()[:2] == [10, 2]
    assert np.isnan(out["target_object_distance_cm"].iloc[2])
    assert "target_only" not in out and "target_object_distance_cm" not in df


def test_trial_values_use_active_steps_and_report_mixed_trials():
    trial = [1, 1, 1, 2, 2, 2, 3, 3]
    value = [1, 1, 0, 0, 1, 0, np.nan, np.nan]
    active = np.array([1, 1, 0, 1, 1, 1, 1, 1], dtype=bool)  # step 3: ITI
    values, mixed = sg.trial_values(trial, value, active)
    assert values == {1: 1.0, 2: 0.0}  # trial 3: no finite value
    assert mixed == [2]
