"""Unit tests for the trial-sample helpers of analysis/mouse_vision_filter.py."""

import numpy as np
import pytest

import mouse_vision_filter as mv

SCREEN = mv.ScreenGeometry(width_px=316, height_px=237)
PARAMS = mv.MouseVisionParams(mask_dilate_deg=0)
CALIB = mv.DisplayCalibration()
LABELS = {"t": 1, "d": 2}
FULL_FIELD = mv.AngularGrid(-150, 150, -60, 85, 0.25)


def _scene():
    """Grey panel with a bright target (label 1) and a dark distractor (label 2)."""
    rgb = np.full((237, 316, 3), 90, dtype=np.uint8)
    labels = np.zeros((237, 316), dtype=np.uint8)
    for value, color, rows, cols in (
        (1, 240, slice(100, 150), slice(60, 110)),
        (2, 30, slice(110, 160), slice(200, 240)),
    ):
        rgb[rows, cols] = color
        labels[rows, cols] = value
    return rgb, labels


class _Segment:
    """Picklable segmentation stand-in returning fixed labels."""

    def __init__(self, labels):
        self.labels = labels

    def __call__(self, rgb):
        return self.labels


def _measure(eye, heading, rgb=None, labels=None, object_labels=LABELS, **options):
    scene_rgb, scene_labels = _scene()
    rgb = scene_rgb if rgb is None else rgb
    labels = scene_labels if labels is None else labels
    return mv.measure_sample(
        (rgb, np.asarray(eye, dtype=float), heading),
        segment=_Segment(labels),
        object_labels=object_labels,
        screen=SCREEN,
        calib=CALIB,
        params=PARAMS,
        **options,
    )


def _rectangle_solid_angle_deg2(x0, x1, z0, z1, distance):
    """Solid angle of a plane rectangle, coordinates relative to the eye's foot."""

    def corner(x, z):
        return np.arctan(x * z / (distance * np.sqrt(x**2 + z**2 + distance**2)))

    sr = corner(x1, z1) - corner(x0, z1) - corner(x1, z0) + corner(x0, z0)
    return sr * (180 / np.pi) ** 2


def test_turning_left_puts_the_screen_on_the_right():
    # heading_dir convention: 0 toward the screen, positive to the left
    grid = mv.screen_grid((0, 200, 15), 60, SCREEN)
    assert grid.az_min_deg > 0
    _, heading = mv.estimate_eye_position((-10, 200), (0, 200))  # nose to -x
    assert heading == pytest.approx(90)
    _, heading = mv.estimate_eye_position((0, 190), (0, 200))  # nose to screen
    assert heading == pytest.approx(0)


def test_rig_eye_position_measures_distance_from_the_screen():
    eye = mv.rig_eye_position([10.0, -5.0], [7.0, 27.0])
    assert np.allclose(eye, [[100, 200, 15], [-50, 0, 15]])


@pytest.mark.parametrize(
    "eye, heading",
    [
        ((0, 200, 15), 0),
        ((100, 80, 15), 40),
        ((-150, 300, 15), -110),
        ((0, 150, 15), 170),  # screen at the edges of the field, behind the head
        ((200, 30, 15), 0),
    ],
)
def test_cropped_grid_matches_the_full_field(eye, heading):
    rgb, labels = _scene()
    row = _measure(eye, heading)
    masks = {p: labels == v for p, v in LABELS.items()}
    full = mv.mouse_vision_filter(
        rgb, eye, heading, masks, SCREEN, CALIB, PARAMS, FULL_FIELD
    )["descriptors"]
    for p in LABELS:
        # Same grid nodes on the screen, so the same areas
        assert row[f"{p}_visible_deg2"] == pytest.approx(full[p]["visible_deg2"])
        assert row[f"{p}_peak"] == pytest.approx(full[p]["peak_abs_response"], rel=0.01)


def test_grid_covers_the_screen_and_stops_at_the_field():
    grid = mv.screen_grid((0, 200, 15), 0, SCREEN)
    half_width = np.rad2deg(np.arctan(270 / 200))
    assert grid.az_min_deg <= -half_width and grid.az_max_deg >= half_width
    assert grid.el_max_deg >= np.rad2deg(np.arctan((316.5 - 15) / 200))
    assert grid.az_min_deg % 0.25 == 0 and grid.el_max_deg % 0.25 == 0
    turned = mv.screen_grid((0, 200, 15), 120, SCREEN)
    assert turned.az_max_deg == 150  # turned left: the right of the field is cut


def test_screen_behind_the_head_is_not_seen():
    # 4 m away the screen spans ~8 deg, all inside the 60 deg blind sector
    assert mv.screen_grid((0, 4000, 15), 180, SCREEN) is None
    row = _measure((0, 4000, 15), 180)
    for p in LABELS:
        assert row[f"{p}_visible_deg2"] == row[f"{p}_peak"] == 0
        # Still on the screen, only out of view
        assert row[f"{p}_screen_deg2"] > 0


def test_areas_match_the_exact_solid_angle():
    eye = np.array([0.0, 200.0, 15.0])
    row = _measure(eye, 0)
    # Target pixels 60-110 (columns) and 100-150 (rows) of the 316x237 panel
    x0, x1 = (np.array([60, 110]) / 316 - 0.5) * 540
    z1, z0 = 316.5 - np.array([100, 150]) / 237 * 316.5
    exact = _rectangle_solid_angle_deg2(x0, x1, z0 - eye[2], z1 - eye[2], eye[1])
    assert row["t_visible_deg2"] == pytest.approx(exact, rel=0.02)
    # All in view: the same grid nodes, so the same area
    assert row["t_screen_deg2"] == pytest.approx(row["t_visible_deg2"], rel=1e-9)


@pytest.mark.parametrize(
    "eye, heading",
    [
        ((0, 200, 15), 0),
        ((0, 200, 15), 120),  # the right of the screen beyond the field
        ((0, 150, 15), 170),  # screen at the field edges, behind the head
        ((-150, 300, 15), -150),
        ((0, 4000, 15), 180),  # out of view
    ],
)
def test_screen_area_does_not_depend_on_the_gaze(eye, heading):
    row, ahead = _measure(eye, heading), _measure(eye, 0)
    for p in LABELS:
        # Nodes turn with the head: the same area up to the grid resolution
        assert row[f"{p}_screen_deg2"] == pytest.approx(
            ahead[f"{p}_screen_deg2"], rel=0.02
        )
        assert row[f"{p}_visible_deg2"] <= row[f"{p}_screen_deg2"] * (1 + 1e-9)


def test_turning_away_moves_an_object_out_of_view():
    # Turned left by 120 deg, the field ends 30 deg right of the screen
    # normal: the target (left, 22-40 deg) stays in view, the distractor
    # (right, 20-35 deg) is partly beyond the field
    row = _measure((0, 200, 15), 120)
    assert row["t_visible_deg2"] == pytest.approx(row["t_screen_deg2"], rel=1e-9)
    assert 0 < row["d_visible_deg2"] < 0.9 * row["d_screen_deg2"]


def test_elevation_limit_cuts_the_top_of_a_near_screen():
    # 2 cm from the screen, its top is at atan(301.5 / 20) = 86 deg
    rgb = np.full((237, 316, 3), 90, dtype=np.uint8)
    labels = np.zeros((237, 316), dtype=np.uint8)
    rgb[:20, 140:180], labels[:20, 140:180] = 240, 1  # top edge, centre
    rgb[150:170, 140:180], labels[150:170, 140:180] = 30, 2  # below 85 deg
    eye = (0, 20, 15)
    cut = _measure(eye, 0, rgb=rgb, labels=labels)
    whole = _measure(eye, 0, rgb=rgb, labels=labels, field_elevation_deg=(-90, 90))
    assert 0 < cut["t_visible_deg2"] < cut["t_screen_deg2"]
    assert whole["t_visible_deg2"] == pytest.approx(cut["t_screen_deg2"], rel=1e-9)
    assert cut["d_visible_deg2"] == pytest.approx(cut["d_screen_deg2"], rel=1e-9)


def test_nearer_eye_sees_a_larger_object():
    # Less than the on-axis 1/distance^2: near, the object is seen obliquely
    far, near = _measure((0, 300, 15), 0), _measure((0, 100, 15), 0)
    assert near["t_visible_deg2"] > 1.5 * far["t_visible_deg2"]


def test_peak_grows_with_object_contrast():
    rgb, labels = _scene()
    faint = rgb.copy()
    faint[labels == 1] = 110
    strong, weak = _measure((0, 200, 15), 0), _measure((0, 200, 15), 0, rgb=faint)
    assert strong["t_peak"] > 2 * weak["t_peak"] > 0


def test_absent_objects_are_zero():
    rgb, labels = _scene()
    row = _measure((0, 200, 15), 0, object_labels={"t": 1, "d": None})
    assert row["t_visible_deg2"] > 0
    assert row["d_screen_deg2"] == row["d_visible_deg2"] == row["d_peak"] == 0
    hidden = _measure((0, 200, 15), 0, labels=np.where(labels == 2, 0, labels))
    assert hidden["d_screen_deg2"] == hidden["d_visible_deg2"] == 0
    assert hidden["d_peak"] == 0


def test_cropping_requires_no_screen_border_contrast():
    rgb, labels = _scene()
    for params in (
        mv.MouseVisionParams(mask_dilate_deg=0, surround_luminance=0.05),
        mv.MouseVisionParams(mask_dilate_deg=0, adapt_sigma_deg=10.0),
    ):
        with pytest.raises(ValueError, match="surround_luminance=None"):
            mv.measure_sample(
                (rgb, np.array([0.0, 200.0, 15.0]), 0.0),
                segment=_Segment(labels),
                object_labels=LABELS,
                screen=SCREEN,
                calib=CALIB,
                params=params,
            )


def _describe(frame_ids, eyes, headings, frame_workers=1):
    rgb, labels = _scene()
    decoded = []

    def read_panels(ids):
        for frame_id in ids:
            decoded.append(int(frame_id))
            yield rgb

    out = mv.describe_samples(
        read_panels,
        frame_ids,
        eyes,
        headings,
        segment=_Segment(labels),
        object_labels=LABELS,
        screen=SCREEN,
        frame_workers=frame_workers,
    )
    return out, decoded


def test_samples_without_a_frame_or_pose_are_nan():
    eyes = [[0, 200, 15], [0, 200, 15], [0, np.nan, 15], [0, -10, 15], [0, 300, 15]]
    out, decoded = _describe([5, -1, 6, 6, 3], eyes, [0, 0, 0, 0, np.nan])
    assert sorted(out) == [
        f"{p}_{c}" for p in "dt" for c in ("peak", "screen_deg2", "visible_deg2")
    ]
    assert np.isfinite(out["t_visible_deg2"]).tolist() == [True] + [False] * 4
    assert decoded == [5]


def test_samples_sharing_a_frame_read_it_once_and_keep_their_pose():
    out, decoded = _describe(
        [7, 2, 7], [[0, 300, 15], [0, 200, 15], [0, 100, 15]], [0, 0, 0]
    )
    assert decoded == [2, 7]
    expected = [
        _measure(eye, 0)["t_visible_deg2"]
        for eye in ((0, 300, 15), (0, 200, 15), (0, 100, 15))
    ]
    assert out["t_visible_deg2"] == pytest.approx(expected)


def test_worker_processes_match_serial():
    frame_ids = [3, 1, 2, 1]
    eyes = [[0, 300, 15], [50, 200, 15], [-50, 120, 15], [0, 90, 15]]
    headings = [0, 20, -30, 10]
    serial, _ = _describe(frame_ids, eyes, headings)
    parallel, _ = _describe(frame_ids, eyes, headings, frame_workers=2)
    for column, values in serial.items():
        assert parallel[column] == pytest.approx(values)
