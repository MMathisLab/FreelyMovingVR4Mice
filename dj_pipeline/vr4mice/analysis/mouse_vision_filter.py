"""
mouse_vision_filter.py

Approximate what a freely moving mouse could resolve of one rendered VR frame.

Pipeline (per frame):
  1. Screen pixel values -> luminance (gamma calibration).
  2. Re-project the physical screen into an eye-centred angular grid
     (azimuth/elevation relative to the head axis), using the eye position
     estimated from DLC keypoints and an assumed eye height.
  3. Luminance -> contrast relative to the adapting luminance.
  4. Filter with a band-pass contrast sensitivity function (CSF) in
     cycles/degree. Output is in "threshold units": |F| >= 1 means the local
     contrast at that location is above the mouse's detection threshold.
  5. Per-object descriptors (visible solid angle, area above threshold,
     contrast energy, binocular share, elevation), from object masks.

Main assumptions (all exposed as parameters):
  - Eye height is fixed (default 15 mm); gaze is horizontal along the head
    axis (eye movements in freely moving mice largely compensate head tilt).
  - A single "cyclopean" eye: the two eyes are ~1 cm apart, negligible
    parallax at screen distances of 10-40 cm. Binocular vs monocular is
    approximated by azimuth relative to the head axis.
  - Linear CSF filter (no contrast masking or other nonlinearities).
  - Screen treated as a Lambertian emitter (no luminance change with
    viewing angle).
  - Optical defocus is not modelled (mice barely accommodate and have a
    large depth of field; and in VR the light comes from the physical screen,
    so virtual depth does not change optical focus).

Arena convention (mm): x runs along the screen (increasing to the right as
seen by a mouse facing the screen), y is distance from the screen plane
(the mouse is at y > plane_y_mm), z is height above the floor.
heading_deg = 0 means the head axis points straight at the screen;
positive heading = turned toward the mouse's left (-x), the convention of
``OfflineKinematics.heading_dir``. Azimuth is positive to the right of the
head axis; elevation positive upward.

The second half of the module applies the filter to the trial samples of a
session (``describe_samples``, used by ``inputs_videos.MouseVisionSamples``):
rig pose to eye position, an angular grid fitted to the screen, and
per-object solid angle on the screen, the part of it inside the visual field
and the peak filtered response. A 32-frame pilot
(Xestia_2026-07-30_1, 2026-11-26) found that these two capture ~96% (target)
and ~98% (distractor) of the variance of the object's contrast energy on
held-out trials, so energy is not stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------


@dataclass
class ScreenGeometry:
    width_mm: float = 540.0
    height_mm: float = 316.5
    width_px: int = 1920  # set to your rendered frame size
    height_px: int = 1080
    bottom_z_mm: float = 0.0  # height of the screen's bottom edge above the floor
    center_x_mm: float = 0.0  # arena x of the screen's horizontal centre
    plane_y_mm: float = 0.0  # arena y of the screen plane


@dataclass
class DisplayCalibration:
    """Pixel value -> luminance (cd/m^2). Measure these on your screen."""

    max_luminance: float = 10.0  # luminance at pixel value max_value
    black_luminance: float = 0.05  # luminance at pixel value 0 (measure it)
    gamma: float = 2.2
    max_value: float = 255.0
    # Used only for RGB frames. Human luminance weights by default; mouse
    # weights differ (red is nearly invisible to mice). For achromatic
    # stimuli this does not matter.
    rgb_weights: Tuple[float, float, float] = (0.2126, 0.7152, 0.0722)

    def to_luminance(self, frame: np.ndarray) -> np.ndarray:
        v = np.asarray(frame, dtype=float)
        if v.ndim == 3:
            v = v[..., :3] @ np.asarray(self.rgb_weights, dtype=float)
        v = np.clip(v / self.max_value, 0.0, 1.0)
        return (
            self.black_luminance
            + (self.max_luminance - self.black_luminance) * v**self.gamma
        )


@dataclass
class AngularGrid:
    """Eye-centred grid (equirectangular). 0.25 deg/px gives Nyquist = 2 cpd,
    well above mouse acuity (~0.5 cpd), so it is fine enough and fast."""

    az_min_deg: float = -90.0
    az_max_deg: float = 90.0
    el_min_deg: float = -20.0
    el_max_deg: float = 75.0
    deg_per_px: float = 0.25

    def axes(self) -> Tuple[np.ndarray, np.ndarray]:
        az = np.arange(self.az_min_deg, self.az_max_deg + 1e-9, self.deg_per_px)
        el = np.arange(
            self.el_max_deg, self.el_min_deg - 1e-9, -self.deg_per_px
        )  # row 0 = top
        return az, el


@dataclass
class MouseVisionParams:
    # CSF (log-parabola). Literature at photopic levels: peak ~0.1 cpd,
    # cutoff ~0.5 cpd, peak sensitivity ~55 (1.8% threshold, Histed 2012).
    # At <=10 cd/m^2 expect lower values: run the analysis over a range.
    peak_cpd: float = 0.1
    cutoff_cpd: float = 0.4  # sensitivity = 1 (100% contrast just visible)
    peak_sensitivity: float = 20.0  # 1 / contrast threshold at the peak
    low_freq_floor: Optional[
        float
    ] = 0.5  # keep >= this fraction of peak below peak_cpd
    elevation_band_deg: Optional[
        float
    ] = 5.0  # correct azimuth compression with elevation; None = off

    # Adaptation: None = global mean luminance of the visible screen;
    # otherwise local mean with a Gaussian of this width (deg).
    adapt_sigma_deg: Optional[float] = None
    # Luminance assigned outside the screen. None = adapting mean (no edge at
    # the screen border). Set to your arena's luminance if you want the border.
    surround_luminance: Optional[float] = None

    # Optional weight on contrast as a function of elevation (deg), e.g. to
    # model lower sensitivity to green light in the UV-dominated upper field.
    elevation_weight: Optional[Callable[[np.ndarray], np.ndarray]] = None

    binocular_half_width_deg: float = 22.5  # binocular field ~40-50 deg
    # Dilate object masks before summing filtered contrast, because blur
    # spreads an object's signal beyond its outline. None = half a cycle at cutoff.
    mask_dilate_deg: Optional[float] = None


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def csf(f_cpd: np.ndarray, p: MouseVisionParams) -> np.ndarray:
    """Log-parabola contrast sensitivity, S(cutoff) = 1, S(0) = 0."""
    f = np.asarray(f_cpd, dtype=float)
    S = np.zeros_like(f)
    pos = f > 0
    log_smax = np.log10(p.peak_sensitivity)
    width = (np.log10(p.cutoff_cpd) - np.log10(p.peak_cpd)) / np.sqrt(log_smax)
    S[pos] = 10 ** (log_smax - ((np.log10(f[pos]) - np.log10(p.peak_cpd)) / width) ** 2)
    if p.low_freq_floor is not None:
        low = pos & (f < p.peak_cpd)
        S[low] = np.maximum(S[low], p.low_freq_floor * p.peak_sensitivity)
    return S


def estimate_eye_position(
    nose_xy, head_xy, eye_height_mm: float = 15.0, eye_behind_nose_mm: float = 10.0
) -> Tuple[np.ndarray, float]:
    """Cyclopean eye position and heading from two DLC keypoints (arena mm).

    head_xy: a point behind the nose on the head axis (e.g. midpoint between
    the ears, or a head-centre keypoint).
    Returns (eye_xyz_mm, heading_deg).
    """
    nose = np.asarray(nose_xy, dtype=float)
    head = np.asarray(head_xy, dtype=float)
    axis = nose - head
    n = np.linalg.norm(axis)
    if n == 0:
        raise ValueError("nose and head keypoints coincide")
    axis /= n
    eye_xy = nose - eye_behind_nose_mm * axis
    heading_deg = np.rad2deg(np.arctan2(-axis[0], -axis[1]))
    return np.array([eye_xy[0], eye_xy[1], eye_height_mm]), float(heading_deg)


def _ray_directions(AZ: np.ndarray, EL: np.ndarray, heading_deg: float) -> np.ndarray:
    heading = np.deg2rad(heading_deg)
    fwd = np.array([-np.sin(heading), -np.cos(heading), 0.0])
    right = np.array([-fwd[1], fwd[0], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    az, el = np.deg2rad(AZ), np.deg2rad(EL)
    ce = np.cos(el)
    return (
        (ce * np.cos(az))[..., None] * fwd
        + (ce * np.sin(az))[..., None] * right
        + np.sin(el)[..., None] * up
    )


def _screen_coordinates(eye: np.ndarray, D: np.ndarray, s: ScreenGeometry):
    dy = D[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (s.plane_y_mm - eye[1]) / dy
    hits = (dy < 0) & np.isfinite(t) & (t > 0)
    hit_distance = np.where(hits, t, 0.0)
    px = eye[0] + hit_distance * D[..., 0]
    pz = eye[2] + hit_distance * D[..., 2]
    col = (px - (s.center_x_mm - s.width_mm / 2)) / s.width_mm * s.width_px - 0.5
    row = (s.bottom_z_mm + s.height_mm - pz) / s.height_mm * s.height_px - 0.5
    on = (
        hits
        & (col >= -0.5)
        & (col <= s.width_px - 0.5)
        & (row >= -0.5)
        & (row <= s.height_px - 0.5)
    )
    return row, col, on, np.where(hits, t, np.nan)


def angular_projection(eye, heading_deg, screen, grid):
    """Return angular axes and the screen sample coordinates of each ray."""
    az, el = grid.axes()
    azimuth, elevation = np.meshgrid(az, el)
    rays = _ray_directions(azimuth, elevation, heading_deg)
    return az, el, *_screen_coordinates(np.asarray(eye, dtype=float), rays, screen)


def project_mask(mask, row, col, on):
    """Project a visible screen mask with nearest-neighbor sampling."""
    out = np.zeros(on.shape, dtype=bool)
    out[on] = (
        ndimage.map_coordinates(
            np.asarray(mask, dtype=np.uint8),
            [row[on], col[on]],
            order=0,
            mode="nearest",
        )
        != 0
    )
    return out


def _apply_csf(
    C: np.ndarray, el_axis: np.ndarray, deg_per_px: float, p: MouseVisionParams
) -> np.ndarray:
    pad = int(np.ceil(10.0 / deg_per_px))
    Cp = np.pad(C, pad, mode="constant")  # zero contrast around the grid
    ny, nx = Cp.shape
    FY, FX = np.meshgrid(
        np.fft.fftfreq(ny, d=deg_per_px),
        np.fft.rfftfreq(nx, d=deg_per_px),
        indexing="ij",
    )
    spec = np.fft.rfft2(Cp)

    if p.elevation_band_deg is None:
        out = np.fft.irfft2(spec * csf(np.hypot(FX, FY), p), s=Cp.shape)
        return out[pad:-pad, pad:-pad]

    # On an equirectangular grid one azimuth step spans deg_per_px * cos(el)
    # of true angle, so azimuthal frequencies are scaled by 1/cos(el).
    el_rows = np.concatenate(
        [
            el_axis[0] + deg_per_px * np.arange(pad, 0, -1),
            el_axis,
            el_axis[-1] - deg_per_px * np.arange(1, pad + 1),
        ]
    )
    step = p.elevation_band_deg
    c0 = np.floor(el_rows.min() / step) * step
    band = np.round((el_rows - c0) / step).astype(int)
    out = np.empty_like(Cp)
    for b in np.unique(band):
        scale = 1.0 / max(np.cos(np.deg2rad(c0 + b * step)), 0.2)
        rows = band == b
        # irfft2 split in its two passes, the second only on this band's rows
        columns = np.fft.ifft(spec * csf(np.hypot(FX * scale, FY), p), axis=0)
        out[rows] = np.fft.irfft(columns[rows], n=Cp.shape[1], axis=1)
    return out[pad:-pad, pad:-pad]


def _object_descriptors(
    m: np.ndarray,
    F: np.ndarray,
    AZ: np.ndarray,
    EL: np.ndarray,
    deg_per_px: float,
    p: MouseVisionParams,
) -> Dict[str, float]:
    pix_sa = deg_per_px**2 * np.cos(np.deg2rad(EL))  # solid angle per pixel (deg^2)
    binoc = np.abs(AZ) <= p.binocular_half_width_deg
    dil_deg = p.mask_dilate_deg if p.mask_dilate_deg is not None else 0.5 / p.cutoff_cpd
    dil_px = int(round(dil_deg / deg_per_px))
    md = (
        ndimage.binary_dilation(m, iterations=dil_px) if (dil_px > 0 and m.any()) else m
    )
    above = np.abs(F) >= 1.0

    d = {
        "visible_deg2": float(pix_sa[m].sum()),
        "visible_binocular_deg2": float(pix_sa[m & binoc].sum()),
        "above_threshold_deg2": float(pix_sa[md & above].sum()),
        "above_threshold_binocular_deg2": float(pix_sa[md & above & binoc].sum()),
        "contrast_energy": float((F[md] ** 2 * pix_sa[md]).sum()),
        "peak_abs_response": float(np.abs(F[md]).max()) if md.any() else 0.0,
        "binocular_share": float(pix_sa[m & binoc].sum() / pix_sa[m].sum())
        if m.any()
        else np.nan,
    }
    if m.any():
        w = pix_sa[m]
        d["centroid_az_deg"] = float((AZ[m] * w).sum() / w.sum())
        d["centroid_el_deg"] = float((EL[m] * w).sum() / w.sum())
        d["extent_az_deg"] = float(AZ[m].max() - AZ[m].min())
        d["extent_el_deg"] = float(EL[m].max() - EL[m].min())
    else:
        d.update(
            centroid_az_deg=np.nan,
            centroid_el_deg=np.nan,
            extent_az_deg=0.0,
            extent_el_deg=0.0,
        )
    return d


# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------


def mouse_vision_filter(
    frame: np.ndarray,
    eye_xyz_mm,
    heading_deg: float,
    masks: Optional[Dict[str, np.ndarray]] = None,
    screen: Optional[ScreenGeometry] = None,
    calib: Optional[DisplayCalibration] = None,
    params: Optional[MouseVisionParams] = None,
    grid: Optional[AngularGrid] = None,
    *,
    adapting_luminance: Optional[float] = None,
) -> Dict:
    """Approximate mouse view of one displayed frame.

    frame: (H, W) or (H, W, 3) pixel values of the frame as DISPLAYED
           (use display-time frames, not render-time).
    eye_xyz_mm: eye position in arena mm (see estimate_eye_position).
    heading_deg: head direction (0 = facing the screen, + = turned left).
    masks: optional {name: bool array (H, W)} object masks in screen pixels,
           e.g. {"target": ..., "distractor": ...} from an ID render.
    adapting_luminance: fixed global adaptation for matched scene comparisons.

    Returns a dict with the angular axes, luminance, contrast, filtered
    response (threshold units), on-screen mask, projected object masks and
    per-object descriptors.
    """
    screen = screen or ScreenGeometry()
    calib = calib or DisplayCalibration()
    params = params or MouseVisionParams()
    grid = grid or AngularGrid()

    frame = np.asarray(frame)
    if frame.shape[:2] != (screen.height_px, screen.width_px):
        raise ValueError(
            f"frame shape {frame.shape[:2]} != screen "
            f"({screen.height_px}, {screen.width_px})"
        )
    eye = np.asarray(eye_xyz_mm, dtype=float)
    if eye[1] <= screen.plane_y_mm:
        raise ValueError("eye must be in front of the screen (y > plane_y_mm)")

    az, el, row, col, on, dist_mm = angular_projection(eye, heading_deg, screen, grid)
    AZ, EL = np.meshgrid(az, el)

    L_screen = calib.to_luminance(frame)
    L = np.full(AZ.shape, np.nan)
    if on.any():
        L[on] = ndimage.map_coordinates(
            L_screen, [row[on], col[on]], order=1, mode="nearest"
        )
        L_adapt = float(np.nanmean(L[on]))
    else:
        L_adapt = calib.black_luminance
    if adapting_luminance is not None:
        if (
            params.adapt_sigma_deg is not None
            or not np.isfinite(adapting_luminance)
            or adapting_luminance <= 0
        ):
            raise ValueError(
                "fixed adaptation requires a positive finite luminance and global adaptation"
            )
        L_adapt = float(adapting_luminance)
    fill = (
        params.surround_luminance if params.surround_luminance is not None else L_adapt
    )
    L_filled = np.where(on, L, fill)

    if params.adapt_sigma_deg is None:
        C = (L_filled - L_adapt) / max(L_adapt, 1e-9)
    else:
        Lm = ndimage.gaussian_filter(
            L_filled, params.adapt_sigma_deg / grid.deg_per_px, mode="nearest"
        )
        C = (L_filled - Lm) / np.maximum(Lm, 1e-9)
    if params.elevation_weight is not None:
        C = C * params.elevation_weight(EL)

    F = _apply_csf(C, el, grid.deg_per_px, params)

    projected, descriptors = {}, {}
    for name, m_screen in (masks or {}).items():
        if np.shape(m_screen) != frame.shape[:2]:
            raise ValueError(f"mask {name!r} must match the frame dimensions")
        m = project_mask(m_screen, row, col, on)
        projected[name] = m
        descriptors[name] = _object_descriptors(m, F, AZ, EL, grid.deg_per_px, params)

    return {
        "az_deg": az,
        "el_deg": el,
        "luminance": L,
        "contrast": C,
        "filtered": F,
        "on_screen": on,
        "distance_mm": dist_mm,
        "adapting_luminance": L_adapt,
        "masks": projected,
        "descriptors": descriptors,
    }


# ----------------------------------------------------------------------------
# Trial samples of a session
# ----------------------------------------------------------------------------

# base_analysis.DataFrame / InterpolatedTrials x and y are rig cm with the
# origin at the arena centre; the main screen lies along y = SCREEN_Y_CM
# (half of the 54 cm arena; the screen is 54 cm wide).
SCREEN_Y_CM = 27.0
EYE_HEIGHT_MM = 15.0
# Visual field half-width around the head axis (deg): rays further back are
# not seen. Each mouse eye sees ~180 deg, set ~60 deg off the head axis, so the
# field spans ~300 deg with a blind sector behind the head.
FIELD_HALF_WIDTH_DEG = 150.0
# Elevation range kept (deg). The screen top is above 85 deg only when the eye
# is closer than ~2.6 cm (15 mm eye height, 316.5 mm screen).
FIELD_ELEVATION_DEG = (-60.0, 85.0)
# Angular margin (deg) of the filtered grid around the screen
GRID_MARGIN_DEG = 5.0
# Columns written per object by ``describe_samples``
SAMPLE_COLUMNS = ("screen_deg2", "visible_deg2", "peak")


def rig_eye_position(
    x_cm, y_cm, *, screen_y_cm=SCREEN_Y_CM, eye_height_mm=EYE_HEIGHT_MM
):
    """Eye position (mm, screen frame) from rig head-centre coordinates (cm).

    Returns an array of shape ``(..., 3)``: x along the screen (0 at its
    centre), distance to the screen plane, and the eye height.
    """
    x_cm, y_cm = np.broadcast_arrays(
        np.asarray(x_cm, dtype=float), np.asarray(y_cm, dtype=float)
    )
    return np.stack(
        (x_cm * 10.0, (screen_y_cm - y_cm) * 10.0, np.full(x_cm.shape, eye_height_mm)),
        axis=-1,
    )


def screen_grid(
    eye,
    heading_deg,
    screen,
    *,
    deg_per_px=0.25,
    margin_deg=GRID_MARGIN_DEG,
    field_half_width_deg=FIELD_HALF_WIDTH_DEG,
    field_elevation_deg=FIELD_ELEVATION_DEG,
):
    """Angular grid covering the screen as seen from the eye, within the field.

    With the surround at the adapting luminance (``surround_luminance=None``)
    and global adaptation, the contrast outside the screen is zero, so a grid
    cropped to the screen gives the same projection as a full-field grid.
    Bounds are multiples of ``deg_per_px``, so grids of different samples
    share their nodes.

    Args:
        field_half_width_deg, field_elevation_deg: Visual field limits; None
            for no limit (the whole screen, azimuth unwrapped past +-180).

    Returns:
        ``AngularGrid``, or None when the screen is outside the visual field.
    """
    eye = np.asarray(eye, dtype=float)
    if field_half_width_deg is not None and not 0 < field_half_width_deg <= 180:
        raise ValueError("field_half_width_deg must be in (0, 180]")
    # Screen outline, densely sampled: the angular extremes of a plane
    # rectangle lie on its edges.
    t = np.linspace(0.0, 1.0, 257)
    x0 = screen.center_x_mm - screen.width_mm / 2
    z0 = screen.bottom_z_mm
    xs = np.concatenate(
        (
            x0 + t * screen.width_mm,
            x0 + t * screen.width_mm,
            [x0] * t.size,
            [x0 + screen.width_mm] * t.size,
        )
    )
    zs = np.concatenate(
        (
            [z0] * t.size,
            [z0 + screen.height_mm] * t.size,
            z0 + t * screen.height_mm,
            z0 + t * screen.height_mm,
        )
    )
    dx, dz = xs - eye[0], zs - eye[2]
    dy = eye[1] - screen.plane_y_mm
    # Azimuth relative to the head axis, unwrapped: the screen spans < 180 deg
    az = np.rad2deg(np.arctan2(dx, dy)) + float(heading_deg)
    az_lo, az_hi = az.min(), az.max()
    shift = 360.0 * np.floor((az_lo + az_hi) / 2 / 360.0 + 0.5)
    az_lo, az_hi = az_lo - shift - margin_deg, az_hi - shift + margin_deg
    if field_half_width_deg is not None:
        # A screen crossing the back of the head is in two parts, one each side
        parts = [(az_lo, az_hi)]
        if az_lo < -180.0:
            parts = [(-180.0, az_hi), (az_lo + 360.0, 180.0)]
        elif az_hi > 180.0:
            parts = [(az_lo, 180.0), (-180.0, az_hi - 360.0)]
        seen = [
            (max(lo, -field_half_width_deg), min(hi, field_half_width_deg))
            for lo, hi in parts
            if max(lo, -field_half_width_deg) < min(hi, field_half_width_deg)
        ]
        if not seen:
            return None
        az_lo = min(lo for lo, _ in seen)
        az_hi = max(hi for _, hi in seen)
    el = np.rad2deg(np.arctan2(dz, np.hypot(dx, dy)))
    # Past +-90 deg elevation rays wrap over the pole: never beyond
    el_lo, el_hi = field_elevation_deg or (-90.0, 90.0)
    el_lo = max(el.min() - margin_deg, el_lo, -90.0)
    el_hi = min(el.max() + margin_deg, el_hi, 90.0)
    if az_lo >= az_hi or el_lo >= el_hi:
        return None
    return AngularGrid(
        az_min_deg=float(np.floor(az_lo / deg_per_px) * deg_per_px),
        az_max_deg=float(np.ceil(az_hi / deg_per_px) * deg_per_px),
        el_min_deg=float(np.floor(el_lo / deg_per_px) * deg_per_px),
        el_max_deg=float(np.ceil(el_hi / deg_per_px) * deg_per_px),
        deg_per_px=deg_per_px,
    )


def _mask_areas(masks, eye, heading_deg, screen, grid):
    """Solid angle (deg^2) of each screen mask on ``grid``, as ``visible_deg2``."""
    _, el, row, col, on, _ = angular_projection(eye, heading_deg, screen, grid)
    node_deg2 = np.broadcast_to(
        grid.deg_per_px**2 * np.cos(np.deg2rad(el))[:, None], on.shape
    )
    return {
        p: float(node_deg2[project_mask(m, row, col, on)].sum()) if on.any() else 0.0
        for p, m in masks.items()
    }


def measure_sample(
    item,
    *,
    segment,
    object_labels,
    screen,
    calib,
    params,
    deg_per_px=0.25,
    margin_deg=GRID_MARGIN_DEG,
    field_half_width_deg=FIELD_HALF_WIDTH_DEG,
    field_elevation_deg=FIELD_ELEVATION_DEG,
):
    """On-screen and visible solid angle and peak filtered response per object.

    Args:
        item: ``(rgb, eye_xyz_mm, heading_deg)`` of one sample.
        segment: Picklable callable returning a label image for ``rgb``.
        object_labels: ``{prefix: label}``; a None label is an absent object
            (zeros).
        screen, calib, params: Filter configuration. ``params`` must use the
            adapting luminance as surround and global adaptation (the grid is
            cropped to the screen, see ``screen_grid``).
        deg_per_px: Angular grid resolution.
        margin_deg: Margin of the filtered grid around the screen.
        field_half_width_deg: Visual field half-width around the head axis,
            applied to each ray (not to the heading).
        field_elevation_deg: Visual field elevation range.

    Returns:
        Per object, ``{prefix}_screen_deg2``: its solid angle on the screen
        seen from the eye, whatever the gaze; ``{prefix}_visible_deg2``: the
        part inside the visual field (same grid nodes, so never more); and
        ``{prefix}_peak``, on the visible part.
    """
    if params.surround_luminance is not None or params.adapt_sigma_deg is not None:
        raise ValueError(
            "measure_sample crops the grid to the screen: it needs "
            "surround_luminance=None and adapt_sigma_deg=None"
        )
    rgb, eye, heading = item
    row = {f"{p}_{c}": 0.0 for p in object_labels for c in SAMPLE_COLUMNS}
    present = {p: v for p, v in object_labels.items() if v is not None}
    if not present:
        return row
    labels = segment(rgb)
    masks = {p: labels == v for p, v in present.items()}
    # The whole screen, no field limit: same nodes as the visual field grid.
    # One node of margin is enough, nothing is filtered.
    whole = screen_grid(
        eye,
        heading,
        screen,
        deg_per_px=deg_per_px,
        margin_deg=deg_per_px,
        field_half_width_deg=None,
        field_elevation_deg=None,
    )
    for p, area in _mask_areas(masks, eye, heading, screen, whole).items():
        row[f"{p}_screen_deg2"] = area
    grid = screen_grid(
        eye,
        heading,
        screen,
        deg_per_px=deg_per_px,
        margin_deg=margin_deg,
        field_half_width_deg=field_half_width_deg,
        field_elevation_deg=field_elevation_deg,
    )
    if grid is None:
        return row
    scene = mouse_vision_filter(rgb, eye, heading, masks, screen, calib, params, grid)
    for p, d in scene["descriptors"].items():
        row[f"{p}_visible_deg2"] = d["visible_deg2"]
        row[f"{p}_peak"] = d["peak_abs_response"]
    return row


def describe_samples(
    read_panels,
    frame_ids,
    eyes,
    headings,
    *,
    segment,
    object_labels,
    screen,
    calib=None,
    params=None,
    deg_per_px=0.25,
    margin_deg=GRID_MARGIN_DEG,
    field_half_width_deg=FIELD_HALF_WIDTH_DEG,
    field_elevation_deg=FIELD_ELEVATION_DEG,
    frame_workers=1,
):
    """Measure the objects on the frame shown at each sample.

    Args:
        read_panels: Callable accepting sorted distinct frame IDs and yielding
            the RGB panels in that order.
        frame_ids: Frame on screen per sample; -1 skips the sample (NaN).
        eyes: Eye position per sample (mm, see ``rig_eye_position``).
        headings: Absolute head direction per sample (deg, body heading plus
            head angle, zero toward the screen and positive to the left).
        segment, object_labels: See ``measure_sample``.
        screen: Panel geometry; its pixel size must match the panels.
        calib, params: Filter configuration (defaults when None).
        deg_per_px, margin_deg, field_half_width_deg, field_elevation_deg:
            See ``measure_sample``.
        frame_workers: Worker processes; one runs serially.

    Returns:
        Column arrays aligned with the samples, ``{prefix}_screen_deg2``,
        ``{prefix}_visible_deg2`` and ``{prefix}_peak`` per object; NaN for
        skipped samples, without a finite pose, or with the eye not in front
        of the screen.
    """
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from itertools import islice
    from multiprocessing import get_context

    frame_ids = np.asarray(frame_ids, dtype=np.int64).ravel()
    n = frame_ids.size
    eyes = np.asarray(eyes, dtype=float).reshape(n, 3)
    headings = np.asarray(headings, dtype=float).ravel()
    if headings.size != n:
        raise ValueError("frame_ids, eyes and headings must align by sample")
    calib = calib or DisplayCalibration()
    params = params or MouseVisionParams(mask_dilate_deg=0)
    out = {
        f"{p}_{c}": np.full(n, np.nan) for p in object_labels for c in SAMPLE_COLUMNS
    }
    valid = (
        (frame_ids >= 0)
        & np.isfinite(eyes).all(axis=1)
        & np.isfinite(headings)
        & (eyes[:, 1] > screen.plane_y_mm)
    )
    order = np.flatnonzero(valid)
    order = order[np.argsort(frame_ids[order], kind="stable")]
    unique = np.unique(frame_ids[order])

    def items():
        i = 0
        for frame_id, panel in zip(unique, read_panels(unique), strict=True):
            while i < order.size and frame_ids[order[i]] == frame_id:
                yield panel, eyes[order[i]], headings[order[i]]
                i += 1

    measure = partial(
        measure_sample,
        segment=segment,
        object_labels=object_labels,
        screen=screen,
        calib=calib,
        params=params,
        deg_per_px=deg_per_px,
        margin_deg=margin_deg,
        field_half_width_deg=field_half_width_deg,
        field_elevation_deg=field_elevation_deg,
    )
    if frame_workers == 1:
        rows = map(measure, items())
        for index, row in zip(order, rows, strict=True):
            for column, value in row.items():
                out[column][index] = value
        return out
    # Spawn clean workers so they do not inherit the video decoder or DB connection.
    with ProcessPoolExecutor(
        max_workers=frame_workers, mp_context=get_context("spawn")
    ) as pool:
        source, position = items(), 0
        while batch := list(islice(source, 8 * frame_workers)):
            for row in pool.map(measure, batch, chunksize=4):
                for column, value in row.items():
                    out[column][order[position]] = value
                position += 1
    return out


# ----------------------------------------------------------------------------
# Quick checks
# ----------------------------------------------------------------------------


def _check_csf():
    """A grating at frequency f should come out with amplitude ~ contrast * S(f)."""
    p = MouseVisionParams()
    g = AngularGrid(az_min_deg=-60, az_max_deg=60, el_min_deg=-10, el_max_deg=10)
    az, el = g.axes()
    AZ, _ = np.meshgrid(az, el)
    centre = len(el) // 2
    print("CSF check (contrast 0.1, rows at el~0):")
    for f in (0.05, 0.1, 0.2, 0.4, 0.8):
        C = 0.1 * np.sin(2 * np.pi * f * AZ)
        F = _apply_csf(C, el, g.deg_per_px, p)
        amp = np.abs(F[centre, len(az) // 4 : 3 * len(az) // 4]).max()
        print(
            f"  f={f:4.2f} cpd  filtered amp={amp:6.3f}  "
            f"expected={0.1 * csf(np.array([f]), p)[0]:6.3f}"
        )


def _demo():
    """Synthetic frame: white target (left), black distractor (right) on grey."""
    s = ScreenGeometry()
    H, W = s.height_px, s.width_px
    frame = np.full((H, W), 128.0)
    yy, xx = np.mgrid[0:H, 0:W]
    x_mm = (xx + 0.5) / W * s.width_mm - s.width_mm / 2
    z_mm = s.height_mm - (yy + 0.5) / H * s.height_mm
    target = ((x_mm + 120) / 15) ** 2 + ((z_mm - 80) / 25) ** 2 <= 1
    distractor = ((x_mm - 120) / 15) ** 2 + ((z_mm - 80) / 25) ** 2 <= 1
    frame[target] = 255
    frame[distractor] = 0

    for dist in (300.0, 150.0, 80.0):
        out = mouse_vision_filter(
            frame,
            eye_xyz_mm=(0.0, dist, 15.0),
            heading_deg=0.0,
            masks={"target": target, "distractor": distractor},
            screen=s,
        )
        d = out["descriptors"]["target"]
        print(
            f"distance {dist:5.0f} mm | target visible {d['visible_deg2']:7.1f} deg2, "
            f"above threshold {d['above_threshold_deg2']:7.1f} deg2, "
            f"energy {d['contrast_energy']:8.1f}, peak {d['peak_abs_response']:5.2f}, "
            f"elevation {d['centroid_el_deg']:5.1f} deg"
        )


if __name__ == "__main__":
    _check_csf()
    _demo()
