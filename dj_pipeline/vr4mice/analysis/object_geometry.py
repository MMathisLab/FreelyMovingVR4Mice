"""Distance and bearing from the mouse to the task's sites.

Sites: the two virtual objects and the two inner edges of the slit walls,
placed in the Unity scene, and the two physical report ports in the arena.
Used by ``inputs_videos.ObjectGeometry``.

Coordinates. Arena: rig cm, x along the screen (right positive), y forward
(the screen at y = 27 cm), as ``InterpolatedTrials`` x, y. Unity: the game's
horizontal plane, x and z, mapped linearly to the arena by
``analysis.resolve_unity_arena_size`` (default 3 cm per x unit, 6.75 cm per z
unit, z = -2 at the screen). Unity sites behind the screen get arena-equivalent
coordinates by extending that map (contrast task objects: x = +-12 cm,
y = 60.75 cm). The two axes scale differently, so distances and bearings are
also given in Unity units, with the heading mapped into the Unity frame.

Bearing: angle of the site from the gaze, in degrees, 0 straight ahead,
positive to the mouse's right, in [-180, 180). Heading follows
``OfflineKinematics.heading_dir``: 0 toward the screen, positive to the left.
"""

import numpy as np

PHYSICAL_HALF_CM = 27.0  # arena half-size the Unity bounds map onto
OBJECT_SITES = ("left_object", "right_object")
EDGE_SITES = ("left_edge", "right_edge")
PORT_SITES = ("left_port", "right_port")


def wrap_deg(angle):
    """Angle in degrees wrapped to [-180, 180)."""
    return (np.asarray(angle, dtype=float) + 180.0) % 360.0 - 180.0


def range_bearing(x, y, heading_deg, site_x, site_y):
    """Distance and bearing (deg, positive to the right) of a site."""
    dx = np.asarray(site_x, dtype=float) - np.asarray(x, dtype=float)
    dy = np.asarray(site_y, dtype=float) - np.asarray(y, dtype=float)
    bearing = wrap_deg(np.rad2deg(np.arctan2(dx, dy)) + np.asarray(heading_deg))
    return np.hypot(dx, dy), bearing


class ArenaMap:
    """Linear map between Unity x, z and arena cm.

    Args:
        arena_size: Unity bounds ``[x_min, x_max, z_max, z_min]`` as returned by
            ``analysis.resolve_unity_arena_size``: x_min, x_max map to -27 and
            +27 cm, z_max to y = -27 cm and z_min to y = +27 cm (the screen).
    """

    def __init__(self, arena_size):
        x_min, x_max, z_far, z_near = (float(v) for v in np.ravel(arena_size))
        bounds = np.array([x_min, x_max, z_far, z_near])
        if not np.isfinite(bounds).all() or x_max == x_min or z_near == z_far:
            raise ValueError(f"Degenerate Unity arena size {bounds.tolist()}")
        self.x_min, self.z_far = x_min, z_far
        self.cm_per_x = 2 * PHYSICAL_HALF_CM / (x_max - x_min)
        self.cm_per_z = 2 * PHYSICAL_HALF_CM / (z_near - z_far)

    def to_unity(self, x_cm, y_cm):
        """Unity x, z of arena points (cm)."""
        ux = self.x_min + (np.asarray(x_cm, dtype=float) + PHYSICAL_HALF_CM) / (
            self.cm_per_x
        )
        uz = self.z_far + (np.asarray(y_cm, dtype=float) + PHYSICAL_HALF_CM) / (
            self.cm_per_z
        )
        return ux, uz

    def to_arena(self, ux, uz):
        """Arena cm of Unity points, extended beyond the arena."""
        x = (np.asarray(ux, dtype=float) - self.x_min) * self.cm_per_x
        y = (np.asarray(uz, dtype=float) - self.z_far) * self.cm_per_z
        return x - PHYSICAL_HALF_CM, y - PHYSICAL_HALF_CM

    def heading_to_unity(self, heading_deg):
        """The heading's direction in the Unity frame (same convention)."""
        theta = np.deg2rad(np.asarray(heading_deg, dtype=float))
        return np.rad2deg(
            np.arctan2(np.sin(theta) / self.cm_per_x, np.cos(theta) / self.cm_per_z)
        )


def unity_sites(spread, object_z, aperture, slit_depth, occlusion_type):
    """Unity x, z of the objects and slit edges, per trial (arrays).

    Objects at ``(-+spread, object_z)`` (``targetsFromMidline``,
    ``targetsZpos``). Every non-zero ``occlusion_type`` has slit walls, with
    their inner edges at ``(-+aperture / 2, slit_depth / 2)``:
    ``Target_spawner.walls_reset`` draws them at each episode for type 1 (slit)
    and type 2 (central wall) alike. Type 0 or unknown: no slit, NaN.

    The central wall that Unity adds when a session starts with type 2 is not
    described here.
    """
    spread, object_z, aperture, slit_depth, occlusion_type = np.broadcast_arrays(
        *(
            np.asarray(v, dtype=float)
            for v in (spread, object_z, aperture, slit_depth, occlusion_type)
        )
    )
    slit = np.isfinite(occlusion_type) & (occlusion_type != 0)
    edge_x = np.where(slit, aperture / 2, np.nan)
    edge_z = np.where(slit, slit_depth / 2, np.nan)
    return {
        "left_object": (-spread, object_z),
        "right_object": (spread, object_z),
        "left_edge": (-edge_x, edge_z),
        "right_edge": (edge_x, edge_z),
    }


def describe_sites(x_cm, y_cm, heading_deg, sites, ports, arena):
    """Distance and bearing to every site, per sample.

    Args:
        x_cm, y_cm, heading_deg: Pose per sample (arena cm, deg).
        sites: ``{name: (ux, uz)}`` Unity coordinates per sample
            (``unity_sites`` indexed by each sample's trial).
        ports: ``{name: (x_cm, y_cm)}`` arena coordinates of the ports.
        arena: ``ArenaMap`` of the session.

    Returns:
        Column arrays: ``{site}_distance_cm`` and ``{site}_bearing_deg`` for
        every site (arena-equivalent for Unity sites), and for Unity sites
        also ``{site}_distance_unity`` and ``{site}_bearing_unity_deg``.
    """
    ux, uz = arena.to_unity(x_cm, y_cm)
    unity_heading = arena.heading_to_unity(heading_deg)
    out = {}
    for name, (site_ux, site_uz) in sites.items():
        site_x, site_y = arena.to_arena(site_ux, site_uz)
        out[f"{name}_distance_cm"], out[f"{name}_bearing_deg"] = range_bearing(
            x_cm, y_cm, heading_deg, site_x, site_y
        )
        out[f"{name}_distance_unity"], out[f"{name}_bearing_unity_deg"] = range_bearing(
            ux, uz, unity_heading, site_ux, site_uz
        )
    for name, (port_x, port_y) in ports.items():
        out[f"{name}_distance_cm"], out[f"{name}_bearing_deg"] = range_bearing(
            x_cm, y_cm, heading_deg, port_x, port_y
        )
    return out


def assign_roles(df):
    """Add target and distractor columns from the left/right site columns.

    The target is on the left where ``target_left`` is 1 (the distractor on
    the right), on the right where it is 0. For each ``left_{site}_{value}``
    column with a ``right_`` twin, adds ``target_{site}_{value}`` and
    ``distractor_{site}_{value}``; NaN where ``target_left`` is unknown.

    Returns:
        A copy of ``df`` with the role columns.
    """
    df = df.copy()
    left = df["target_left"].to_numpy(dtype=float)
    on_left, on_right = left == 1, left == 0
    for column in [c for c in df.columns if c.startswith("left_")]:
        twin = "right_" + column[len("left_") :]
        if twin not in df:
            continue
        rest = column[len("left_") :]
        a, b = df[column].to_numpy(dtype=float), df[twin].to_numpy(dtype=float)
        df[f"target_{rest}"] = np.where(on_left, a, np.where(on_right, b, np.nan))
        df[f"distractor_{rest}"] = np.where(on_left, b, np.where(on_right, a, np.nan))
    return df


def trial_values(step_trial, step_value, active):
    """The value of each trial over its active steps (majority).

    Args:
        step_trial: Trial (episode) per game step.
        step_value: Value per game step (e.g. ``MouseState.obj_left``).
        active: Steps to use (e.g. outside the inter-trial interval).

    Returns:
        ``(values, mixed)``: dict trial -> majority value, and the trials whose
        active steps disagree.
    """
    trials = np.asarray(step_trial).ravel()[np.asarray(active).ravel()]
    values = np.asarray(step_value, dtype=float).ravel()[np.asarray(active).ravel()]
    out, mixed = {}, []
    for trial in np.unique(trials):
        v = values[trials == trial]
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        levels, counts = np.unique(v, return_counts=True)
        out[int(trial)] = float(levels[np.argmax(counts)])
        if levels.size > 1:
            mixed.append(int(trial))
    return out, mixed
