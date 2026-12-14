"""Interpolated trajectory schema used for downstream analysis tables."""

import subprocess
import os
import re
from pathlib import Path

import datajoint as dj
import pandas as pd
import numpy as np

from vr4mice.schema import vr4mice, base_analysis, dlc
from vr4mice.utils.logger import Logger
from vr4mice.utils.schema_config import get_schema

schema_name = "interpolated_trajectories"
schema = get_schema(schema_name, locals())
logger = Logger.get_logger()


@schema
class InterpolatedTrials(dj.Computed):
    """
    InterpolatedTrials definition table:
    stores J-shaped interpolated per-trial trajectories and kinematics
    """

    definition = """
    -> base_analysis.DataFrame
    ---
    aperture: <blob>          # occlusion aperture size
    trial: <blob>             # trial number
    trial_length: <blob>      # the trial progression points
    trial_duration: <blob>    # trial duration
    trial_tortuosity: <blob>  # trial tortuosity
    trial_left_choice: <blob> # left or right choice for each trial
    trial_rewarded: <blob>    # whether the trial was rewarded
    x: <blob>                 # x-coordinate of each trial progression point
    y: <blob>                 # y-coordinate of each trial progression point
    x_flipped: <blob>         # x-coordinate of each trial progression point flipped
    heading_dir: <blob>       # heading direction of the mouse
    head_angle: <blob>        # head angle of the mouse
    velocity: <blob>          # velocity of each trial progression point
    velocity_x: <blob>        # x-velocity of each trial progression point
    velocity_y: <blob>        # y-velocity of each trial progression point
    flip_one_side: <blob>     # vector to flip trajectories across the mid line to align choices
    distance_to_choice: <blob> # distance to the choice point
    optimal_p: <blob>         # optimal p parameter from LP curve fitting
    local_tortuosity: <blob>  # local tortuosity of the mouse trajectory
    head_angle_sin: <blob>    # sin of the head angle
    head_angle_cos: <blob>    # cos of the head angle
    heading_dir_sin: <blob>   # sin of the heading direction
    heading_dir_cos: <blob>   # cos of the heading direction
    velocity_x_fliped: <blob> # x-velocity of each trial progression point flipped
    """

    @staticmethod
    def load_inputs(key):
        """Return the active behaviour rows and box of a session, as interpolated.

        The rows are ``base_analysis.DataFrame`` with ``trial_rewarded`` and the
        offline head kinematics, ITI excluded. Returns None without
        OfflineKinematics.
        """
        df = (base_analysis.DataFrame()).get_data(key=key)
        df["trial_rewarded"] = (base_analysis.DataFrame()).get_rewarded(key=key)
        box_df = (base_analysis.BoxDataFrame()).get_data(key=key)
        offline_kinematics_df = (dlc.OfflineKinematics()).get_data(
            columns=["heading_dir", "head_angle"], key=key
        )
        if not isinstance(offline_kinematics_df, pd.DataFrame):
            return None
        df = pd.concat([df, offline_kinematics_df], axis=1)
        return df[df.iti == 0.0], box_df

    def make(self, key):
        """Interpolate trials and store per-trial trajectories."""
        from vr4mice.analysis.utils import interpolate_j_shaped

        if self & key:
            logger.debug(
                f"{self.__class__.__name__}: to ignore duplicate entries in insert, set skip_duplicates=True; key: {key}"
            )
            return

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        try:
            if len(base_analysis.DataFrame & key) > 0:

                logger.info(f"{self.__class__.__name__}: populate key: {key}")
                inputs = self.load_inputs(key)
                if inputs is None:
                    reason = (
                        "Missing OfflineKinematics; likely missing DLC/sync inputs. "
                        "Skipping populate."
                    )
                    vr4mice.FailedSession().add_entry(
                        f"{key['dataset']}", f"{self.__class__.__name__}", reason
                    )
                    logger.warning(
                        f"{self.__class__.__name__}: missing OfflineKinematics for key {key}; likely missing DLC/sync inputs. Skipping populate."
                    )
                    return
                df, box_df = inputs
                interpolated_df = interpolate_j_shaped(df, box_df=box_df)
                interpolated_df = interpolated_df.drop(
                    columns=["time", "dataset", "trial_step"]
                )
                interpolated_df["x_flipped"] = (
                    interpolated_df["x"] * interpolated_df["flip_one_side"]
                )
                self.insert1(
                    {**key, **interpolated_df.to_dict()},
                    allow_direct_insert=True,
                    skip_duplicates=True,
                )

        except dj.errors.DuplicateError:
            # Benign race: another populate call (e.g. triggered lazily from
            # summary plot generation) inserted this key first. Not a real
            # failure, so don't record it in FailedSession.
            logger.debug(
                f"{self.__class__.__name__}: key {key} was inserted concurrently; skipping."
            )

        except Exception as err:
            if "Duplicate entry" in str(err):
                logger.debug(
                    f"{self.__class__.__name__}: key {key} was inserted concurrently; skipping."
                )
                return
            dataset = key["dataset"]
            vr4mice.FailedSession().add_entry(
                f"{dataset}", f"{self.__class__.__name__}", str(err)
            )
            err = f"Can't populate {self.__class__.__name__}, key: {key}. Error: {err}."
            logger.warning(err)


@schema
class TrialSampleTimes(dj.Computed):
    """Game time of each InterpolatedTrials sample.

    InterpolatedTrials indexes its samples by trial progression only. This
    table stores their time on the ``State.step_time`` clock, computed from the
    same rows and sample positions (``utils.prepare_j_shaped_trials`` and
    ``utils.trial_grid_times``), to align other time series (e.g. frame
    visibility) with the trajectories. Repopulate it with InterpolatedTrials.
    """

    definition = """
    -> InterpolatedTrials
    ---
    trial: <blob>       # trial number per sample, in InterpolatedTrials order
    trial_step: <blob>  # sample index within its trial (trial_length * n_points)
    step_time: <blob>   # sample time, game seconds (State.step_time clock)
    """

    def make(self, key):
        """Compute the sample times and check them against InterpolatedTrials."""
        from vr4mice.analysis.utils import prepare_j_shaped_trials, trial_grid_times

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return
        try:
            inputs = InterpolatedTrials.load_inputs(key)
            if inputs is None:
                raise ValueError("Missing OfflineKinematics")
            grid = trial_grid_times(prepare_j_shaped_trials(*inputs)[0])
            # Stored with DataFrame.to_dict(): {row index: trial}, in row order
            stored = pd.Series(
                (InterpolatedTrials & key).fetch1("trial"), dtype=float
            ).to_numpy()
            if not np.array_equal(stored, grid["trial"].to_numpy(dtype=float)):
                raise ValueError(
                    f"{len(grid)} samples do not match the {len(stored)} stored in "
                    "InterpolatedTrials: repopulate InterpolatedTrials"
                )
            self.insert1(
                {
                    **key,
                    "trial": grid["trial"].to_numpy(),
                    "trial_step": grid["trial_step"].to_numpy(),
                    "step_time": grid["step_time"].to_numpy(),
                }
            )
        except Exception as err:
            vr4mice.FailedSession().add_entry(
                f"{key['dataset']}", f"{self.__class__.__name__}", str(err)
            )
            logger.warning(f"Error {self.__class__.__name__}, key: {key}; {err}")


@schema
class ChangeOfMindTrials(dj.Computed):
    """Interpolated trajectories of the trials InterpolatedTrials leaves out.

    ``InterpolatedTrials`` keeps the J-shaped trials (``analysis.get_jshaped_trials``:
    duration <= 5 s and tortuosity <= 5). This table holds every other trial
    of the session, interpolated the same way (``utils.interpolate_trials``,
    same rows, columns and 100 samples per trial): changes of mind, and also
    long wandering trials; split them with ``trial_duration`` and
    ``trial_tortuosity``. Like InterpolatedTrials, trials with a missing value
    in an interpolated column (e.g. no choice) are left out. Each sample's
    game time (``step_time``, ``State.step_time`` clock) is stored with it,
    as ``TrialSampleTimes`` does for InterpolatedTrials. Columns are arrays,
    one entry per sample, in trial order; empty arrays when every trial is
    J-shaped. Depends on InterpolatedTrials so that the two tables are always
    built from the same inputs and together cover the session, and on
    ``BoxDataFrame``, which the interpolation reads (``distance_to_choice``):
    a session without it waits instead of failing.
    """

    definition = """
    -> InterpolatedTrials
    -> base_analysis.BoxDataFrame
    ---
    trial: <blob>              # trial number per sample
    trial_step: <blob>         # sample index within its trial (trial_length * n_points)
    step_time: <blob>          # sample time, game seconds (State.step_time clock)
    trial_length: <blob>       # trial progression of the sample (trial_step / n_points)
    aperture: <blob>           # occlusion aperture size
    trial_duration: <blob>     # trial duration (s)
    trial_tortuosity: <blob>   # trial tortuosity
    trial_left_choice: <blob>  # left or right choice for each trial
    trial_rewarded: <blob>     # whether the trial was rewarded
    x: <blob>                  # x-coordinate of each sample (cm)
    y: <blob>                  # y-coordinate of each sample (cm)
    x_flipped: <blob>          # x * flip_one_side
    heading_dir: <blob>        # heading direction (deg, spline through the raw degrees)
    head_angle: <blob>         # head angle
    velocity: <blob>           # velocity
    velocity_x: <blob>         # x-velocity
    velocity_y: <blob>         # y-velocity
    flip_one_side: <blob>      # 1 for a right choice, -1 for a left choice
    distance_to_choice: <blob> # distance to the choice point
    optimal_p: <blob>          # optimal p parameter from LP curve fitting
    local_tortuosity: <blob>   # local tortuosity of the trajectory
    head_angle_sin: <blob>     # sin of the head angle
    head_angle_cos: <blob>     # cos of the head angle
    heading_dir_sin: <blob>    # sin of the heading direction
    heading_dir_cos: <blob>    # cos of the heading direction
    velocity_x_fliped: <blob>  # velocity_x * flip_one_side
    """

    trial_set = "change_of_mind"
    # Secondary attributes, in definition order
    columns = tuple(
        line.split(":")[0].strip()
        for line in definition.split("---")[1].strip().splitlines()
    )

    def make(self, key):
        """Interpolate the session's non-J-shaped trials and their sample times."""
        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return
        try:
            self.insert1(self._compute(key))
        except Exception as err:
            vr4mice.FailedSession().add_entry(
                f"{key['dataset']}", f"{self.__class__.__name__}", str(err)
            )
            logger.warning(f"Error {self.__class__.__name__}, key: {key}; {err}")

    @classmethod
    def _compute(cls, key):
        """Row of one session."""
        from vr4mice.analysis.utils import (
            interpolate_trials,
            prepare_trials,
            trial_grid_times,
        )

        inputs = InterpolatedTrials.load_inputs(key)
        if inputs is None:
            raise ValueError("Missing OfflineKinematics")
        rows, box_df = inputs
        interpolated = interpolate_trials(rows, box_df, cls.trial_set)
        grid = trial_grid_times(prepare_trials(rows, box_df, cls.trial_set)[0])
        if not np.array_equal(
            interpolated["trial"].to_numpy(dtype=float),
            grid["trial"].to_numpy(dtype=float),
        ):
            raise ValueError(
                f"{len(grid)} sample times for {len(interpolated)} interpolated samples"
            )
        interpolated["step_time"] = grid["step_time"].to_numpy()
        interpolated["x_flipped"] = interpolated["x"] * interpolated["flip_one_side"]
        row = dict(key)
        for name in cls.columns:
            values = interpolated[name].to_numpy()
            row[name] = (
                values.astype(np.int64)
                if name in ("trial", "trial_step")
                else values.astype(float)
            )
        return row


def trial_samples(key):
    """Samples of every interpolated trial of one session, in trial order.

    J-shaped trials from ``InterpolatedTrials`` (times from
    ``TrialSampleTimes``) and the others from ``ChangeOfMindTrials``. The
    stored heading is splined through the raw degrees, wrong in trials
    crossing +-180: ``heading_dir`` is re-interpolated on the circle from the
    same rows (``utils.circular_trial_values``) and the stored one is kept as
    ``stored_heading_dir``. Absolute head direction (``head_direction_deg``) is
    interpolated on the circle from the per-row sum of body heading and head angle.

    Returns:
        DataFrame with ``trial``, ``trial_step``, ``step_time``, ``x``, ``y``
        (cm), ``heading_dir``, ``stored_heading_dir``, ``head_direction_deg``
        (degrees) and ``j_shaped``.

    Raises:
        ValueError: The tables and the current inputs give different samples
            (repopulate them), or OfflineKinematics is missing.
    """
    from vr4mice.analysis.utils import circular_trial_values, prepare_trials

    def as_array(values, dtype=float):
        # InterpolatedTrials stores DataFrame.to_dict() columns: {row: value}
        return pd.Series(values, dtype=dtype).to_numpy()

    trial, x, y, stored = (
        as_array(v)
        for v in (InterpolatedTrials & key).fetch1("trial", "x", "y", "heading_dir")
    )
    times = (TrialSampleTimes & key).fetch1("trial", "trial_step", "step_time")
    if not np.array_equal(trial, as_array(times[0])):
        raise ValueError(
            "InterpolatedTrials and TrialSampleTimes samples differ: "
            "repopulate TrialSampleTimes"
        )
    j_shaped = pd.DataFrame(
        {
            "trial": trial,
            "trial_step": as_array(times[1]),
            "step_time": as_array(times[2]),
            "x": x,
            "y": y,
            "stored_heading_dir": stored,
        }
    )
    other = pd.DataFrame(
        {
            name: as_array(values)
            for name, values in zip(
                ("trial", "trial_step", "step_time", "x", "y", "stored_heading_dir"),
                (ChangeOfMindTrials & key).fetch1(
                    "trial", "trial_step", "step_time", "x", "y", "heading_dir"
                ),
            )
        }
    )
    loaded = InterpolatedTrials.load_inputs(key)
    if loaded is None:
        raise ValueError("Missing OfflineKinematics")
    for frame, trial_set, table in (
        (j_shaped, "j_shaped", "InterpolatedTrials"),
        (other, "change_of_mind", "ChangeOfMindTrials"),
    ):
        rows, _ = prepare_trials(*loaded, trial_set)
        rows = rows.assign(head_direction_deg=rows["heading_dir"] + rows["head_angle"])
        circular = circular_trial_values(rows, "heading_dir")
        if not np.array_equal(
            circular["trial"].to_numpy(dtype=float), frame["trial"].to_numpy()
        ):
            raise ValueError(
                f"{len(circular)} circular heading samples do not match the "
                f"{len(frame)} stored in {table}: repopulate {table}"
            )
        frame["heading_dir"] = circular["heading_dir"].to_numpy(dtype=float)
        gaze = circular_trial_values(rows, "head_direction_deg")
        frame["head_direction_deg"] = gaze["head_direction_deg"].to_numpy(dtype=float)
        frame["j_shaped"] = trial_set == "j_shaped"
    samples = pd.concat([j_shaped, other], ignore_index=True)
    samples = samples.sort_values(["trial", "trial_step"], kind="mergesort")
    samples = samples.reset_index(drop=True)
    samples[["trial", "trial_step"]] = samples[["trial", "trial_step"]].astype(np.int64)
    columns = ["trial", "trial_step", "step_time", "x", "y"]
    angles = ["heading_dir", "stored_heading_dir", "head_direction_deg"]
    return samples[columns + angles + ["j_shaped"]]


@schema
class MeanXYTrajectory(dj.Computed):
    """
    MeanXYTrajectory definition table:
    stores mean x/y trajectories across trials for each aperture
    """

    definition = """
    -> InterpolatedTrials
    ---
    aperture: <blob>          # occlusion aperture size for each trial progression point
    trial_left_choice: <blob> # left or right choice for each trial
    trial_length: <blob>      # the trial progression points
    x: <blob>                 # mean x-coordinate of each trial progression point
    y: <blob>                 # mean y-coordinate of each trial progression point
    sem_x: <blob>             # standard error of the mean x-coordinate of each trial progression point
    sem_y: <blob>             # standard error of the mean y-coordinate of each trial progression point
    std_x: <blob>             # standard deviation of the x-coordinate of each trial progression point
    std_y: <blob>             # standard deviation of the y-coordinate of each trial progression point
    """

    def make(self, key):
        """Compute mean trajectory across trials for each aperture."""
        from vr4mice.analysis.analysis import mean_xy_trajectory

        if self & key:
            logger.debug(
                f"{self.__class__.__name__}: to ignore duplicate entries in insert, set skip_duplicates=True; key: {key}"
            )
            return

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        try:
            if len(InterpolatedTrials & key) > 0:
                df = pd.DataFrame(
                    (InterpolatedTrials() & key).fetch(
                        "dataset",
                        "aperture",
                        "trial",
                        "trial_left_choice",
                        "trial_length",
                        "x",
                        "y",
                        as_dict=True,
                    )[0]
                )

                mean_df = mean_xy_trajectory(
                    df,
                    index_columns=[
                        "dataset",
                        "aperture",
                        "trial_left_choice",
                        "trial_length",
                    ],
                )
                mean_df = (mean_df.drop(columns=["dataset"])).to_dict()
                self.insert1({**key, **mean_df})

        except Exception as err:
            dataset = key["dataset"]
            vr4mice.FailedSession().add_entry(
                f"{dataset}", f"{self.__class__.__name__}", str(err)
            )
            err = f"Can't populate {self.__class__.__name__}, key: {key}. Error: {err}."
            logger.warning(err)


@schema
class YBinnedXYTrajectory(dj.Computed):
    """
    YBinnedXYTrajectory definition table:
    stores y-binned mean trajectories for each aperture
    """

    definition = """
    -> InterpolatedTrials
    ---
    aperture: <blob> # occlusion aperture size 
    x_flipped: <blob> # x-coordinate for each y bin center
    bin_centers: <blob> # y bin centers
    y: <blob> # y
    """

    def make(self, key):
        """Compute y-binned mean trajectories for each aperture."""
        from vr4mice.analysis.analysis import mean_xy_trajectory
        from vr4mice.analysis.utils import create_bins

        if self & key:
            logger.debug(
                f"{self.__class__.__name__}: to ignore duplicate entries in insert, set skip_duplicates=True; key: {key}"
            )
            return

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        try:
            if len(InterpolatedTrials & key) > 0:
                df = pd.DataFrame(
                    (InterpolatedTrials() & key).fetch(
                        "aperture",
                        "trial",
                        "trial_length",
                        "x",
                        "flip_one_side",
                        "y",
                        as_dict=True,
                    )[0]
                )
                df["x_flipped"] = df.x * df.flip_one_side
                mean_df = mean_xy_trajectory(
                    df,
                    index_columns=["aperture", "trial_length"],
                    values=["x_flipped", "y"],
                )
                binned_df = create_bins(mean_df)
                binned_df = binned_df[["aperture", "bin_centers", "x_flipped", "y"]]
                binned_df = (
                    binned_df.groupby(["aperture", "bin_centers"], as_index=False).mean(
                        numeric_only=True
                    )
                ).to_dict()
                self.insert1({**key, **binned_df})

        except Exception as err:
            dataset = key["dataset"]
            vr4mice.FailedSession().add_entry(
                f"{dataset}", f"{self.__class__.__name__}", str(err)
            )
            err = f"Can't populate {self.__class__.__name__}, key: {key}. Error: {err}."
            logger.warning(err)


@schema
class MeanVelocities(dj.Computed):
    """
    MeanVelocities definition table:
    stores mean velocities across trials for each aperture and trial length
    """

    definition = """
    -> InterpolatedTrials
    ---
    aperture: <blob> # occlusion aperture size 
    trial_length: <blob> # trial length
    velocity: <blob> # mean velocity of each trial progression point
    velocity_x: <blob> # mean x-velocity of each trial progression point
    velocity_y: <blob> # mean y-velocity of each trial progression point
    velocity_x_fliped: <blob> # mean x-velocity of each trial progression point flipped
    """

    def make(self, key):
        """Compute mean velocities across trials for each aperture."""
        if self & key:
            logger.debug(
                f"{self.__class__.__name__}: to ignore duplicate entries in insert, set skip_duplicates=True; key: {key}"
            )
            return

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        try:
            if len(InterpolatedTrials & key) > 0:
                df = pd.DataFrame(
                    (InterpolatedTrials() & key).fetch(
                        "aperture",
                        "trial_length",
                        "velocity",
                        "velocity_x",
                        "velocity_y",
                        "velocity_x_fliped",
                        as_dict=True,
                    )[0]
                )
                mean_df = df.groupby(["aperture", "trial_length"], as_index=False).mean(
                    numeric_only=True
                )
                self.insert1({**key, **mean_df.to_dict()})

        except Exception as err:
            dataset = key["dataset"]
            vr4mice.FailedSession().add_entry(
                f"{dataset}", f"{self.__class__.__name__}", str(err)
            )
            err = f"Can't populate {self.__class__.__name__}, key: {key}. Error: {err}."
            logger.warning(err)
