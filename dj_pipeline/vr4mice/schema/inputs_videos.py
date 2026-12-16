"""Video input schema: align the input video (what the mouse sees) to game steps.

Two recording setups, one end table:

- Old setup: OBS screen recording of the screens (``<dataset>.mkv`` or ``.mp4``).
  ``RawVideo`` -> ``RawVideoSync`` (sync square trace); frames are matched to
  steps with the photodiode, which sees the same sync square, or, without a
  photodiode, with the generated sync signal that drives the square.
- 3-camera setup: camera 2 films the screens and saves per-frame timestamps on
  the game's host clock. ``InputVideo``; frames are matched to steps by
  timestamp. Used for every dataset with ``{prefix}_{dataset}_VIDEO2.avi`` and
  ``TS_{prefix}_{dataset}_CAMERA2.npy`` in ``INPUT_VIDEO_DIR``; those datasets
  are left out of ``RawVideo``.

``StepVideoFrame`` holds the result for both, with the same columns: the frame
of each game step and the mouse-view panel to crop, so analyses fetch frames the
same way whatever the setup (``StepVideoFrame.align_step_to_frames`` and
``StepVideoFrame.get_frame``).
"""

import pathlib

import cv2
import datajoint as dj
import numpy as np
import pandas as pd

from vr4mice.schema import base_analysis  # ObjectGeometry parent
from vr4mice.schema import interpolated_trajectories  # MouseVisionSamples parent
from vr4mice.schema import vr4mice
from vr4mice.utils.logger import Logger
from vr4mice.utils.schema_config import get_schema

schema_name = "inputs_videos"
schema = get_schema(schema_name, locals())

logger = Logger.get_logger()

# Where the recordings are found (pipeline container mount), needed before any
# table row exists; the file used is stored per row (video_path).
OBS_VIDEO_DIR = "/vr4mice_screen_recordings/raw_screen_recordings"
INPUT_VIDEO_DIR = "/vr4mice_screen_recordings/raw_input_videos"
# 3-camera setup: the camera filming the screens (<prefix>_<dataset>_VIDEO2.avi)
INPUT_VIDEO_CAMERA = 2


def input_video_files(input_video_dir: str = INPUT_VIDEO_DIR) -> dict:
    """Return {dataset: (video_path, timestamp_path)} for input videos on disk."""
    from vr4mice.actions.populate_rig import _img_src_candidates
    from vr4mice.analysis.inputs_videos import list_input_video_files

    if not pathlib.Path(input_video_dir).is_dir():
        # Expected until 3-camera input videos are copied to the server.
        logger.info("Input video folder not found: %s", input_video_dir)
        return {}
    return list_input_video_files(
        input_video_dir, _img_src_candidates(), camera=INPUT_VIDEO_CAMERA
    )


def input_video_datasets(input_video_dir: str = INPUT_VIDEO_DIR) -> list:
    """Return the datasets recorded with the 3-camera setup (see module docstring)."""
    return sorted(input_video_files(input_video_dir))


def load_generated_signal(key: dict) -> tuple:
    """Return (send_time, signal, signal_type) of the generated sync signal.

    For sessions without a photodiode (no ``vr4mice.SignalsPhotodiode`` row),
    read from ``dlc.DLCProcessor`` (the session's PROC file; any DLC model, they
    share the signal). ``send_time`` is in unix seconds, the clock of
    ``State.start_time``. The signal type comes from DLCProcessor's
    ``signal_type`` column when it has one and it is set; otherwise it is
    inferred: regular intervals between pulses are a "pulse" train (batch1),
    irregular ones "pulse_geo".
    """
    from vr4mice.schema import dlc

    attrs = ["time_stamp", "signal"]
    if "signal_type" in dlc.DLCProcessor.heading.names:
        attrs.append("signal_type")
    rows = (dlc.DLCProcessor & key).fetch(*attrs, as_dict=True)
    rows = [r for r in rows if r["time_stamp"] is not None and r["signal"] is not None]
    if not rows:
        raise ValueError(
            "No photodiode (SignalsPhotodiode) and no generated sync signal "
            "(dlc.DLCProcessor) for this session"
        )
    send_time = np.asarray(rows[0]["time_stamp"], dtype=float).ravel()
    signal = np.asarray(rows[0]["signal"], dtype=float).ravel()
    n = min(len(send_time), len(signal))
    send_time, signal = send_time[:n], signal[:n]

    high = signal > (np.nanmin(signal) + np.nanmax(signal)) / 2
    onsets = send_time[1:][high[1:] & ~high[:-1]]
    intervals = np.diff(onsets)
    if len(intervals) < 10:
        raise ValueError(f"Generated sync signal has {len(onsets)} pulses only")
    stored = rows[0].get("signal_type")
    if stored:
        return send_time, signal, stored
    regular = np.std(intervals) < 0.1 * np.mean(intervals)
    return send_time, signal, "pulse" if regular else "pulse_geo"


def _record_failure(dataset: str, table_name: str, error) -> None:
    """Record a failed session (message cut to the column size) and log it."""
    message = str(error)
    vr4mice.FailedSession().add_entry(dataset, table_name, message[:1024])
    logger.warning(f"Error {table_name}, dataset {dataset}; {message}")


@schema
class VideoFileIssue(dj.Manual):
    """Problems with the files in the input video folders, refreshed by
    ``check_video_files`` (also files of sessions not in vr4mice.Dataset,
    which FailedSession cannot hold)."""

    definition = """
    folder: varchar(32)          # raw_screen_recordings or raw_input_videos
    file_name: varchar(255)      # file in that folder
    ---
    issue: varchar(1024)         # what is wrong with it
    """


def check_video_files(
    obs_dir: str = OBS_VIDEO_DIR, input_video_dir: str = INPUT_VIDEO_DIR
) -> list:
    """Audit both input video folders and refresh ``VideoFileIssue``.

    Flags unexpected names, half camera pairs (VIDEO2 without its CAMERA2
    timestamps or the reverse), other cameras' files, sessions not ingested in
    vr4mice.Dataset, and sessions with both an OBS and a camera video. Missing
    partners are tracked in ``VideoFileIssue`` and cleared on the next audit
    after both files arrive. The audit also removes other resolved issues.

    Returns:
        The current issues as (folder, file name, issue) tuples.
    """
    from vr4mice.actions.populate_rig import _img_src_candidates
    from vr4mice.analysis.inputs_videos import audit_video_files

    def names(folder):
        path = pathlib.Path(folder)
        return [p.name for p in path.iterdir() if p.is_file()] if path.is_dir() else []

    folders = {
        "obs": pathlib.Path(obs_dir).name,
        "camera": pathlib.Path(input_video_dir).name,
    }
    known = set(vr4mice.Dataset.fetch("dataset"))
    issues = [
        (folders[kind], name, issue)
        for kind, name, issue in audit_video_files(
            names(obs_dir),
            names(input_video_dir),
            known,
            _img_src_candidates(),
            camera=INPUT_VIDEO_CAMERA,
        )
    ]

    # One row per file: a file with several problems keeps them all
    current = {}
    for folder, name, issue in issues:
        key = (folder, name)
        current[key] = f"{current[key]}; {issue}" if key in current else issue
    for row in VideoFileIssue.fetch("KEY"):
        if (row["folder"], row["file_name"]) not in current:
            (VideoFileIssue & row).delete_quick()
    VideoFileIssue.insert(
        [
            {"folder": f, "file_name": n, "issue": i[:1024]}
            for (f, n), i in current.items()
        ],
        replace=True,
    )

    for folder, name, issue in issues:
        logger.warning("Input video file issue: %s/%s: %s", folder, name, issue)
    return issues


@schema
class ObsVideoLayout(dj.Lookup):
    """Mouse-view panel in the OBS recordings, per batch (screen layout changed)."""

    definition = """
    -> vr4mice.Batch
    ---
    visual_roi: <blob>   # (x, y, w, h) of the mouse-view panel in the 1920x1080 recording
    """

    contents = [
        # Measured on a batch1 recording (Jacana_2024-07-26_1).
        ("batch1", (0, 569, 926, 511)),
        # Measured on the 2026-06/07 batch2 recordings (Xestia/Whale 06-29..07-13).
        ("batch2", (0, 545, 948, 535)),
    ]


@schema
class RawVideo(dj.Imported):
    """Stores the raw OBS recording path for a dataset (old setup)."""

    definition = """
    -> vr4mice.Dataset             # source dataset key
    ---
    video_path: varchar(255)       # absolute path to the raw OBS recording
    """

    @property
    def key_source(self):
        # 3-camera datasets go through InputVideo instead.
        camera_datasets = input_video_datasets()
        if not camera_datasets:
            return vr4mice.Dataset.proj()
        return vr4mice.Dataset.proj() - [{"dataset": d} for d in camera_datasets]

    def make(self, key):
        """Insert the raw OBS recording path (.mkv or .mp4) after checking it."""
        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        # <dataset>.mkv (older recordings) or <dataset>.mp4
        candidates = [
            pathlib.Path(OBS_VIDEO_DIR) / f"{key['dataset']}{extension}"
            for extension in (".mkv", ".mp4")
        ]
        video_path = next((path for path in candidates if path.is_file()), None)
        if video_path is None:
            # Not an error: many sessions have no OBS recording.
            logger.debug("No OBS recording for %s: %s", key["dataset"], candidates)
            return

        try:
            cap = cv2.VideoCapture(str(video_path))
            try:
                if not cap.isOpened():
                    raise IOError(f"Cannot open {video_path} (corrupt or incomplete?)")
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                size = (
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                )
                readable, _ = cap.read()
            finally:
                cap.release()
            if n_frames <= 0 or not readable:
                raise IOError(f"No readable frames in {video_path} (incomplete copy?)")
            # OBS records the whole 1920x1080 screen; ObsVideoLayout's panels
            # are positions in that frame, so another size cannot be cropped.
            if size != (1920, 1080):
                raise ValueError(
                    f"{video_path} is {size[0]}x{size[1]}, OBS recordings are "
                    "1920x1080: not an OBS recording?"
                )
            self.insert1({**key, "video_path": str(video_path)})
        except Exception as err:
            _record_failure(key["dataset"], self.__class__.__name__, err)
            return None


@schema
class RawVideoSync(dj.Computed):
    """Sync square of an OBS recording: its location and per-frame intensity."""

    definition = """
    -> RawVideo
    ---
    fps: float64           # nominal frame rate of the recording (frames evenly spaced)
    n_frames: int32        # frames read from the recording
    sync_roi: <blob>       # (x, y, w, h) of the sync square, found in the recording
    sync_trace: <blob>     # mean intensity inside the sync square, per frame (uint8)
    seek_offset: int32     # frames cv2 seeking lands from the requested one (corrected on read)
    """

    def make(self, key):
        """Locate the sync square and read its intensity in every frame."""
        from vr4mice.analysis.inputs_videos import (
            find_sync_square,
            measure_seek_offset,
            read_sync_trace,
        )

        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        try:
            video_path = (RawVideo & key).fetch1("video_path")
            cap = cv2.VideoCapture(video_path)
            try:
                if not cap.isOpened():
                    raise IOError(f"Failed to open video file: {video_path}")
                fps = float(cap.get(cv2.CAP_PROP_FPS))
            finally:
                cap.release()

            sync_roi = find_sync_square(video_path)
            sync_trace = read_sync_trace(video_path, sync_roi)
            low, high = np.percentile(sync_trace, [5, 95])
            if high - low < 50:
                raise ValueError(
                    f"Sync square {sync_roi} in {video_path} does not switch between "
                    f"two levels (5th/95th percentiles {low:.0f}/{high:.0f})"
                )

            self.insert1(
                {
                    **key,
                    "fps": fps,
                    "n_frames": len(sync_trace),
                    "sync_roi": sync_roi,
                    "sync_trace": sync_trace,
                    "seek_offset": measure_seek_offset(video_path),
                }
            )
        except Exception as err:
            _record_failure(key["dataset"], self.__class__.__name__, err)
            return None


@schema
class InputVideo(dj.Imported):
    """Input video filmed by camera 2 (3-camera setup) and its frame timestamps."""

    definition = """
    -> vr4mice.Dataset              # source dataset key
    ---
    video_path: varchar(255)        # camera-2 input video (<prefix>_<dataset>_VIDEO2.avi)
    timestamp_path: varchar(255)    # its timestamps (TS_<prefix>_<dataset>_CAMERA2.npy)
    n_frames: int32                 # frame count, equal to the number of timestamps
    width: int32                    # frame width (pixels)
    height: int32                   # frame height (pixels)
    timestamps: <blob>              # unix time of each frame (s), game host clock
    visual_roi: <blob>              # (x, y, w, h) of the mouse-view panel in the frame
    sync_roi: <blob>                # (x, y, w, h) of the sync square, found in the video
    seek_offset: int32              # frames cv2 seeking lands from the requested one (corrected on read)
    """

    @property
    def key_source(self):
        return vr4mice.Dataset.proj() & [{"dataset": d} for d in input_video_datasets()]

    def make(self, key):
        """Insert the input video path, frame count and frame timestamps."""
        if vr4mice.FailedSession.should_skip(key, self.__class__.__name__, logger):
            return

        files = input_video_files().get(key["dataset"])
        if files is None:
            logger.warning(
                "Transient missing file for %s, key: %s. No VIDEO%d/CAMERA%d pair in %s",
                self.__class__.__name__,
                key,
                INPUT_VIDEO_CAMERA,
                INPUT_VIDEO_CAMERA,
                INPUT_VIDEO_DIR,
            )
            return

        video_path, timestamp_path = files
        try:
            from vr4mice.analysis.inputs_videos import (
                check_camera_timestamps,
                find_sync_square,
                measure_seek_offset,
            )

            timestamps = np.asarray(np.load(timestamp_path), dtype=float)
            cap = cv2.VideoCapture(video_path)
            try:
                if not cap.isOpened():
                    raise IOError(f"Cannot open {video_path} (corrupt or incomplete?)")
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()

            problems = []
            # Camera 2's recording resolution; visual_roi below is a position in
            # this frame, so another size (another camera's video) cannot be
            # cropped.
            if (width, height) != (640, 480):
                problems.append(
                    f"video is {width}x{height}, camera {INPUT_VIDEO_CAMERA} records "
                    "640x480: another camera's video?"
                )
            if timestamps.ndim != 1 or timestamps.size != n_frames:
                problems.append(
                    f"video has {n_frames} frames but the timestamps file has "
                    f"{timestamps.size} values: video and timestamps from different "
                    "cameras or sessions?"
                )
            problems += check_camera_timestamps(timestamps, key["dataset"])
            if problems:
                raise ValueError(
                    f"{pathlib.Path(video_path).name} / "
                    f"{pathlib.Path(timestamp_path).name}: " + "; ".join(problems)
                )
            try:
                sync_roi = find_sync_square(video_path)
            except ValueError:
                raise ValueError(
                    f"{video_path}: no sync square, so it does not film the "
                    "screens: another camera's video?"
                )

            self.insert1(
                {
                    **key,
                    "video_path": video_path,
                    "timestamp_path": timestamp_path,
                    "n_frames": n_frames,
                    "width": width,
                    "height": height,
                    # Mouse-view panel (bottom-left screen) in the 640x480 frame:
                    # the batch2 OBS panel (ObsVideoLayout) scaled from 1920x1080
                    # (x / 3, y * 4 / 9), down to the bottom edge. Checked on
                    # Xestia_2026-07-30_1.
                    "visual_roi": (0, 243, 316, 237),
                    "sync_roi": sync_roi,
                    "seek_offset": measure_seek_offset(video_path),
                    "timestamps": timestamps,
                }
            )
        except Exception as err:
            _record_failure(key["dataset"], self.__class__.__name__, err)
            return None


@schema
class StepVideoFrame(dj.Computed):
    """Input video frame of each game step, for OBS and camera recordings alike.

    ``frame_ids[i]`` is the frame showing game step ``i`` on screen, the one the
    mouse reacts to: the first frame captured at or after ``step_time[i] +
    display_lag``. ``step_frame_ids[i]`` is the first frame captured at or after
    the step's own time, which still shows earlier steps. -1 outside the video.
    Frames are indexed in ``video_path`` and cropped to ``visual_roi`` by
    ``get_frame``. ``display_lag`` is measured per session at the trial starts,
    and also checks the alignment: a lag outside (0, ``max_display_lag``) s
    means misaligned frames. Each trial's own scene onset is stored too
    (``scene_onset_frames``): single trials reach the screen about a refresh
    before or after the session's lag. The parameters used are in
    ``alignment_params`` (also stored in each row).

    The step's content comes from the pose the task read at the step; that pose
    was captured by the DLC camera earlier still (~94 ms before the screen on
    Xestia_2026-07-30_1, measured when its display lag came out at 54 ms; the
    current measurement gives 49 ms).

    Clocks:

    - camera (3-camera setup): matched on the camera timestamps
      (``State.start_time + step_time``, same host clock).
    - obs (old setup): sync square edges in the recording are matched with
      photodiode edges to fit video time = offset + drift * game time (see
      ``align_steps_to_frames_by_photodiode``), photodiode from
      ``vr4mice.SignalsPhotodiode``. pulse_geo trains are anchored on their
      irregular intervals; regular "pulse" trains (batch1) on their first edge,
      so the recording must start before the pulses.
    - obs without photodiode (align_method "generated_signal"): the same fit on
      the generated sync signal that drives the square (PROC send times from
      ``dlc.DLCProcessor``, plus ``generated_signal_display_delay``, stored in
      ``generated_signal_delay``), so frames match photodiode-aligned sessions
      up to the delay's variation.
    """

    definition = """
    -> vr4mice.State                    # game steps
    ---
    alignment_params: <blob>            # parameters used (StepVideoFrame.alignment_params)
    video_source: enum('obs', 'camera') # recording setup of the input video
    align_method: enum('photodiode', 'timestamps', 'generated_signal') # how frames were matched to steps
    video_path: varchar(255)            # video indexed by frame_ids
    visual_roi: <blob>                  # (x, y, w, h) mouse-view panel, cropped on read
    seek_offset: int32                  # frames cv2 seeking lands from the requested one
    n_steps: int32                      # number of game steps
    step: <blob>                        # step indices (State.step)
    step_time: <blob>                   # step times, game seconds (State.step_time)
    step_video_time: <blob>             # each step's time on the video clock (s): camera timestamps, or the residual-corrected OBS fit (frame / fps); NaN outside the video
    frame_ids: <blob>                   # frame showing each step on screen (step_time + display_lag), -1 outside the video
    step_frame_ids: <blob>              # frame captured at each step's time (no display lag), -1 outside the video
    display_lag: float64                # step to screen delay (s), median over trial starts
    display_lag_trials: int32           # trial starts the lag was measured on
    trial_start_steps: <blob>           # step index of each trial start (first non-ITI step after an ITI)
    scene_onset_frames: <blob>          # per trial start: first frame showing the trial's scene, -1 without a clear change
    scene_onset_delay: <blob>           # per trial start: time (s) from the start step to that frame (video clock), NaN without one
    n_steps_outside_video: int32        # steps without a frame (frame_ids == -1)
    pair_count=null: int32              # obs: paired sync/photodiode edges
    rms=null: float64                   # obs: residual RMS of the edge fit (s)
    offset=null: float64                # obs: video time at game time 0 (s)
    drift=null: float64                 # obs: video/game clock rate
    median_abs_gap=null: float64        # camera: median |frame time - step time| (s)
    sync_match_fraction=null: float64   # video sync edges matching photodiode edges
    generated_signal_delay=null: float64 # generated_signal: delay added to send times (s)
    """

    # Parameters of make(), stored in each row (alignment_params) so a row
    # records the values it was computed with. Changing one needs a repopulate.
    alignment_params = dict(
        # Camera videos rejected below this fraction of sync square edges
        # matching photodiode edges (wrong recording). Judgement call, not
        # measured: compare with sync_match_fraction of populated sessions.
        min_sync_match=0.8,
        # Rejected below this fraction of game steps inside the video (another
        # session's video, cut recording). Judgement call, not measured.
        min_step_coverage=0.9,
        # s, OBS without photodiode: added to the generated sync signal's send
        # times (PROC). Measured on Xestia_2026-08-21_1: 62 ms, within ~2 ms of
        # the photodiode.
        generated_signal_display_delay=0.062,
        # Display lag: trial starts measured, spread over the session (one
        # video read each). Judgement call: jitter is ~1 refresh (17 ms), so
        # the median of 40 is within a few ms.
        display_lag_trials=40,
        # Display lag: with fewer clear scene changes the session fails (too
        # few trial starts in the video, or frames not showing the switches).
        # Judgement call: fewer is not robust to one wrong detection; correct
        # sessions find a change at nearly every start (Xestia_2026-07-30_1:
        # 39/40 before scene_change_min_change was lowered).
        min_display_lag_trials=5,
        # s, a lag outside (0, this) means misaligned video: the session
        # fails. Lags measured so far: 49 ms (Xestia_2026-07-27_1 and
        # Xestia_2026-07-30_1).
        max_display_lag=0.2,
        # s, trial starts' lags spread more (median absolute deviation) means
        # misaligned video: the session fails. Correct sessions jitter ~1
        # refresh (17 ms); 25 ms is 1.5 refreshes.
        max_display_lag_spread=0.025,
        # s, display lag: video read from this long before each trial start
        # step's frame, so an early change (negative lag, misaligned video) is
        # seen and rejected.
        lag_search_before=0.1,
        # s, display lag: video read up to this long after each start step's
        # frame. Must hold the change even in a misaligned video, so that it is
        # rejected rather than missed: 2.5x max_display_lag.
        lag_search_after=0.5,
        # s, each trial's scene onset is searched up to the session display lag
        # plus this. 4x max_display_lag_spread; short because the largest
        # change in the window wins, and later ones (fast turns) would win.
        scene_onset_margin=0.1,
        # Grey levels: a trial start's scene change must change the 80x60
        # panel thumbnail by this much on average. Xestia_2026-07-30_1: most
        # switches change it by 2-33 levels, but trials whose walls stay and
        # only the objects appear by 1.4-2.0; the noise (median change in the
        # window) is at most 0.02. 1.0 catches all of them, 50x the noise.
        scene_change_min_change=1.0,
        # The scene change must be this many times the window's median
        # frame-to-frame change. Separates switches from the mouse's own
        # movement; on Xestia_2026-07-30_1 every switch is at least 14x the
        # median (most over 100x).
        scene_change_min_contrast=10.0,
    )

    @property
    def key_source(self):
        # Wait for the session's PROC (dlc.DLCProcessor, populated before
        # SignalsPhotodiode in the same run): it can arrive after the pickle, and
        # aligning before it would skip the photodiode check for good.
        from vr4mice.schema import dlc

        keys = InputVideo.fetch("KEY") + RawVideoSync.fetch("KEY")
        return vr4mice.State.proj() & keys & dlc.DLCProcessor.proj()

    def make(self, key):
        """Match each game step to an input video frame and store QA."""
        from vr4mice.analysis.inputs_videos import align_steps_to_frames_by_timestamps

        table_name = self.__class__.__name__
        if vr4mice.FailedSession.should_skip(key, table_name, logger):
            return

        # Missing inputs that are added later (a new batch): not a failure,
        # or FailedSession would skip the session for good. Retried next time.
        missing = None if InputVideo & key else self._obs_layout_missing(key)
        if missing:
            logger.warning(
                "Skipping %s for %s until %s",
                self.__class__.__name__,
                key["dataset"],
                missing,
            )
            return

        try:
            params = self.alignment_params
            start_time, step, step_time = (vr4mice.State & key).fetch1(
                "start_time", "step", "step_time"
            )
            start_time = float(np.ravel(start_time)[0])
            step_time = np.asarray(step_time, dtype=float)

            if InputVideo & key:
                row = self._align_camera(key, start_time, step_time, params)
            else:
                row = self._align_obs(key, start_time, step_time, params)

            # Steps and frames on the video clock (s); frames shown on screen.
            # step_video_time is kept so lookups match frame_ids (OBS: includes
            # the residual correction for dropped frames).
            step_video_time = row["step_video_time"]
            frame_times = row.pop("frame_times")
            row["step_frame_ids"] = row.pop("frame_ids")
            lag, n_trials = self._measure_display_lag(
                key, row, step_video_time, frame_times, params
            )
            row["frame_ids"] = align_steps_to_frames_by_timestamps(
                step_video_time + lag, frame_times
            )
            row["display_lag"] = lag
            row["display_lag_trials"] = n_trials
            row.update(
                self._measure_scene_onsets(
                    key, row, step_video_time, frame_times, params
                )
            )

            frame_ids = row["frame_ids"]
            n_outside = int((frame_ids < 0).sum())
            coverage = 1 - n_outside / max(len(frame_ids), 1)
            if coverage < params["min_step_coverage"]:
                raise ValueError(
                    f"{pathlib.Path(row['video_path']).name} covers {coverage:.1%} "
                    f"of the game steps ({len(step_time)} steps over "
                    f"{step_time[-1] - step_time[0]:.0f} s; minimum "
                    f"{params['min_step_coverage']:.0%}): another session's "
                    "video, or a cut recording?"
                )

            self.insert1(
                {
                    **key,
                    **row,
                    "alignment_params": params,
                    "n_steps": len(step_time),
                    "step": step,
                    "step_time": step_time,
                    "n_steps_outside_video": n_outside,
                }
            )
        except Exception as err:
            _record_failure(key["dataset"], table_name, err)
            return None

    @staticmethod
    def _obs_layout_missing(key):
        """What an OBS session still lacks to know its mouse-view panel, or None."""
        batch = vr4mice.DatasetBatch & key
        if not batch:
            return "it has a DatasetBatch row (run vr4mice.DatasetBatch.populate())"
        batch_name = batch.fetch1("batch_name")
        if not ObsVideoLayout & {"batch_name": batch_name}:
            return (
                f"ObsVideoLayout has a row for {batch_name} (its mouse-view panel "
                "in the recordings)"
            )
        return None

    @staticmethod
    def _scene_changes(row, frames, frame_times, before, after, params):
        """``find_scene_changes`` at ``frames``, from ``before`` frames to ``after`` s.

        ``after`` is converted to frames with the video's median frame interval.
        """
        from vr4mice.analysis.inputs_videos import find_scene_changes

        frame_interval = float(np.median(np.diff(frame_times)))
        return find_scene_changes(
            row["video_path"],
            row["visual_roi"],
            frames,
            seek_offset=row["seek_offset"],
            before=before,
            after=int(np.ceil(after / frame_interval)),
            min_change=params["scene_change_min_change"],
            min_contrast=params["scene_change_min_contrast"],
        )

    @classmethod
    def _measure_display_lag(cls, key, row, step_video_time, frame_times, params):
        """Step to screen delay (s) and trial starts measured (``alignment_params``).

        The median of (frame of the scene change - start step time) over up to
        ``display_lag_trials`` trial starts, where the scene switches at once.
        """
        from vr4mice.analysis.inputs_videos import switch_time, trial_start_steps

        step_frame_ids = np.asarray(row["step_frame_ids"])
        frame_times = np.asarray(frame_times, dtype=float)
        iti = np.asarray((vr4mice.MouseState & key).fetch1("iti"), dtype=float).ravel()
        n = min(len(iti), len(step_frame_ids))
        starts = trial_start_steps(iti[:n])
        starts = starts[step_frame_ids[starts] >= 0]
        n_trials = int(params["display_lag_trials"])
        if len(starts) > n_trials:
            starts = starts[
                np.unique(np.linspace(0, len(starts) - 1, n_trials).astype(int))
            ]
        changes = []
        if len(starts) and len(frame_times) > 1:
            frame_interval = float(np.median(np.diff(frame_times)))
            changes = cls._scene_changes(
                row,
                step_frame_ids[starts],
                frame_times,
                before=int(np.ceil(params["lag_search_before"] / frame_interval)),
                after=params["lag_search_after"],
                params=params,
            )
        # Timed between the frame before the change and the change, not half
        # a frame late at the change (switch_time)
        lags = np.array(
            [
                switch_time(frame_times, j, step_video_time[s]) - step_video_time[s]
                for s, j in zip(starts, changes)
                if j is not None and j < len(frame_times)
            ]
        )
        if len(lags) < params["min_display_lag_trials"]:
            raise ValueError(
                f"Scene change found at {len(lags)} of {len(starts)} trial starts "
                f"only (minimum {params['min_display_lag_trials']}) in "
                f"{pathlib.Path(row['video_path']).name}: too few trial starts "
                "in the video, or frames not showing the scene switches (frozen, "
                "black, wrong panel)?"
            )
        lag = float(np.median(lags))
        spread = float(np.median(np.abs(lags - lag)))
        max_lag, max_spread = (
            params["max_display_lag"],
            params["max_display_lag_spread"],
        )
        if not 0 < lag < max_lag or spread > max_spread:
            raise ValueError(
                f"Trial starts appear {lag * 1000:.0f} ms (spread "
                f"{spread * 1000:.0f} ms, {len(lags)} trials) after their steps "
                f"in {pathlib.Path(row['video_path']).name}; expected 0-"
                f"{max_lag * 1000:.0f} ms, spread under "
                f"{max_spread * 1000:.0f} ms: misaligned video?"
            )
        return lag, len(lags)

    @classmethod
    def _measure_scene_onsets(cls, key, row, step_video_time, frame_times, params):
        """Columns with the frame and delay of every trial's scene onset.

        Found like the display lag (largest scene change after the start step's
        frame), from the frame before the start step's (so a change on that
        frame is seen) to ``display_lag + scene_onset_margin`` after it.
        """
        from vr4mice.analysis.inputs_videos import scene_onsets, trial_start_steps

        step_frame_ids = np.asarray(row["step_frame_ids"])
        frame_times = np.asarray(frame_times, dtype=float)
        iti = np.asarray((vr4mice.MouseState & key).fetch1("iti"), dtype=float).ravel()
        starts = trial_start_steps(iti[: min(len(iti), len(step_frame_ids))])
        changes = [None] * len(starts)
        in_video = np.flatnonzero(step_frame_ids[starts] >= 0)
        if len(in_video) and len(frame_times) > 1:
            found = cls._scene_changes(
                row,
                step_frame_ids[starts[in_video]],
                frame_times,
                before=1,  # a change between this frame and the start's is seen
                after=row["display_lag"] + params["scene_onset_margin"],
                params=params,
            )
            for i, frame in zip(in_video, found):
                changes[i] = frame
        onset_frames, delays = scene_onsets(
            starts, changes, step_video_time, frame_times
        )
        return {
            "trial_start_steps": starts,
            "scene_onset_frames": onset_frames,
            "scene_onset_delay": delays,
        }

    @staticmethod
    def _frame_times(key, source):
        """Each input video frame's time on the video clock (s)."""
        if source == "camera":
            return np.asarray((InputVideo & key).fetch1("timestamps"), dtype=float)
        fps, n_frames = (RawVideoSync & key).fetch1("fps", "n_frames")
        return np.arange(n_frames) / fps

    @staticmethod
    def _align_camera(key, start_time, step_time, params):
        """Camera recording: match steps to frames on the camera timestamps."""
        from vr4mice.analysis.inputs_videos import (
            align_steps_to_frames_by_timestamps,
            step_alignment_qa,
            verify_sync_against_photodiode,
        )

        video_path, timestamps, visual_roi, sync_roi, seek_offset = (
            InputVideo & key
        ).fetch1("video_path", "timestamps", "visual_roi", "sync_roi", "seek_offset")
        step_unix_times = start_time + step_time
        frame_ids = align_steps_to_frames_by_timestamps(step_unix_times, timestamps)
        qa = step_alignment_qa(step_unix_times, timestamps, frame_ids)

        # The video and its timestamps must show the photodiode's sync pulses
        # at the photodiode's times (same clock)
        sync_match = None
        photodiode = vr4mice.SignalsPhotodiode & key
        if photodiode:
            pd_time, pd_read = photodiode.fetch1("photodiode_time", "photodiode_read")
            check = verify_sync_against_photodiode(
                video_path,
                sync_roi,
                timestamps,
                np.asarray(pd_time, dtype=float),
                np.asarray(pd_read, dtype=float),
                seek_offset=seek_offset,
            )
            sync_match = check["match_fraction"]
            if sync_match < params["min_sync_match"]:
                raise ValueError(
                    f"{pathlib.Path(video_path).name}: sync square edges at the "
                    f"camera timestamps match the photodiode for {sync_match:.0%} "
                    f"of {check['n_edges']} edges (median gap "
                    f"{check['median_gap'] * 1000:.0f} ms; minimum "
                    f"{params['min_sync_match']:.0%}): video and timestamps not "
                    "from the same recording, or another session?"
                )
        else:
            logger.warning(
                "%s: no SignalsPhotodiode, camera video not checked against it",
                key["dataset"],
            )
        return {
            "sync_match_fraction": sync_match,
            "seek_offset": seek_offset,
            "video_source": "camera",
            "align_method": "timestamps",
            "video_path": video_path,
            "visual_roi": visual_roi,
            "frame_ids": frame_ids,
            "median_abs_gap": qa["median_abs_gap"],
            "step_video_time": step_unix_times,
            "frame_times": np.asarray(timestamps, dtype=float),
        }

    @staticmethod
    def _align_obs(key, start_time, step_time, params):
        """OBS recording: match steps to frames with the photodiode sync edges.

        Without a photodiode, the generated sync signal stands in for it.
        """
        from vr4mice.analysis.inputs_videos import (
            align_steps_to_frames_by_photodiode,
            binarize_sync_trace,
        )

        photodiode = vr4mice.SignalsPhotodiode & key
        if photodiode:
            sync_time, sync_level, signal_type = photodiode.fetch1(
                "photodiode_time", "photodiode_read", "signal_type"
            )
            align_method, display_delay = "photodiode", None
            signal_options = {}
        else:
            sync_time, sync_level, signal_type = load_generated_signal(key)
            align_method = "generated_signal"
            display_delay = params["generated_signal_display_delay"]
            sync_time = sync_time + display_delay
            # clean 0/1 signal, possibly short pulses: no filter, min/max levels
            signal_options = {"pd_lowpass": False, "pd_level_percentiles": (0, 100)}
            logger.info(
                "%s: no photodiode, aligning on the generated sync signal",
                key["dataset"],
            )
        # Older PROC files have no signal_type; they used regular pulses
        signal_type = signal_type or "pulse"
        if signal_type not in ("pulse_geo", "pulse"):
            raise ValueError(
                f"Sync alignment needs a pulse or pulse_geo sync signal, "
                f"got {signal_type}"
            )
        sync_time = np.asarray(sync_time, dtype=float) - start_time
        if not (sync_time[0] < step_time[-1] and sync_time[-1] > step_time[0]):
            raise ValueError(
                f"{align_method} times ({sync_time[0]:.0f} to {sync_time[-1]:.0f} s "
                "game time) do not overlap the game steps: not on the game clock?"
            )
        # Present: checked by _obs_layout_missing before make's try
        batch_name = (vr4mice.DatasetBatch & key).fetch1("batch_name")
        visual_roi = (ObsVideoLayout & {"batch_name": batch_name}).fetch1("visual_roi")

        video_path = (RawVideo & key).fetch1("video_path")
        fps, sync_trace, seek_offset = (RawVideoSync & key).fetch1(
            "fps", "sync_trace", "seek_offset"
        )
        n_frames = len(sync_trace)
        video_df = pd.DataFrame(
            {
                "frame_ids": np.arange(n_frames),
                "timestamps": np.arange(n_frames) / fps,
                "signals": binarize_sync_trace(sync_trace),
            }
        )
        photodiode_df = pd.DataFrame(
            {
                # game time, the clock of step_time
                "time_stamp": sync_time,
                "photodiode_read": np.asarray(sync_level, dtype=float),
            }
        )
        frames, qa = align_steps_to_frames_by_photodiode(
            video_df,
            photodiode_df,
            step_time,
            regular_pulses=signal_type == "pulse",
            **signal_options,
        )
        # First frame at or after each step; -1 outside the recording
        frame_ids = np.full(len(step_time), -1, dtype=np.int64)
        inside = np.isfinite(frames)
        frame_ids[inside] = np.ceil(frames[inside] - 1e-9).astype(np.int64)
        frame_ids[(frame_ids < 0) | (frame_ids >= n_frames)] = -1
        return {
            "video_source": "obs",
            "align_method": align_method,
            "generated_signal_delay": display_delay,
            "video_path": video_path,
            "visual_roi": visual_roi,
            "frame_ids": frame_ids,
            "seek_offset": seek_offset,
            "pair_count": int(qa["pair_count"]),
            "sync_match_fraction": qa["pair_fraction"],
            "rms": qa["rms"],
            "offset": qa["offset"],
            "drift": qa["drift"],
            # video clock: frame / fps, steps at their fitted (fractional) frame
            "step_video_time": frames / fps,
            "frame_times": np.arange(n_frames) / fps,
        }

    @classmethod
    def align_step_to_frames(cls, key, timepoints: list, displayed: bool = True):
        """Return the first input video frame at or after each query time.

        Timepoints are in the ``State.step_time`` base and must lie within the
        session's step times (ValueError otherwise). Query times are mapped to
        the video clock by interpolating ``step_video_time``, the mapping
        ``frame_ids`` was built from, so a step's own time returns its
        ``step_frame_ids`` (or ``frame_ids`` when displayed) entry. When
        ``displayed`` is True, the display lag is added on the recording clock.
        Returns None for a query outside the input video.
        """
        from vr4mice.analysis.inputs_videos import align_steps_to_frames_by_timestamps

        step_time, step_video_time, source, display_lag = (cls & key).fetch1(
            "step_time", "step_video_time", "video_source", "display_lag"
        )
        step_time = np.asarray(step_time, dtype=float)
        min_time, max_time = np.min(step_time), np.max(step_time)

        for tp in timepoints:
            if not isinstance(tp, (int, float)):
                raise TypeError(f"Timepoint {tp} is not a number.")
            if not min_time <= tp <= max_time:
                raise ValueError(
                    f"Timepoint {tp} is out of bounds. Valid range: [{min_time:.3f}, {max_time:.3f}] seconds."
                )

        query_times = np.asarray(timepoints, dtype=float)
        if not query_times.size:
            return []

        frame_times = cls._frame_times(key, source)

        video_times = cls.to_video_clock(step_time, step_video_time, query_times)
        if displayed:
            video_times += display_lag
        frames = align_steps_to_frames_by_timestamps(video_times, frame_times)
        return [int(frame) if frame >= 0 else None for frame in frames]

    @staticmethod
    def to_video_clock(step_time, step_video_time, times):
        """Map game times (``step_time`` clock) to the video clock.

        Piecewise linear between steps on ``step_video_time``, the mapping
        ``frame_ids`` was built from (OBS: with the residual correction for
        dropped frames); NaN next to steps outside the video.
        """
        step_time = np.asarray(step_time, dtype=float)
        order = np.argsort(step_time, kind="stable")
        return np.interp(
            np.asarray(times, dtype=float),
            step_time[order],
            np.asarray(step_video_time, dtype=float)[order],
        )

    @classmethod
    def trial_frames(cls, key, trial: int, decision_xy=None) -> dict:
        """Displayed frames at the initiation, decision and end of a trial.

        Steps come from ``base_analysis.DataFrame`` (trial, iti, reward, x, y).
        Initiation is the trial's first non-ITI step; Decision the active step
        closest to ``decision_xy`` (x, y of ``DecisionPoints10Windows``), left
        out when None; Reward the first rewarded step, or "End (no reward)" the
        last active step of an unrewarded trial.

        Returns:
            {label: frame index (``frame_ids``), or None outside the video}
        """
        from vr4mice.schema.base_analysis import DataFrame

        df = DataFrame().get_data(
            key=key, columns=["step_time", "trial", "iti", "reward", "x", "y"]
        )
        if df is None or df is False:
            raise ValueError(f"No base_analysis.DataFrame for {key}")
        step_time, frame_ids = (cls & key).fetch1("step_time", "frame_ids")
        steps = pd.merge_asof(
            df.sort_values("step_time").reset_index(drop=True),
            pd.DataFrame(
                {
                    "step_time": np.asarray(step_time, dtype=float),
                    "frame_id": np.asarray(frame_ids),
                }
            ),
            on="step_time",
            direction="nearest",
        )
        in_trial = steps[steps["trial"] == trial]
        active = in_trial[in_trial["iti"] == 0]
        if active.empty:
            raise ValueError(f"Trial {trial} has no active steps in {key}")

        frames = {"Initiation": active["frame_id"].iloc[0]}
        if decision_xy is not None:
            x, y = (float(v) for v in decision_xy)
            distance = np.hypot(active["x"] - x, active["y"] - y)
            frames["Decision"] = active["frame_id"].loc[distance.idxmin()]
        rewarded = in_trial[in_trial["reward"] > 0]
        if len(rewarded):
            frames["Reward"] = rewarded["frame_id"].iloc[0]
        else:
            frames["End (no reward)"] = active["frame_id"].iloc[-1]
        return {k: (int(f) if f >= 0 else None) for k, f in frames.items()}

    @classmethod
    def plot_trial_frames(
        cls, key, trial: int, decision_xy=None, axes=None, size="common"
    ):
        """Plot the displayed frames of ``trial_frames`` (one axis per frame).

        Args:
            key: StepVideoFrame key.
            trial: Trial number (``base_analysis.DataFrame.trial``).
            decision_xy: (x, y) of the decision point, or None.
            axes: Axes to draw in (as many as frames); new figure when None.
            size: (width, height) of the panels, see ``get_frame``.

        Returns:
            The axes.
        """
        import matplotlib.pyplot as plt

        frames = cls.trial_frames(key, trial, decision_xy)
        if axes is None:
            _, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 2.6))
        for ax, (label, frame) in zip(np.ravel(axes), frames.items()):
            ax.axis("off")
            if frame is None:
                ax.set_title(f"{label}\n(outside the video)")
                continue
            ax.imshow(cls.get_frame(key, frame, size=size)[..., ::-1])  # BGR -> RGB
            ax.set_title(label)
        return axes

    @classmethod
    def get_frame(cls, key, frame_index: int, size="common"):
        """Return the mouse-view panel of frame `frame_index` (BGR, as read by OpenCV).

        Args:
            key: StepVideoFrame key.
            frame_index: Frame in ``video_path`` (from ``frame_ids``).
            size: (width, height) of the returned panel; "common" for the
                largest OBS panel (``ObsVideoLayout``, batch2: 948x535), the same
                for every setup so frames compare directly (the 316x237 camera
                panel, squeezed from 16:9 into 640x480, is stretched back); None
                for the native crop.
        """
        from vr4mice.analysis.inputs_videos import (
            crop_frame,
            read_video_frame,
            resize_frame,
        )

        video_path, visual_roi, seek_offset = (cls & key).fetch1(
            "video_path", "visual_roi", "seek_offset"
        )
        frame = read_video_frame(video_path, frame_index, seek_offset=seek_offset)
        panel = crop_frame(frame, visual_roi)
        if size is None:
            return panel
        if isinstance(size, str) and size == "common":
            rois = ObsVideoLayout.fetch("visual_roi")
            size = max((int(roi[2]), int(roi[3])) for roi in rois)
        return resize_frame(panel, size)


@schema
class FrameVisibility(dj.Computed):
    """Step-aligned visibility of the target and distractor in contrast videos.

    Pixel counts refer to a 316×237 panel for both video sources. Surface novelty
    is a fraction of the predicted 2-D silhouette first seen in the trial.
    Populated by the input video pipeline on machines with access to the recordings.
    """

    definition = """
    -> StepVideoFrame
    ---
    descriptors: <blob>  # aligned column arrays for steps with a displayed frame
    calibration: <blob>  # panel geometry, segmentation parameters and sample frames
    surface_fit: <blob>   # per-object fit status and fitted silhouette coefficients
    """

    @property
    def key_source(self):
        from vr4mice.schema.decision import SessionLabel

        labels = (SessionLabel & self._contrast_sets).fetch("KEY")
        return StepVideoFrame.proj() & (vr4mice.Dataset & labels).proj()

    _contrast_sets = [
        {"set_name": "contrast_white_target"},
        {"set_name": "contrast_black_target"},
    ]

    def make(self, key, *, frame_workers=1):
        """Populate one supported session and record session-specific failures."""
        from vr4mice.analysis.frame_visibility import validate_frame_workers
        from vr4mice.schema.decision import SessionLabel

        table_name = self.__class__.__name__
        if vr4mice.FailedSession.should_skip(key, table_name, logger):
            return

        label = (vr4mice.Dataset & key).fetch1("session_label")
        contrast = SessionLabel & {"session_label": label} & self._contrast_sets
        if not contrast:
            logger.warning(
                "Skipping FrameVisibility for %s: unsupported task %s",
                key["dataset"],
                label,
            )
            return

        set_name, stage_name = contrast.fetch1("set_name", "stage_name")
        frame_workers = validate_frame_workers(frame_workers)
        try:
            self._make_session(key, label, set_name, stage_name, frame_workers)
        except Exception as err:
            _record_failure(key["dataset"], table_name, err)

    @staticmethod
    def _object_flags(key, label, stage_name):
        """Whether a session shows a distractor and occluder slabs.

        Session settings (``GuiParams.distractor``, ``State.occlusion_type``)
        decide when recorded; otherwise the task label and stage.
        """
        occlusion_type = (vr4mice.State & key).fetch1("occlusion_type")
        gui = vr4mice.GuiParams & key
        distractor = gui.fetch1("distractor") if gui else None
        has_distractor = not label.startswith(("ar_det_", "ar_detection_"))
        if distractor is not None and np.size(distractor):
            flags = np.asarray(distractor, dtype=float)
            known = np.isfinite(flags)
            if known.any():
                has_distractor = bool(np.any(flags[known] != 0))
        has_occluders = stage_name in ("dual_occlusion", "multi_occlusion")
        if occlusion_type is not None and np.size(occlusion_type):
            modes = np.asarray(occlusion_type, dtype=float)
            if np.isfinite(modes).any():
                has_occluders = bool(np.any(np.isfinite(modes) & (modes != 0)))
        return has_distractor, has_occluders

    @staticmethod
    def _panel_reader(video):
        """Reader of RGB mouse-view panels (``PANEL_SIZE``) of a StepVideoFrame row."""
        from vr4mice.analysis.frame_visibility import PANEL_SIZE
        from vr4mice.analysis.inputs_videos import iter_video_panels

        def read_panels(frame_ids):
            for panel in iter_video_panels(
                video["video_path"],
                frame_ids,
                video["visual_roi"],
                PANEL_SIZE,
                seek_offset=video["seek_offset"],
            ):
                yield cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)

        return read_panels

    def _make_session(self, key, label, set_name, stage_name, frame_workers):
        from vr4mice.analysis.frame_visibility import describe_steps

        video = (StepVideoFrame & key).fetch1()
        steps = np.asarray(video["step"], dtype=np.int64).ravel()
        times = np.asarray(video["step_time"], dtype=float).ravel()
        if steps.size != times.size or steps.size != np.size(video["frame_ids"]):
            raise ValueError(
                "Step and time arrays must align with the displayed-frame mapping"
            )
        episode = (vr4mice.State & key).fetch1("episode")
        iti, x, z, target_left = (vr4mice.MouseState & key).fetch1(
            "iti", "x_pos", "z_pos", "obj_left"
        )
        has_distractor, has_occluders = self._object_flags(key, label, stage_name)

        descriptors, calibration, surface_fit = describe_steps(
            self._panel_reader(video),
            video["frame_ids"],
            episode,
            iti,
            np.column_stack((np.ravel(x), np.ravel(z))),
            target_left,
            target_is_white=set_name == "contrast_white_target",
            has_distractor=has_distractor,
            has_occluders=has_occluders,
            frame_workers=frame_workers,
        )
        step_index = descriptors["step_index"]
        descriptors.update(step=steps[step_index], step_time=times[step_index])
        self.insert1(
            {
                **key,
                "descriptors": descriptors,
                "calibration": calibration,
                "surface_fit": surface_fit,
            }
        )

    def fetch_dataframe(self):
        """Return the descriptor rows for a restriction to one dataset."""
        return pd.DataFrame(self.fetch1("descriptors"))

    @classmethod
    def screen_at_samples(cls, key):
        """Frame on screen at each ``TrialSampleTimes`` sample of one session.

        ``screen_at_times`` at the InterpolatedTrials (J-shaped) samples.
        """
        from vr4mice.schema.interpolated_trajectories import TrialSampleTimes

        return cls.screen_at_times(
            key,
            *(TrialSampleTimes & key).fetch1("trial", "trial_step", "step_time"),
        )

    @classmethod
    def screen_at_times(cls, key, trial, trial_step, sample_time):
        """Frame on screen at given trial samples of one session.

        Each sample time is mapped to the video clock (``step_video_time``)
        and takes the last described frame captured at or before it: the
        screen as recorded, so the display lag is already in the frames.

        Args:
            key: Session key.
            trial, trial_step: Trial and sample index of each sample.
            sample_time: Sample times, game seconds (``State.step_time``).

        Returns:
            Dict of arrays aligned with the samples: ``trial``, ``trial_step``,
            ``step_time`` (game s), ``video_time``, ``frame_id`` and
            ``step_index`` of the frame on screen (NaN without one), and
            ``scene_shown`` (False while the screen still shows the previous
            scene, see ``trial_scene_shown``); plus the session's
            ``descriptors`` and ``frame_times`` for further lookups.
        """
        from vr4mice.analysis.frame_visibility import (
            trial_scene_shown,
            visibility_at_times,
        )

        sample_time = np.asarray(sample_time, dtype=float)
        descriptors = (cls & key).fetch1("descriptors")
        step_time, step_video_time, source, starts, onset_frames = (
            StepVideoFrame & key
        ).fetch1(
            "step_time",
            "step_video_time",
            "video_source",
            "trial_start_steps",
            "scene_onset_frames",
        )
        iti = np.asarray((vr4mice.MouseState & key).fetch1("iti"), dtype=float).ravel()
        frame_times = StepVideoFrame._frame_times(key, source)
        video_time = StepVideoFrame.to_video_clock(
            step_time, step_video_time, sample_time
        )
        shown = visibility_at_times(
            descriptors, frame_times, video_time, columns=("frame_id", "step_index")
        )
        scene_shown = trial_scene_shown(
            sample_time,
            shown["frame_id"],
            shown["step_index"],
            step_time,
            iti,
            starts,
            onset_frames,
        )
        return {
            "trial": np.asarray(trial, dtype=np.int64),
            "trial_step": np.asarray(trial_step, dtype=np.int64),
            "step_time": sample_time,
            "video_time": video_time,
            "frame_id": shown["frame_id"],
            "step_index": shown["step_index"],
            "scene_shown": scene_shown,
            "descriptors": descriptors,
            "frame_times": frame_times,
        }

    def trial_progress(self):
        """Return visibility on the InterpolatedTrials samples of each trial.

        Sample times come from ``interpolated_trajectories.TrialSampleTimes``,
        so ``trial_step`` is the same moment as in InterpolatedTrials. Each
        sample time is mapped to the video clock (``step_video_time``) and
        takes the last described frame captured at or before it: the screen as
        recorded, so the display lag is already in the frames.

        Returns:
            One row per dataset, trial and ``trial_step``
            (``trial_length * n_points``) with the sample's ``step_time``, the
            ``t_px``, ``d_px`` and ``total_visible_px`` of the frame on screen
            (NaN without a frame), ``t_new_surf`` and ``d_new_surf`` (silhouette
            fraction newly revealed since the trial's previous sample, 0 at its
            first), and ``scene_shown``: False while the screen still shows the
            previous scene (display lag and the trial's own scene onset,
            ``StepVideoFrame.scene_onset_frames``; the display lag alone for
            trials without a detected onset). Sessions without TrialSampleTimes
            are skipped; an empty frame with these columns when none is left.
        """
        from vr4mice.analysis.frame_visibility import (
            surface_revealed_between,
            visibility_at_times,
        )
        from vr4mice.schema.interpolated_trajectories import TrialSampleTimes

        keys = self.fetch("KEY")
        with_samples = (self & TrialSampleTimes).fetch("KEY")
        if len(with_samples) < len(keys):
            logger.warning(
                "%d of %d sessions have no TrialSampleTimes yet: populate it",
                len(keys) - len(with_samples),
                len(keys),
            )
        parts = []
        for key in with_samples:
            samples = self.screen_at_samples(key)
            values = visibility_at_times(
                samples["descriptors"], samples["frame_times"], samples["video_time"]
            )
            values.update(
                surface_revealed_between(
                    samples["descriptors"],
                    samples["frame_times"],
                    samples["video_time"],
                    samples["trial"],
                )
            )
            values["scene_shown"] = samples["scene_shown"]
            parts.append(
                pd.DataFrame(
                    {
                        "dataset": key["dataset"],
                        "trial": samples["trial"],
                        "trial_step": samples["trial_step"],
                        "step_time": samples["step_time"],
                        **values,
                    }
                )
            )
        columns = [
            "dataset",
            "trial",
            "trial_step",
            "step_time",
            "t_px",
            "d_px",
            "total_visible_px",
            "t_new_surf",
            "d_new_surf",
            "scene_shown",
        ]
        return (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=columns)
        )


@schema
class MouseVisionSamples(dj.Computed):
    """Approximate mouse view of the target and distractor at each trial sample.

    For each interpolated trial sample (active trial phase only) whose frame
    on screen shows the trial's scene (``FrameVisibility.screen_at_times``),
    the panel is segmented with the session's ``FrameVisibility`` calibration,
    projected into the eye's angular field and filtered with the mouse
    contrast sensitivity function (``analysis.mouse_vision_filter``). The eye
    is at the head centre (x, y) at a fixed height, with the gaze along
    ``head_direction_deg``, circularly interpolated from body heading plus head
    angle. ``heading_dir`` retains the circular body heading, and
    ``heading_correction_deg`` is its difference from the stored body spline. Samples cover every
    interpolated trial, in trial order: the J-shaped trials of
    ``InterpolatedTrials`` (``j_shaped`` True) and the others, changes of mind
    and wandering trials, of ``ChangeOfMindTrials`` (``j_shaped`` False). The visual field
    limit applies to each ray, not to the heading: a heading beyond
    ``field_half_width_deg`` can still see part of the screen. Per object
    (``t_`` target, ``d_`` distractor): ``screen_deg2``, the solid angle of
    the object on the screen seen from the eye, whatever the gaze;
    ``visible_deg2``, the part of it inside the visual field (never more:
    ``1 - visible / screen`` is the share out of view); and ``peak``, the
    peak filtered response on the visible part (threshold units, 1 =
    detection threshold). The distractor is 0 in tasks without one. NaN for
    samples without a frame showing the trial's scene. ``params`` holds
    everything the values depend on: rebuilding ``TrialSampleTimes``,
    ``ChangeOfMindTrials`` or ``FrameVisibility`` deletes the row. Populated by the input video
    pipeline on machines with access to the recordings.
    """

    definition = """
    -> FrameVisibility
    -> interpolated_trajectories.TrialSampleTimes
    -> interpolated_trajectories.ChangeOfMindTrials
    ---
    params: <blob>       # all parameters used: model_params, screen, calibration, CSF, segmentation, heading
    descriptors: <blob>  # column arrays, one entry per interpolated trial sample (J-shaped and change of mind)
    """

    # Parameters of make(), stored in each row (params) with the filter's
    # screen, calibration and CSF settings. Changing one needs a repopulate.
    model_params = dict(
        # deg per angular grid node: Nyquist 2 cpd, 5x the CSF cutoff (0.4 cpd).
        # Halving it changed visible areas by < 0.3% in the pilot.
        deg_per_px=0.25,
        # deg, margin of the filtered grid around the screen (zero contrast:
        # room for the filter's spread at the screen border)
        margin_deg=5.0,
        # mm, eye above the floor. Not measured: assumed. 10 or 20 mm changed
        # the pilot's per-object energy by up to 15%.
        eye_height_mm=15.0,
        # cm, rig y of the main screen (x/y centred on the 54 cm arena)
        screen_y_cm=27.0,
        # deg, visual field half-width around the head axis (blind sector
        # behind), applied to each ray
        field_half_width_deg=150.0,
        # deg, visual field elevation range (lower, upper)
        field_elevation_deg=(-60.0, 85.0),
    )

    def make(self, key, *, frame_workers=1):
        """Populate one session and record session-specific failures."""
        from vr4mice.analysis.frame_visibility import validate_frame_workers

        table_name = self.__class__.__name__
        if vr4mice.FailedSession.should_skip(key, table_name, logger):
            return
        frame_workers = validate_frame_workers(frame_workers)
        try:
            self.insert1(self._compute(key, frame_workers))
        except Exception as err:
            _record_failure(key["dataset"], table_name, err)

    @classmethod
    def _inputs(cls, key):
        """Samples, eye poses and filter configuration of one session."""
        from dataclasses import asdict
        from functools import partial

        from vr4mice.analysis import mouse_vision_filter as mv
        from vr4mice.analysis.frame_visibility import (
            BLACK,
            PANEL_SIZE,
            WHITE,
            segment_frame,
        )
        from vr4mice.schema.decision import SessionLabel
        from vr4mice.schema.interpolated_trajectories import trial_samples

        label = (vr4mice.Dataset & key).fetch1("session_label")
        set_name, stage_name = (
            SessionLabel & {"session_label": label} & FrameVisibility._contrast_sets
        ).fetch1("set_name", "stage_name")
        has_distractor, has_occluders = FrameVisibility._object_flags(
            key, label, stage_name
        )
        target, distractor = (
            (WHITE, BLACK) if set_name == "contrast_white_target" else (BLACK, WHITE)
        )

        poses = trial_samples(key)
        samples = FrameVisibility.screen_at_times(
            key,
            poses["trial"].to_numpy(),
            poses["trial_step"].to_numpy(),
            poses["step_time"].to_numpy(),
        )
        x, y = poses["x"].to_numpy(), poses["y"].to_numpy()
        heading = poses["heading_dir"].to_numpy(dtype=float)
        stored_heading = poses["stored_heading_dir"].to_numpy(dtype=float)
        p = cls.model_params
        eyes = mv.rig_eye_position(
            x, y, screen_y_cm=p["screen_y_cm"], eye_height_mm=p["eye_height_mm"]
        )
        seg_params = (FrameVisibility & key).fetch1("calibration")["parameters"]
        shown = samples["scene_shown"] & np.isfinite(samples["frame_id"])
        if seg_params is None:  # no active frame in the session
            shown[:] = False
        screen = mv.ScreenGeometry(width_px=PANEL_SIZE[0], height_px=PANEL_SIZE[1])
        calib = mv.DisplayCalibration()
        params = mv.MouseVisionParams(mask_dilate_deg=0)
        object_labels = {"t": target, "d": distractor if has_distractor else None}
        return {
            "samples": samples,
            "j_shaped": poses["j_shaped"].to_numpy(dtype=bool),
            "frame_ids": np.where(
                shown, np.nan_to_num(samples["frame_id"], nan=-1), -1
            ).astype(np.int64),
            "eyes": eyes,
            "heading_dir": heading,
            "head_direction_deg": poses["head_direction_deg"].to_numpy(dtype=float),
            # deg, circular minus stored (Interpolated/ChangeOfMind) heading_dir
            "heading_corrections": (heading - stored_heading + 180) % 360 - 180,
            "read_panels": FrameVisibility._panel_reader(
                (StepVideoFrame & key).fetch1()
            ),
            "filter": dict(
                segment=partial(
                    segment_frame, params=seg_params, has_occluders=has_occluders
                ),
                object_labels=object_labels,
                screen=screen,
                calib=calib,
                params=params,
                deg_per_px=p["deg_per_px"],
                margin_deg=p["margin_deg"],
                field_half_width_deg=p["field_half_width_deg"],
                field_elevation_deg=p["field_elevation_deg"],
            ),
            "params": {
                **p,
                "screen": asdict(screen),
                "calibration": asdict(calib),
                "csf": asdict(params),
                "segmentation": {
                    "parameters": seg_params,
                    "has_occluders": has_occluders,
                    "object_labels": object_labels,
                },
                "eye": "head centre: InterpolatedTrials / ChangeOfMindTrials x, y",
                "heading": "OfflineKinematics heading_dir + head_angle, cubic spline on the "
                "circle at the InterpolatedTrials / ChangeOfMindTrials samples "
                "(interpolated_trajectories.trial_samples)",
                "samples": "every interpolated trial: InterpolatedTrials "
                "(J-shaped, times from TrialSampleTimes) and ChangeOfMindTrials",
            },
        }

    @classmethod
    def _compute(cls, key, frame_workers=1):
        """Row of one session."""
        from vr4mice.analysis.mouse_vision_filter import describe_samples

        inputs = cls._inputs(key)
        samples, eyes = inputs["samples"], inputs["eyes"]
        values = describe_samples(
            inputs["read_panels"],
            inputs["frame_ids"],
            eyes,
            inputs["head_direction_deg"],
            **inputs["filter"],
            frame_workers=frame_workers,
        )
        descriptors = {
            "trial": samples["trial"],
            "trial_step": samples["trial_step"],
            "step_time": samples["step_time"],
            "j_shaped": inputs["j_shaped"],
            "frame_id": inputs["frame_ids"],
            "eye_x_mm": eyes[:, 0],
            "eye_distance_mm": eyes[:, 1],
            "heading_dir": inputs["heading_dir"],
            "head_direction_deg": inputs["head_direction_deg"],
            "heading_correction_deg": inputs["heading_corrections"],
            **values,
        }
        return {**key, "params": inputs["params"], "descriptors": descriptors}

    def trial_progress(self):
        """Return the descriptors of each sample, one row per dataset, trial and
        ``trial_step``, to merge with ``FrameVisibility.trial_progress``."""
        parts = [
            pd.DataFrame({"dataset": key["dataset"], **descriptors})
            for key, descriptors in zip(*self.fetch("KEY", "descriptors"))
        ]
        columns = [
            "dataset",
            "trial",
            "trial_step",
            "step_time",
            "j_shaped",
            "frame_id",
            "eye_x_mm",
            "eye_distance_mm",
            "heading_dir",
            "head_direction_deg",
            "heading_correction_deg",
            "t_screen_deg2",
            "t_visible_deg2",
            "t_peak",
            "d_screen_deg2",
            "d_visible_deg2",
            "d_peak",
        ]
        return (
            pd.concat(parts, ignore_index=True).reindex(columns=columns)
            if parts
            else pd.DataFrame(columns=columns)
        )

    @classmethod
    def plot_sample(cls, key, trial, trial_step, axes=None):
        """Show how one sample is measured, to check masks and pose by eye.

        Recomputes the sample from the inputs: the panel, its segmentation,
        and the filtered response in the eye's field with the projected
        object outlines (target solid, distractor dashed).

        Returns:
            The axes and the measured values.
        """
        import matplotlib.pyplot as plt

        from vr4mice.analysis import mouse_vision_filter as mv
        from vr4mice.analysis.frame_visibility import PANEL_SIZE

        inputs = cls._inputs(key)
        samples = inputs["samples"]
        (index,) = np.flatnonzero(
            (samples["trial"] == trial) & (samples["trial_step"] == trial_step)
        )
        frame_id = int(inputs["frame_ids"][index])
        if frame_id < 0:
            raise ValueError(
                f"Trial {trial} step {trial_step} has no frame showing the trial"
            )
        eye, heading = inputs["eyes"][index], float(inputs["head_direction_deg"][index])
        config = inputs["filter"]
        (rgb,) = inputs["read_panels"]([frame_id])
        labels = config["segment"](rgb)
        masks = {
            p: labels == v for p, v in config["object_labels"].items() if v is not None
        }
        grid = mv.screen_grid(
            eye,
            heading,
            config["screen"],
            deg_per_px=config["deg_per_px"],
            margin_deg=config["margin_deg"],
            field_half_width_deg=config["field_half_width_deg"],
            field_elevation_deg=config["field_elevation_deg"],
        )
        if grid is None:
            raise ValueError("The screen is outside the visual field at this sample")
        scene = mv.mouse_vision_filter(
            rgb,
            eye,
            heading,
            masks,
            config["screen"],
            config["calib"],
            config["params"],
            grid,
        )
        if axes is None:
            _, axes = plt.subplots(1, 3, figsize=(15, 3.6))
        axes[0].imshow(rgb)
        axes[0].set_title(f"Frame {frame_id} ({PANEL_SIZE[0]}x{PANEL_SIZE[1]})")
        axes[1].imshow(labels, cmap="viridis", vmin=0, vmax=3, interpolation="nearest")
        axes[1].set_title("Segmentation")
        extent = [
            scene["az_deg"][0],
            scene["az_deg"][-1],
            scene["el_deg"][-1],
            scene["el_deg"][0],
        ]
        limit = np.percentile(np.abs(scene["filtered"]), 99) or 1.0
        axes[2].imshow(
            scene["filtered"], extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        for (prefix, mask), style in zip(scene["masks"].items(), ("-", "--")):
            if mask.any():
                axes[2].contour(
                    scene["az_deg"],
                    scene["el_deg"],
                    mask,
                    levels=[0.5],
                    colors="k",
                    linestyles=style,
                )
        axes[2].set(
            xlabel="Azimuth (deg, + right)",
            ylabel="Elevation (deg)",
            title=f"Filtered, eye {eye[1]:.0f} mm from screen, heading {heading:.0f} deg",
        )
        for ax in axes[:2]:
            ax.axis("off")
        return axes, mv.measure_sample((rgb, eye, heading), **config)


@schema
class ObjectGeometry(dj.Computed):
    """Distance and bearing from the mouse to the task's sites, per sample.

    Same rows and pose as ``MouseVisionSamples`` (head centre and circular
    head direction at each sample of every interpolated trial, J-shaped or not:
    ``j_shaped``). Sites
    (``analysis.object_geometry``), fixed left and right so the same rows serve
    left/right and target/distractor analyses (``assign_roles``):

    - ``left_object``, ``right_object``: the virtual objects, at Unity
      ``(-+spread, target_distance)`` from the recorded trial settings.
      Missing settings fall back to a constant value in ``GuiParams``;
    - ``left_edge``, ``right_edge``: the inner edges of the slit walls, at
      ``(-+aperture / 2, slit_depth / 2)``; NaN in trials without slit walls
      (``State.occlusion_type`` 0 or unknown). Aperture 12 has walls (at
      +-6). The central wall of type 2 is not described;
    - ``left_port``, ``right_port``: the report ports, the mean rewarded
      position of each side (``BoxDataFrame`` ``l_reward_*``, ``r_reward_*``).

    Per site ``{site}_distance_cm`` and ``{site}_bearing_deg`` (0 ahead,
    positive to the mouse's right), arena-equivalent for the Unity sites, which
    also get ``{site}_distance_unity`` and ``{site}_bearing_unity_deg``. Per
    sample also ``target_left`` (the trial's target side, 1 left, 0 right,
    from ``MouseState.obj_left``), ``aperture`` and ``occlusion_type``. NaN
    where the pose is unknown. ``BoxDataFrame`` (the ports) is a declared
    parent: a session without it waits instead of failing.
    """

    definition = """
    -> MouseVisionSamples
    -> base_analysis.BoxDataFrame
    ---
    params: <blob>       # coordinate map, site positions and their sources, conventions
    descriptors: <blob>  # column arrays, one entry per MouseVisionSamples sample
    """

    def make(self, key):
        """Populate one session and record session-specific failures."""
        table_name = self.__class__.__name__
        if vr4mice.FailedSession.should_skip(key, table_name, logger):
            return
        if not self._parent_is_current(key):
            # Not a failure of this session: it would stay skipped after the
            # parent is rebuilt
            logger.warning(
                "%s: MouseVisionSamples of %s lacks absolute head direction or "
                "trial-set labels: drop and repopulate it first",
                table_name,
                key["dataset"],
            )
            return
        try:
            self.insert1(self._compute(key))
        except Exception as err:
            _record_failure(key["dataset"], table_name, err)

    @staticmethod
    def _parent_is_current(key):
        """Whether the MouseVisionSamples row has head directions and trial-set labels."""
        return {"head_direction_deg", "j_shaped"}.issubset(
            (MouseVisionSamples & key).fetch1("descriptors")
        )

    @staticmethod
    def _per_trial(values, trials, name):
        """Per-sample values of a per-trial array indexed ``[trial - 1]``."""
        values = np.asarray(values, dtype=float).ravel()
        if trials.size and (trials.min() < 1 or trials.max() > values.size):
            raise ValueError(
                f"{name} has {values.size} trials; samples reach trial {trials.max()}"
            )
        return values[trials - 1]

    @classmethod
    def _inputs(cls, key):
        """Pose, per-trial settings and site positions of one session."""
        from vr4mice.analysis import object_geometry as sg
        from vr4mice.analysis.analysis import resolve_unity_arena_size

        samples = (MouseVisionSamples & key).fetch1("descriptors")
        screen_y_cm = (MouseVisionSamples & key).fetch1("params")["screen_y_cm"]
        trial = np.asarray(samples["trial"], dtype=np.int64)
        pose = {
            "x_cm": np.asarray(samples["eye_x_mm"], dtype=float) / 10.0,
            "y_cm": screen_y_cm - np.asarray(samples["eye_distance_mm"], float) / 10,
            "heading_deg": np.asarray(samples["head_direction_deg"], dtype=float),
        }

        metadata = (vr4mice.Metadata & key).fetch1()
        aperture = metadata["slit_size"]
        gui = (vr4mice.GuiParams & key).fetch1() if vr4mice.GuiParams & key else {}

        def target_setting(fields, gui_field):
            for field in fields:
                values = metadata.get(field)
                if values is not None and np.size(values):
                    source = f"Metadata.{field}"
                    if np.size(values) != np.size(aperture):
                        raise ValueError(f"{source} must contain one value per trial")
                    return cls._per_trial(values, trial, source), source

            source = f"GuiParams.{gui_field}"
            values = np.unique(np.asarray(gui.get(gui_field), dtype=float))
            if values.size != 1 or not np.isfinite(values[0]):
                raise ValueError(
                    f"{source} must have one finite constant value when "
                    f"per-trial {fields[0]} is unavailable"
                )
            return np.full(trial.shape, values[0]), source

        spread, spread_source = target_setting(
            ("target_from_midline",), "target_spread_param"
        )
        object_z, distance_source = target_setting(
            ("target_distance", "targets_z_pos"), "target_distance_param"
        )
        occlusion_type = (vr4mice.State & key).fetch1("occlusion_type")
        per_trial = {
            "aperture": cls._per_trial(aperture, trial, "Metadata.slit_size"),
            "object_z": object_z,
            "slit_depth": cls._per_trial(
                metadata["trial_slit_depth"], trial, "Metadata.trial_slit_depth"
            ),
            "occlusion_type": cls._per_trial(
                occlusion_type, trial, "State.occlusion_type"
            ),
        }

        episode = (vr4mice.State & key).fetch1("episode")
        obj_left, iti = (vr4mice.MouseState & key).fetch1("obj_left", "iti")
        sides, mixed = sg.trial_values(
            episode, obj_left, np.asarray(iti, float).ravel() == 0
        )
        target_left = np.array([sides.get(int(t), np.nan) for t in trial])

        box = (base_analysis.BoxDataFrame & key).fetch1()
        ports = {
            f"{side}_port": tuple(
                float(np.ravel(box[f"{side[0]}_reward_{axis}"])[0])
                if box.get(f"{side[0]}_reward_{axis}") is not None
                else np.nan
                for axis in ("x", "z")  # BoxDataFrame "z" is arena y (cm)
            )
            for side in ("left", "right")
        }
        arena_size = np.asarray(resolve_unity_arena_size(key), dtype=float)
        arena = sg.ArenaMap(arena_size)
        spreads = np.unique(spread)
        return {
            "samples": samples,
            "pose": pose,
            "per_trial": per_trial,
            "target_left": target_left,
            "sites": sg.unity_sites(
                spread,
                per_trial["object_z"],
                per_trial["aperture"],
                per_trial["slit_depth"],
                per_trial["occlusion_type"],
            ),
            "ports": ports,
            "arena": arena,
            "params": {
                "unity_arena_size": arena_size.tolist(),
                "cm_per_unity": {"x": arena.cm_per_x, "z": arena.cm_per_z},
                "screen_y_cm": float(screen_y_cm),
                "object_spread_unity": (
                    spreads.item() if spreads.size == 1 else spreads.tolist()
                ),
                "object_z_unity": sorted(
                    set(np.unique(per_trial["object_z"]).tolist())
                ),
                "slit_depth_unity": sorted(
                    set(np.unique(per_trial["slit_depth"]).tolist())
                ),
                "ports_cm": {name: list(xy) for name, xy in ports.items()},
                "trials_with_mixed_target_side": mixed,
                "sources": {
                    "pose": "MouseVisionSamples descriptors (head centre, circular absolute head direction)",
                    "objects": f"{spread_source}, {distance_source}",
                    "edges": "Metadata.slit_size, Metadata.trial_slit_depth, "
                    "State.occlusion_type",
                    "ports": "BoxDataFrame l_reward_x/z, r_reward_x/z",
                    "target_left": "MouseState.obj_left over each trial's non-ITI steps",
                },
                "bearing": "deg from the gaze, positive to the mouse's right",
            },
        }

    @classmethod
    def _compute(cls, key):
        """Row of one session."""
        from vr4mice.analysis.object_geometry import describe_sites

        inputs = cls._inputs(key)
        samples, pose = inputs["samples"], inputs["pose"]
        descriptors = {
            "trial": np.asarray(samples["trial"]),
            "trial_step": np.asarray(samples["trial_step"]),
            "step_time": np.asarray(samples["step_time"]),
            "j_shaped": np.asarray(samples["j_shaped"], dtype=bool),
            "target_left": inputs["target_left"],
            "aperture": inputs["per_trial"]["aperture"],
            "occlusion_type": inputs["per_trial"]["occlusion_type"],
            **describe_sites(
                pose["x_cm"],
                pose["y_cm"],
                pose["heading_deg"],
                inputs["sites"],
                inputs["ports"],
                inputs["arena"],
            ),
        }
        return {**key, "params": inputs["params"], "descriptors": descriptors}

    def trial_progress(self, roles=False):
        """Return the descriptors of each sample, one row per dataset, trial and
        ``trial_step``, to merge with ``MouseVisionSamples.trial_progress``.

        Args:
            roles: Also add ``target_*`` and ``distractor_*`` columns
                (``object_geometry.assign_roles``).
        """
        from vr4mice.analysis.object_geometry import assign_roles

        parts = [
            pd.DataFrame({"dataset": key["dataset"], **descriptors})
            for key, descriptors in zip(*self.fetch("KEY", "descriptors"))
        ]
        if not parts:
            return pd.DataFrame(columns=["dataset", "trial", "trial_step"])
        df = pd.concat(parts, ignore_index=True)
        return assign_roles(df) if roles else df
