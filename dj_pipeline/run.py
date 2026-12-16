import os
import argparse
import sys

from base_actions.connect import connect
from vr4mice.utils.bootstrap import configure_runtime
from vr4mice.utils.logger import Logger

logger = Logger.get_logger()


"""
    Pool of commands

    Modes:
    "connect": connect to the database
    "populate": populate the raw data from files
    "fetch": create .npy file for dropdown menu
    "analysis": perform data analysis: populate base_analysis
    "summary": generate summary plots: populate summary plots
    "dlc": process DeepLabCut data: populate dlc tables
    "update": sync missing data in existing tables
    "sync_days": synchronize days in the dataset (process raw .npy files)
    "interp": interpolate trajectories and compute kinematics
    "latency": compute latencies based on photodiode signals
    "inputs_videos": align input video frames and compute visibility descriptors
    "decision": analyze decision-making metrics
    "info_maps": compute information maps per occlusion level
    "np_sync": align VR time to Neuropixels time via barcodes (requires the
        np_pipeline package/repo; skips gracefully, without affecting any other
        mode, if it isn't installed or no dataset has a linked NP recording yet)
    "maintenance": rebuild DataJoint lineage tables (one-time setup)
"""


def create_folder_if_not_exist(folder_path):
    if not os.path.exists(folder_path):
        try:
            os.makedirs(folder_path)
            logger.info(f"Folder '{folder_path}' created successfully.")
        except OSError as e:
            logger.warning(f"Error: {e}")
            exit(1)
    else:
        logger.debug(f"Folder '{folder_path}' already exists.")


def check_folder_existence(folder_path):
    if not os.path.exists(folder_path):
        logger.warning(f"Folder '{folder_path}' does not exist. Exiting.")
        sys.exit(1)
    else:
        logger.debug(f"Folder '{folder_path}' exists.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to handle AWS or local execution."
    )
    parser.add_argument(
        "--aws", action="store_true", help="Enable AWS-specific execution."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging (DEBUG level).",
    )

    parser.add_argument(
        "mode",
        choices=[
            "connect",
            "populate",
            "analysis",
            "summary",
            "fetch",
            "dlc",
            "interp",
            "ar_paper",
            "latency",
            "sync_days",
            "inputs_videos",
            "decision",
            "info_maps",
            "np_sync",
            "maintenance",
        ],
        help="Mode to execute: 'connect', 'populate', 'summary', 'dlc', 'fetch', 'sync_days', 'analysis', 'inputs_videos', 'decision', 'info_maps', 'np_sync', 'maintenance'",
    )

    args = parser.parse_args()

    logger = configure_runtime(verbose=args.verbose, debug=args.verbose)
    connect(tag="")

    if args.mode == "connect":
        from vr4mice.schema import base, base_analysis, dlc, vr4mice, barcodes

        pass

    elif args.mode == "populate":
        from vr4mice.actions.populate_rig import populate_rig
        from vr4mice.schema import base, vr4mice
        from vr4mice.utils.populate_helpers import populate_pending

        if args.aws:
            path = "/data/processed"
            move = False
        else:
            path = "/data/data"
            move = True

        check_folder_existence(path)
        # Intentionally not calling sync_days here: day synchronization should be
        # run explicitly via the "sync_days" mode when needed, rather than on every
        # populate run.
        populate_rig(path=path, move=move)
        populate_pending(vr4mice.Collab, vr4mice.Dataset, logger=logger)
        populate_pending(base.Base, vr4mice.Dataset, logger=logger)
        vr4mice.Batch.insert(vr4mice.Batch.contents, skip_duplicates=True)
        vr4mice.DatasetBatch().populate()

    elif args.mode == "analysis":
        from vr4mice.schema import base_analysis, vr4mice
        from vr4mice.utils.populate_helpers import (
            behavior_dataset_source,
            populate_pending,
        )

        # NOTE: populate has to be run before

        create_folder_if_not_exist("/data/summary_plots")
        populate_pending(
            base_analysis.DataFrame, behavior_dataset_source(), logger=logger
        )
        populate_pending(
            base_analysis.BoxDataFrame, base_analysis.DataFrame, logger=logger
        )
        populate_pending(
            base_analysis.GitCommit, base_analysis.DataFrame, logger=logger
        )

    elif args.mode == "summary":
        from vr4mice.schema import base_analysis, summary_emails, vr4mice
        from vr4mice.utils.populate_helpers import populate_pending

        populate_pending(
            base_analysis.SummaryPlots,
            base_analysis.DataFrame & base_analysis.BoxDataFrame,
            logger=logger,
        )
        summary_emails.send_pending_summary_emails(logger=logger, prompt=True)

    elif args.mode == "dlc":
        # NOTE: populate and analysis have to be run before
        from vr4mice.schema import dlc, vr4mice, barcodes
        from vr4mice.utils.populate_helpers import populate_pending

        create_folder_if_not_exist("/data/summary_plots")

        # Sole entry point for vr4mice.DLC (intentionally excluded from
        # populate_rig()'s ingestion targets). Works regardless of pickle
        # location, including DLC files that arrive after raw ingest.
        # Load-bearing invariant: DLC.make treats missing DLC/PROC files as
        # transient (log + return, no FailedSession row). If that changes,
        # late-arriving datasets would be blacklisted by should_skip().
        vr4mice.DLC().populate(pending_only=True)

        populate_pending(dlc.DLCProcessor, vr4mice.DLC, logger=logger)
        populate_pending(
            barcodes.TeensyTTL,
            barcodes.TeensyTTL.key_source,
            logger=logger,
        )
        populate_pending(
            barcodes.TeensyBarcodes,
            barcodes.TeensyBarcodes.key_source,
            logger=logger,
        )
        populate_pending(dlc.DLCKptsDf, vr4mice.DLC, logger=logger)
        populate_pending(dlc.SyncDLCKptsDf, dlc.DLCKptsDf, logger=logger)
        populate_pending(dlc.OfflineKinematics, dlc.SyncDLCKptsDf, logger=logger)

    elif args.mode == "interp":

        from vr4mice.schema import (
            base_analysis,
            interpolated_trajectories,
            session_metrics,
            vr4mice,
        )
        from vr4mice.utils.populate_helpers import (
            behavior_dataset_source,
            populate_pending,
        )

        populate_pending(
            session_metrics.SessionMetrics,
            behavior_dataset_source(),
            logger=logger,
        )
        populate_pending(
            session_metrics.TrialMetrics, base_analysis.DataFrame, logger=logger
        )

        populate_pending(
            interpolated_trajectories.InterpolatedTrials,
            base_analysis.DataFrame,
            logger=logger,
        )
        populate_pending(
            interpolated_trajectories.TrialSampleTimes,
            interpolated_trajectories.InterpolatedTrials,
            logger=logger,
        )
        populate_pending(
            interpolated_trajectories.ChangeOfMindTrials,
            interpolated_trajectories.ChangeOfMindTrials().key_source,
            logger=logger,
        )
        populate_pending(
            interpolated_trajectories.MeanXYTrajectory,
            interpolated_trajectories.InterpolatedTrials,
            logger=logger,
        )
        populate_pending(
            interpolated_trajectories.YBinnedXYTrajectory,
            interpolated_trajectories.InterpolatedTrials,
            logger=logger,
        )
        populate_pending(
            interpolated_trajectories.MeanVelocities,
            interpolated_trajectories.InterpolatedTrials,
            logger=logger,
        )

    elif args.mode == "ar_paper":

        from vr4mice.schema import interpolated_trajectories, session_metrics, vr4mice

        keys = (
            vr4mice.Dataset() * vr4mice.Groups() * vr4mice.Labels() & "label='ar_paper'"
        ).fetch("dataset", as_dict=True)

        session_metrics.SessionMetrics().populate(keys)
        session_metrics.TrialMetrics().populate(keys)

        interpolated_trajectories.InterpolatedTrials().populate(keys)
        interpolated_trajectories.TrialSampleTimes().populate(keys)
        interpolated_trajectories.ChangeOfMindTrials().populate(keys)

        interpolated_trajectories.MeanXYTrajectory().populate()
        interpolated_trajectories.YBinnedXYTrajectory().populate()
        interpolated_trajectories.MeanVelocities().populate()

    elif args.mode == "latency":

        from vr4mice.schema import latency_tests, vr4mice
        from vr4mice.utils.populate_helpers import populate_pending

        populate_pending(vr4mice.SignalsPhotodiode, vr4mice.Dataset, logger=logger)
        populate_pending(
            latency_tests.SignalsPhotodiodeAligned,
            vr4mice.SignalsPhotodiode,
            logger=logger,
        )
        populate_pending(
            latency_tests.AllLatencies,
            latency_tests.SignalsPhotodiodeAligned,
            logger=logger,
        )

    elif args.mode == "inputs_videos":
        from vr4mice.schema import inputs_videos, vr4mice
        from vr4mice.utils.populate_helpers import populate_pending

        # OBS videos use the batch's screen layout (inputs_videos.ObsVideoLayout)
        vr4mice.DatasetBatch().populate()
        # Photodiode first (as in the latency mode): StepVideoFrame aligns OBS
        # sessions on it and checks camera sessions against it, and is not
        # redone if it arrives later
        populate_pending(vr4mice.SignalsPhotodiode, vr4mice.Dataset, logger=logger)
        # Report misnamed, unpaired or unmatched video files (VideoFileIssue);
        # never blocks the populates below
        try:
            inputs_videos.check_video_files()
        except Exception as err:
            logger.warning("Input video file check failed: %s", err)
        # Old setup (OBS recording); 3-camera datasets are excluded by key_source.
        populate_pending(
            inputs_videos.RawVideo, inputs_videos.RawVideo().key_source, logger=logger
        )
        populate_pending(
            inputs_videos.RawVideoSync, inputs_videos.RawVideo, logger=logger
        )
        # 3-camera setup (camera-2 input video with frame timestamps).
        populate_pending(
            inputs_videos.InputVideo,
            inputs_videos.InputVideo().key_source,
            logger=logger,
        )
        # Frame of each game step, for both setups
        populate_pending(
            inputs_videos.StepVideoFrame,
            inputs_videos.StepVideoFrame().key_source,
            logger=logger,
        )
        from vr4mice.schema.decision import SessionLabel

        SessionLabel.insert(SessionLabel.contents, skip_duplicates=True)
        populate_pending(
            inputs_videos.FrameVisibility,
            inputs_videos.FrameVisibility().key_source,
            logger=logger,
        )
        populate_pending(
            inputs_videos.MouseVisionSamples,
            inputs_videos.MouseVisionSamples().key_source,
            logger=logger,
        )
        populate_pending(
            inputs_videos.ObjectGeometry,
            inputs_videos.ObjectGeometry().key_source,
            logger=logger,
        )

    elif args.mode == "decision":
        from vr4mice.schema import decision

        decision.sync_lookup_contents()
        vr4mice.DatasetBatch().populate()
        decision.ExperimentMember().populate()
        decision.InclusionStatus().populate()
        decision.LabelSet().fill()
        decision.PredictionModel10Windows().populate()
        decision.BestLabelSet10Windows().populate()
        decision.DecisionPoints10Windows().populate()
        decision.BestDecisionThreshold10Windows().populate()

    elif args.mode == "info_maps":
        from vr4mice.schema import information_maps

        information_maps.sync_lookup_contents()
        information_maps.InformationMap().populate()

    elif args.mode == "np_sync":
        # np_sync depends on the separate np_pipeline package/repo, which may be
        # absent (ModuleNotFoundError) or unreachable (e.g. its own DB connection
        # fails while its schema modules activate). Either way, isolate the
        # failure to this mode so every other (purely behavioral) mode is
        # unaffected.
        try:
            from vr4mice.schema import np_sync
        except Exception as err:
            logger.warning(
                "Skipping np_sync: np_pipeline is not available (%s). "
                "Behavioral analysis is unaffected.",
                err,
            )
        else:
            from vr4mice.utils.populate_helpers import populate_pending

            populate_pending(
                np_sync.BarcodeSync,
                np_sync.BarcodeSync().key_source,
                logger=logger,
            )

    elif args.mode == "fetch":
        from vr4mice.actions.fetch_data import fetch_data

        path = "/shared"
        check_folder_existence(path)

        fetch_data(dst="/shared/gui_menu.npy")

    elif args.mode == "sync_days":
        from vr4mice.actions.sync_days import sync_days

        sync_days(path="/data/data")

    elif args.mode == "maintenance":
        from vr4mice.utils.maintenance import rebuild_lineage

        rebuild_lineage()
