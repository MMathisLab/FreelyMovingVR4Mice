import argparse
import time

from vr4mice.utils.bootstrap import configure_runtime


def main():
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
    args = parser.parse_args()

    from base_actions.connect import connect

    logger = configure_runtime(verbose=args.verbose, debug=args.verbose)
    failed_steps = []

    def run_named(name, func, *, capture=False):
        logger.info("[cron] start %s", name)
        started = time.monotonic()
        try:
            result = func()
            elapsed = time.monotonic() - started
            logger.info("[cron] done %s (%.1fs)", name, elapsed)
            return result if capture else None
        except Exception:
            elapsed = time.monotonic() - started
            logger.exception("[cron] failed %s (%.1fs)", name, elapsed)
            failed_steps.append(name)
            return None if capture else None

    def run_step(name, func):
        run_named(name, func)

    def run_import(name, import_func):
        return run_named(name, import_func, capture=True)

    run_step("connect", lambda: connect(tag=""))

    def import_run_helpers():
        from run import check_folder_existence, create_folder_if_not_exist

        return check_folder_existence, create_folder_if_not_exist

    def import_actions():
        from vr4mice.actions.populate_rig import populate_rig
        from vr4mice.actions.fetch_data import fetch_data

        return populate_rig, fetch_data

    if args.aws:
        path = "/data/processed"
        move = False
    else:
        path = "/data/data"
        move = True

    run_helpers = run_import("import run helpers", import_run_helpers)
    actions = run_import("import actions", import_actions)

    check_folder_existence = create_folder_if_not_exist = None
    populate_rig = fetch_data = None
    if run_helpers:
        check_folder_existence, create_folder_if_not_exist = run_helpers
    if actions:
        populate_rig, fetch_data = actions

    if check_folder_existence and populate_rig:
        run_step(
            "populate_rig",
            lambda: (
                check_folder_existence(path),
                populate_rig(path=path, move=move),
            ),
        )

    def import_core_schemas():
        from vr4mice.schema import (
            vr4mice,
            barcodes,
            base,
            base_analysis,
            dlc,
            interpolated_trajectories,
            session_metrics,
            latency_tests,
            summary_emails,
        )

        return (
            vr4mice,
            barcodes,
            base,
            base_analysis,
            dlc,
            interpolated_trajectories,
            session_metrics,
            latency_tests,
            summary_emails,
        )

    core_schemas = run_import("import core schemas", import_core_schemas)
    if core_schemas and create_folder_if_not_exist:
        from vr4mice.utils.populate_helpers import (
            behavior_dataset_source,
            populate_pending,
        )

        (
            vr4mice,
            barcodes,
            base,
            base_analysis,
            dlc,
            interpolated_trajectories,
            session_metrics,
            latency_tests,
            summary_emails,
        ) = core_schemas

        run_step(
            "create_summary_plots_dir",
            lambda: create_folder_if_not_exist("/data/summary_plots"),
        )

        run_step(
            "vr4mice.Batch.sync_contents",
            lambda: vr4mice.Batch.insert(vr4mice.Batch.contents, skip_duplicates=True),
        )
        run_step(
            "vr4mice.DatasetBatch.populate",
            lambda: vr4mice.DatasetBatch().populate(),
        )
        run_step(
            "vr4mice.Collab.populate",
            lambda: populate_pending(vr4mice.Collab, vr4mice.Dataset, logger=logger),
        )
        run_step(
            "base.Base.populate",
            lambda: populate_pending(base.Base, vr4mice.Dataset, logger=logger),
        )
        run_step(
            "base_analysis.DataFrame.populate",
            lambda: populate_pending(
                base_analysis.DataFrame, behavior_dataset_source(), logger=logger
            ),
        )
        run_step(
            "base_analysis.BoxDataFrame.populate",
            lambda: populate_pending(
                base_analysis.BoxDataFrame, base_analysis.DataFrame, logger=logger
            ),
        )
        run_step(
            "base_analysis.GitCommit.populate",
            lambda: populate_pending(
                base_analysis.GitCommit, base_analysis.DataFrame, logger=logger
            ),
        )

        run_step(
            # Sole entry point for vr4mice.DLC (intentionally excluded from
            # populate_rig()'s ingestion targets - see the NOTE on
            # vr4mice.DLC). Works regardless of pickle location, so it
            # correctly handles a DLC file arriving after its dataset's
            # pickle was already moved to processed.
            # Load-bearing invariant: DLC.make treats missing DLC/PROC files
            # as transient (log + return, no FailedSession row), so later
            # arrivals are retried instead of blacklisted by should_skip().
            "vr4mice.DLC.populate",
            lambda: vr4mice.DLC().populate(pending_only=True),
        )
        run_step(
            "dlc.DLCProcessor.populate",
            lambda: populate_pending(dlc.DLCProcessor, vr4mice.DLC, logger=logger),
        )
        run_step(
            "barcodes.TeensyTTL.populate",
            lambda: populate_pending(
                barcodes.TeensyTTL,
                barcodes.TeensyTTL.key_source,
                logger=logger,
            ),
        )
        run_step(
            "barcodes.TeensyBarcodes.populate",
            lambda: populate_pending(
                barcodes.TeensyBarcodes,
                barcodes.TeensyBarcodes.key_source,
                logger=logger,
            ),
        )
        run_step(
            "dlc.DLCKptsDf.populate",
            lambda: populate_pending(dlc.DLCKptsDf, vr4mice.DLC, logger=logger),
        )
        run_step(
            "dlc.SyncDLCKptsDf.populate",
            lambda: populate_pending(dlc.SyncDLCKptsDf, dlc.DLCKptsDf, logger=logger),
        )
        run_step(
            "dlc.OfflineKinematics.populate",
            lambda: populate_pending(
                dlc.OfflineKinematics, dlc.SyncDLCKptsDf, logger=logger
            ),
        )

        run_step(
            "session_metrics.SessionMetrics.populate",
            lambda: populate_pending(
                session_metrics.SessionMetrics,
                behavior_dataset_source(),
                logger=logger,
            ),
        )
        run_step(
            "session_metrics.TrialMetrics.populate",
            lambda: populate_pending(
                session_metrics.TrialMetrics, base_analysis.DataFrame, logger=logger
            ),
        )

        run_step(
            "interpolated_trajectories.InterpolatedTrials.populate",
            lambda: populate_pending(
                interpolated_trajectories.InterpolatedTrials,
                base_analysis.DataFrame,
                logger=logger,
            ),
        )
        run_step(
            "interpolated_trajectories.TrialSampleTimes.populate",
            lambda: populate_pending(
                interpolated_trajectories.TrialSampleTimes,
                interpolated_trajectories.InterpolatedTrials,
                logger=logger,
            ),
        )
        run_step(
            "interpolated_trajectories.ChangeOfMindTrials.populate",
            lambda: populate_pending(
                interpolated_trajectories.ChangeOfMindTrials,
                interpolated_trajectories.ChangeOfMindTrials().key_source,
                logger=logger,
            ),
        )
        run_step(
            "interpolated_trajectories.MeanXYTrajectory.populate",
            lambda: populate_pending(
                interpolated_trajectories.MeanXYTrajectory,
                interpolated_trajectories.InterpolatedTrials,
                logger=logger,
            ),
        )
        run_step(
            "interpolated_trajectories.YBinnedXYTrajectory.populate",
            lambda: populate_pending(
                interpolated_trajectories.YBinnedXYTrajectory,
                interpolated_trajectories.InterpolatedTrials,
                logger=logger,
            ),
        )
        run_step(
            "interpolated_trajectories.MeanVelocities.populate",
            lambda: populate_pending(
                interpolated_trajectories.MeanVelocities,
                interpolated_trajectories.InterpolatedTrials,
                logger=logger,
            ),
        )

        run_step(
            "vr4mice.SignalsPhotodiode.populate",
            lambda: populate_pending(
                vr4mice.SignalsPhotodiode, vr4mice.Dataset, logger=logger
            ),
        )
        run_step(
            "latency_tests.SignalsPhotodiodeAligned.populate",
            lambda: populate_pending(
                latency_tests.SignalsPhotodiodeAligned,
                vr4mice.SignalsPhotodiode,
                logger=logger,
            ),
        )
        run_step(
            "latency_tests.AllLatencies.populate",
            lambda: populate_pending(
                latency_tests.AllLatencies,
                latency_tests.SignalsPhotodiodeAligned,
                logger=logger,
            ),
        )

        run_step(
            "base_analysis.SummaryPlots.populate",
            lambda: populate_pending(
                base_analysis.SummaryPlots,
                base_analysis.DataFrame & base_analysis.BoxDataFrame,
                logger=logger,
            ),
        )
        run_step(
            "summary_emails.send_pending_summary_emails",
            lambda: summary_emails.send_pending_summary_emails(logger=logger),
        )

    def import_decision_schema():
        from vr4mice.schema import decision

        return decision

    def import_np_sync_schema():
        from vr4mice.schema import np_sync

        return np_sync

    # np_sync depends on the separate np_pipeline package/repo and should not
    # fail the whole cron scenario when unavailable in a deployment/CI setup.
    try:
        np_sync = import_np_sync_schema()
    except Exception as err:
        logger.warning(
            "Skipping np_sync: np_pipeline is not available (%s). "
            "Behavioral analysis is unaffected.",
            err,
        )
    else:
        from vr4mice.utils.populate_helpers import populate_pending

        run_step(
            "np_sync.BarcodeSync.populate",
            lambda: populate_pending(
                np_sync.BarcodeSync,
                np_sync.BarcodeSync().key_source,
                logger=logger,
            ),
        )

    decision = run_import("import decision schema", import_decision_schema)
    if decision:
        run_step(
            "decision.sync_lookup_contents",
            decision.sync_lookup_contents,
        )

        decision_restriction = None
        if not args.aws:
            from vr4mice.schema import vr4mice as vr4mice_schema

            # Decision routing is controlled by Batch.compute_locally:
            # local runs only populate datasets whose batch is marked to
            # compute decision tables locally.
            decision_restriction = (
                vr4mice_schema.DatasetBatch * vr4mice_schema.Batch
                & {"compute_locally": True}
            )

        decision_populate_args = (
            (decision_restriction,) if decision_restriction is not None else ()
        )

        run_step(
            "decision.ExperimentMember.populate",
            lambda: decision.ExperimentMember().populate(*decision_populate_args),
        )
        run_step(
            "decision.InclusionStatus.populate",
            lambda: decision.InclusionStatus().populate(*decision_populate_args),
        )
        run_step("decision.LabelSet.fill", lambda: decision.LabelSet.fill())

        run_step(
            "decision.PredictionModel10Windows.populate",
            lambda: decision.PredictionModel10Windows().populate(
                *decision_populate_args
            ),
        )
        run_step(
            "decision.BestLabelSet10Windows.populate",
            lambda: decision.BestLabelSet10Windows().populate(*decision_populate_args),
        )
        run_step(
            "decision.DecisionPoints10Windows.populate",
            lambda: decision.DecisionPoints10Windows().populate(
                *decision_populate_args
            ),
        )
        run_step(
            "decision.BestDecisionThreshold10Windows.populate",
            lambda: decision.BestDecisionThreshold10Windows().populate(
                *decision_populate_args
            ),
        )

    def import_information_maps_schema():
        from vr4mice.schema import information_maps

        return information_maps

    # Session-independent: only computes maps for apertures newly added to
    # OcclusionAperture.contents, so this is a no-op on most runs.
    information_maps = run_import(
        "import information_maps schema", import_information_maps_schema
    )
    if information_maps:
        run_step(
            "information_maps.sync_lookup_contents",
            information_maps.sync_lookup_contents,
        )
        run_step(
            "information_maps.InformationMap.populate",
            lambda: information_maps.InformationMap().populate(),
        )

    if not args.aws:

        def import_inputs_videos_schema():
            from vr4mice.schema import inputs_videos

            return inputs_videos

        inputs_videos = run_import(
            "import inputs_videos schema", import_inputs_videos_schema
        )
        if inputs_videos:
            from vr4mice.utils.populate_helpers import populate_pending

            # Report misnamed, unpaired or unmatched video files (VideoFileIssue);
            # an audit only: its errors never fail the nightly run
            def check_video_files():
                try:
                    inputs_videos.check_video_files()
                except Exception as err:
                    logger.warning("Input video file check failed: %s", err)

            run_step("inputs_videos.check_video_files", check_video_files)
            # Old setup (OBS recording); 3-camera datasets are excluded by key_source.
            run_step(
                "inputs_videos.RawVideo.populate",
                lambda: populate_pending(
                    inputs_videos.RawVideo,
                    inputs_videos.RawVideo().key_source,
                    logger=logger,
                ),
            )
            run_step(
                "inputs_videos.RawVideoSync.populate",
                lambda: populate_pending(
                    inputs_videos.RawVideoSync,
                    inputs_videos.RawVideo,
                    logger=logger,
                ),
            )
            # 3-camera setup (camera-2 input video with frame timestamps).
            run_step(
                "inputs_videos.InputVideo.populate",
                lambda: populate_pending(
                    inputs_videos.InputVideo,
                    inputs_videos.InputVideo().key_source,
                    logger=logger,
                ),
            )
            # Frame of each game step, for both setups
            run_step(
                "inputs_videos.StepVideoFrame.populate",
                lambda: populate_pending(
                    inputs_videos.StepVideoFrame,
                    inputs_videos.StepVideoFrame().key_source,
                    logger=logger,
                ),
            )

            run_step(
                "inputs_videos.FrameVisibility.populate",
                lambda: populate_pending(
                    inputs_videos.FrameVisibility,
                    inputs_videos.FrameVisibility().key_source,
                    logger=logger,
                ),
            )
            run_step(
                "inputs_videos.MouseVisionSamples.populate",
                lambda: populate_pending(
                    inputs_videos.MouseVisionSamples,
                    inputs_videos.MouseVisionSamples().key_source,
                    logger=logger,
                ),
            )
            run_step(
                "inputs_videos.ObjectGeometry.populate",
                lambda: populate_pending(
                    inputs_videos.ObjectGeometry,
                    inputs_videos.ObjectGeometry().key_source,
                    logger=logger,
                ),
            )

            if check_folder_existence and fetch_data:
                run_step(
                    "fetch_data",
                    lambda: (
                        check_folder_existence("/shared"),
                        fetch_data(dst="/shared/gui_menu.npy"),
                    ),
                )

    if failed_steps:
        logger.error("[cron] failed steps: %s", ", ".join(failed_steps))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
