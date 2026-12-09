"""Train, export and evaluate the live decision-variable (DV) model for probe trials.

The probe tasks (``mouse_task/configs/tasks/*_probe.yaml``) need a model that
predicts the mouse's choice from its current pose (see
``vr4mice/live_dv/model.py``). This script trains one model on the paper
data: contrast task (white and black target), dual **and** multi occluder stages, included
sessions of batch1, i.e. the sessions of ``Figure_4.ipynb`` and
``Figure_5b_decision.ipynb`` (``decision.InclusionStatus * ExperimentMember``).

1. **Loads the data**: connects read-only (virtual modules: nothing is ever
   declared, created or populated) to the local database, or to AWS with
   ``--aws`` (credentials from ``.env-aws``, else ``env_aws.py``), selects the
   sessions and fetches their per-step ``base_analysis.DataFrame``. The data is
   cached to ``<out-dir>/training_data_<stamp>.pkl``; ``--from-cache <file>``
   reloads it without any database. ``--dry-run`` only lists the sessions.
2. **Trains**: leave-one-session-out cross-validation (held-out predictions for
   every session), then the final model on all sessions.
3. **Places the model**: ``<out-dir>/live_dv_<stamp>.npz`` and the latest copy
   ``<out-dir>/live_dv.npz`` (``<out-dir>`` defaults to ``/shared/live_dv``,
   next to the GUI dropdown menu). On the rig, copy it to the path the tasks read
   by default (``dv_model_path`` in ``mouse_task/configs/common.yaml``)::

       scp <user>@<server>:/shared/live_dv/live_dv.npz mouse_task/models/live_dv.npz

   ``--copy-to <path>`` also copies it there directly when reachable.
4. **Evaluates**: plots and printed stats of the held-out predictions in
   ``<out-dir>/eval_<stamp>/``.

Run in the client container, e.g. from the host::

    docker compose exec client bash -lc "cd /app && python -m vr4mice.live_dv.train --aws --dry-run"
    docker compose exec client bash -lc "cd /app && python -m vr4mice.live_dv.train --aws"
    docker compose exec client bash -lc \\
        "cd /app && python -m vr4mice.live_dv.train --from-cache /shared/live_dv/training_data_<stamp>.pkl"
"""

import argparse
import datetime
import os
import pathlib
import runpy
import shutil
import sys

import pandas as pd

from vr4mice.live_dv import evaluation
from vr4mice.live_dv import model as dv_model

HERE = pathlib.Path(__file__).resolve().parents[2]  # dj_pipeline/


def default_out_dir() -> pathlib.Path:
    shared = pathlib.Path("/shared")
    return shared / "live_dv" if shared.is_dir() else pathlib.Path("live_dv_output")


def load_env_file(path: pathlib.Path):
    """Set ``KEY=VALUE`` lines of a ``.env``-style file as environment variables."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip("\"'")


def load_credentials(aws: bool, env_file=None):
    """Database credentials: ``--env-file``, else AWS or local files, else env vars."""
    if env_file:
        candidates = [pathlib.Path(env_file)]
    elif aws:
        candidates = [HERE / ".env-aws", HERE / "env_aws.py"]
    else:
        candidates = []  # local: DJ_* already set in the client container
    for path in candidates:
        if path.is_file():
            if path.suffix == ".py":
                runpy.run_path(str(path))  # sets os.environ, like `%run env_aws.py`
            else:
                load_env_file(path)
            print(f"Database credentials from {path.name}")
            break
    else:
        if candidates:
            sys.exit(f"No credentials file found: {[str(c) for c in candidates]}")
    missing = [k for k in ("DJ_HOST", "DJ_USER", "DJ_PWD") if not os.environ.get(k)]
    if missing:
        sys.exit(f"Missing database settings: {missing}")


def save_cache(path, df, arenas, sessions, selection):
    pd.to_pickle(
        {
            "df": df,
            "arenas": arenas,
            "sessions": sessions,
            "selection": selection,
            "fetched": datetime.datetime.now().isoformat(timespec="seconds"),
        },
        path,
    )


def load_cache(path):
    cache = pd.read_pickle(path)
    return cache["df"], cache["arenas"], cache.get("sessions"), cache.get("selection")


def git_commit() -> str:
    try:
        from vr4mice.utils.git_helpers import parse_git_commit_file

        return (parse_git_commit_file() or {}).get("commit_hash") or ""
    except Exception:  # noqa: BLE001 - metadata only
        return ""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_argument_group("data")
    source.add_argument("--aws", action="store_true", help="use the AWS database")
    source.add_argument("--env-file", help="credentials file (KEY=VALUE or .py)")
    source.add_argument(
        "--from-cache",
        type=pathlib.Path,
        help="load a training_data_<stamp>.pkl cache instead of a database",
    )
    source.add_argument("--sets", nargs="+", default=list(dv_model.PAPER_SETS))
    source.add_argument("--stages", nargs="+", default=list(dv_model.PAPER_STAGES))
    source.add_argument(
        "--batch", default=dv_model.PAPER_BATCH, help="'' for every batch"
    )
    source.add_argument(
        "--all-sessions",
        action="store_true",
        help="also use sessions excluded by decision.InclusionStatus",
    )
    source.add_argument("--mice", nargs="+", help="restrict to these mice")
    source.add_argument(
        "--dry-run", action="store_true", help="only list the selected sessions"
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=default_out_dir())
    parser.add_argument(
        "--copy-to",
        type=pathlib.Path,
        nargs="*",
        default=[],
        help="also copy the model here (e.g. <repo>/mouse_task/models/live_dv.npz)",
    )
    parser.add_argument(
        "--probe-task",
        default=evaluation.PROBE_TASK,
        help="rig task (mouse_task/configs/tasks/<name>.yaml) whose probe "
        "thresholds, rate and apertures are evaluated",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="skip the report justifying the model and thresholds "
        "(refits 3 alternative models, ~15 min on the paper data)",
    )
    parser.add_argument(
        "--train-on",
        choices=["jshaped", "all"],
        default="jshaped",
        help="trials the model is fit on (evaluation always uses all held-out trials)",
    )
    parser.add_argument(
        "--velocity-window",
        type=float,
        default=dv_model.DEFAULT_VELOCITY_WINDOW_S,
        help="seconds back for the previous timepoint of the velocity",
    )
    return parser.parse_args(argv)


def print_sessions(sessions):
    print(f"\n{len(sessions)} sessions, {sessions['mouse'].nunique()} mice")
    counts = sessions.groupby(["stage_name", "mouse"]).size().unstack(0, fill_value=0)
    print(counts.to_string())


def main(argv=None):
    args = parse_args(argv)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir = args.out_dir
    selection = {
        "database": "aws" if args.aws else "local",
        "sets": args.sets,
        "stages": args.stages,
        "batch": args.batch,
        "included_only": not args.all_sessions,
        "mice": args.mice or [],
    }

    # 1. data
    if args.from_cache:
        df, arenas, sessions, selection = load_cache(args.from_cache)
        print(f"Loaded cache {args.from_cache}: {selection}")
        source = str(args.from_cache)
    else:
        load_credentials(args.aws, args.env_file)
        modules = dv_model.connect_readonly()
        sessions = dv_model.select_sessions(
            modules,
            sets=args.sets,
            stages=args.stages,
            batch=args.batch or None,
            included_only=not args.all_sessions,
            mice=args.mice,
        )
        print(f"Selection: {selection}")
        print_sessions(sessions)
        if args.dry_run:
            print("\n".join(sessions["dataset"]))
            return
        if sessions.empty:
            sys.exit("No sessions selected")
        df, arenas, skipped = dv_model.fetch_dataframes(modules, sessions["dataset"])
        sessions = sessions[~sessions["dataset"].isin(skipped)].reset_index(drop=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_path = out_dir / f"training_data_{stamp}.pkl"
        save_cache(cache_path, df, arenas, sessions, selection)
        print(f"Fetched {len(sessions)} sessions, cached to {cache_path}")
        source = str(cache_path)
    if args.from_cache and args.mice:
        df = df[df["dataset"].str.split("_").str[0].isin(args.mice)]
    if len(arenas) > 1:
        sys.exit(f"Sessions use different unity arena sizes: {arenas}")
    unity_arena_size = arenas[0] if arenas else dv_model.DEFAULT_UNITY_ARENA_SIZE
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. train
    feats = dv_model.build_dv_features(df, velocity_window_s=args.velocity_window)
    feats = dv_model.add_trial_shapes(feats, dv_model.trial_shapes(df))
    trials = feats.groupby(["dataset", "trial"])["is_j_shaped"].first()
    print(
        f"{feats['dataset'].nunique()} sessions, {len(trials)} trials "
        f"({trials.mean():.1%} J-shaped), {len(feats)} samples "
        f"({feats['is_j_shaped'].mean():.1%} in J-shaped trials); "
        f"training on {args.train_on} trials"
    )
    jshaped_only = args.train_on == "jshaped"
    cv, coefs, _ = dv_model.cross_validate(feats, jshaped_only=jshaped_only)
    model = dv_model.fit_final_model(feats, jshaped_only=jshaped_only)

    # 4. evaluate (before export so the metrics are stored with the model)
    eval_dir = out_dir / f"eval_{stamp}"
    probe = evaluation.load_probe_config(args.probe_task)
    metrics = evaluation.evaluate(
        cv,
        coefs,
        eval_dir,
        probe["thresholds"],
        probe_prob=probe["probe_prob"],
        sessions=sessions,
        min_y=evaluation.start_box_back_y(unity_arena_size),
    )
    if not args.no_report:
        if jshaped_only:
            evaluation.make_report(
                cv,
                df,
                eval_dir / "report",
                unity_arena_size=unity_arena_size,
                velocity_window_s=args.velocity_window,
                probe_task=args.probe_task,
            )
        else:
            print("Report skipped: it compares alternatives to the J-shaped model")

    # 3. place the model
    model_path = dv_model.export_live_dv_model(
        out_dir / f"live_dv_{stamp}.npz",
        model,
        unity_arena_size=unity_arena_size,
        velocity_window_s=args.velocity_window,
        datasets=feats["dataset"].unique(),
        git_commit=git_commit(),
        cv_accuracy=metrics["cv_accuracy"],
        metadata={
            "cv_auc": metrics["cv_auc"],
            "median_session_accuracy": metrics["median_session_accuracy"],
            "trained_on": stamp,
            "train_trials": args.train_on,
            "training_data": source,
            "selection": str(selection),
            "eval_dir": str(eval_dir),
        },
    )
    latest = out_dir / "live_dv.npz"
    shutil.copyfile(model_path, latest)
    for dst in args.copy_to:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model_path, dst)
        print(f"Copied model to {dst}")
    print(f"\nModel: {model_path}\nLatest: {latest}")
    print(f"On the rig: scp <user>@<server>:{latest} mouse_task/models/live_dv.npz")


if __name__ == "__main__":
    main()
