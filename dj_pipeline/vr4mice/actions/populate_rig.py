import os
import pickle
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from vr4mice.actions.keys2tables_base import base
from vr4mice.actions.keys2tables_vr4mice import vr4mice
from vr4mice.utils.logger import Logger
from vr4mice import schema as dj_schema

"""
    Script that populates database according on the input data from files and key2tables hints.
"""
logger = Logger.get_logger()


SKIP_DUPLICATES = True
UNRESOLVED = object()


def _is_nullable_field(schema: dict, table_name: str, field_name: str) -> bool:
    """Return True when a table attribute is nullable in the DataJoint schema."""
    try:
        table = schema.get("dj_tables", {}).get(table_name)
        if table is None:
            return False
        attribute = table.heading.attributes.get(field_name)
        return bool(getattr(attribute, "nullable", False))
    except Exception:
        return False


def get_filenames(ext, path: str = "/tmp") -> dict:
    """
    Get a dictionary of filenames with the specified extensions from the given path.

    Args:
    ext (list): List of file extensions to search for.
    path (str): Path to the directory to search for files. Default is '/tmp'.

    Returns:
    dict: A dictionary with keys as file extensions and values as lists of filenames with the corresponding extension.
    """

    output = dict()
    file_list = sorted(os.listdir(path))

    for file in file_list:
        for e in ext:
            if file.endswith(e):
                if e not in output.keys():
                    output[e] = list()
                output[e].append(file)
                break
    return output


def get_new_file(filename, path: str = "/tmp"):
    """
    Load data from a new file and return it as a dictionary.

    Args:
        filename (str): The name of the file to load.
        path (str, optional): The path to the directory where the file is located.
                              Defaults to '/tmp'.

    Returns:
        Tuple[Dict, str]: A tuple containing two elements:
            - A dictionary containing the loaded data.
            - A string with the name of the file (without extension).
    """
    name = Path(filename).stem
    if Path(filename).suffix == ".npy":
        data = np.load(str(Path(path).joinpath(filename)), allow_pickle=True)
        return data.item(), name

    if Path(filename).suffix == ".pickle":
        data = pd.read_pickle(str(Path(path).joinpath(filename)))
        return data, name


def check_keys(value, raw_data, key, schema, none=True) -> bool:
    """
    Check if all keys in the given list `value` are present in the `raw_data` dictionary
    or can be derived from it using the schema information.

    Args:
        value (list): A list of keys to check.
        raw_data (dict): A dictionary containing the raw data to be validated.
        key (str): A string representing the current key being validated.
        schema (dict): A dictionary containing the schema information for the current key.

    Returns:
        A boolean value indicating whether all the keys in `value` are present in `raw_data`
        or can be derived from it using the schema information.

    Notes:
        - The `schema` dictionary should contain the following keys:
            - "local_def": A dictionary of local definitions to use when processing the raw data.
            - "transformer": A dictionary of transformation functions to use when processing the raw data.

        - If a key in `value` is not found in `raw_data`, the function checks whether it is defined in
          the `local_def` dictionary. If not, it checks whether it can be derived from `raw_data` using
          the `transformer` dictionary. If it can't be derived, the function logs an alert and returns False.
    """
    if none:
        none_vals = dict()
    else:
        none_vals = None

    for v in value:
        if v not in raw_data.keys():

            if v not in schema["local_def"]:
                transformers = ["transformer"]
                transformers_schema = {}

                for t in transformers:
                    if t in schema.keys():
                        transformers_schema = schema[t]

                    if v not in transformers_schema.keys() or (
                        v in transformers_schema.keys()
                        and (transformers_schema[v] not in raw_data.keys())
                    ):
                        if none:
                            if _is_nullable_field(schema, key, v):
                                logger.debug(
                                    "%s not found for %s; defaulting to None (nullable column).",
                                    v,
                                    key,
                                )
                            else:
                                logger.warning(
                                    f"{v} not found; {v} will be presented as None."
                                )
                            none_vals[v] = None
                        else:
                            logger.warning(
                                f"{v} not found; can't insert data for {key}. Aborted."
                            )
                            return False, None

                    elif (
                        v in transformers_schema.keys()
                        and transformers_schema[v] in raw_data.keys()
                    ):
                        if v in none_vals.keys():
                            logger.warning(f"{v} found.")
                            del none_vals[v]
    return True, none_vals


def build_row(
    table_name,
    attributes,
    raw_data,
    schema,
    srcf="/data",
    dstf="processed",
    move=False,
):
    """Build the row dict that populate would insert for a table."""
    data = dict()

    for a in attributes:
        if a in schema["local_def"].keys():
            value = schema["local_def"][a](
                raw_data=raw_data,
                key=a,
                transformer=schema["transformer"],
                srcf=srcf,
                dstf=dstf,
                move=move,
            )
            # get_path historically returns False when source files are missing.
            # Convert that legacy signal to an explicit sentinel to avoid
            # colliding with legitimate boolean False payload values.
            if (
                value is False
                and getattr(schema["local_def"].get(a), "__name__", None) == "get_path"
            ):
                value = UNRESOLVED
            data[a] = value
        else:
            label = a
            change = False
            transformers = ["transformer"]
            for t in transformers:
                if t in schema.keys():
                    if a in schema[t].keys():
                        label = schema[t][a]
                        change = True

                if label in raw_data.keys():
                    data[a] = raw_data[label]
                    if change:
                        logger.debug("Note: %s variable name changed to %s", label, a)

    return data


def row_exists(schema, table_name, data) -> bool:
    """Return True if the table already contains the row primary key."""
    if not data:
        return False

    table = schema["dj_tables"][table_name]
    key = {field: data[field] for field in table.primary_key if field in data}
    if len(key) != len(table.primary_key):
        return False
    return len(table & key) > 0


def collect_population_targets(
    raw_data,
    schemas,
    *,
    srcf="/data",
    dstf="processed",
):
    """Return populate targets in dependency order with their expected row keys."""
    working_data = dict(raw_data)
    targets = []

    for schema in schemas:
        for table_name, attributes in schema["tables"].items():
            flag, none_vals = check_keys(
                attributes, working_data, table_name, schema=schema
            )
            if not flag:
                continue
            if none_vals:
                working_data = {**working_data, **none_vals}
            row = build_row(
                table_name,
                attributes,
                working_data,
                schema,
                srcf=srcf,
                dstf=dstf,
                move=False,
            )
            targets.append(
                {
                    "schema": schema,
                    "table_name": table_name,
                    "attributes": attributes,
                    "row": row,
                }
            )

    return targets


def is_dataset_fully_populated(targets) -> bool:
    """True when every planned populate target already exists in the database."""
    if not targets:
        return False
    return all(
        row_exists(target["schema"], target["table_name"], target["row"])
        for target in targets
    )


def populate_dataset_tables(
    dataset,
    raw_data,
    schemas,
    *,
    srcf="/data",
    dstf="processed",
) -> bool:
    """
    Populate all missing tables for a dataset without moving raw files.

    Returns True only when every target table row exists after populate.
    """
    targets = collect_population_targets(raw_data, schemas, srcf=srcf, dstf=dstf)
    if not targets:
        logger.warning("No population targets resolved for dataset %s.", dataset)
        return False

    if is_dataset_fully_populated(targets):
        logger.debug(
            "Dataset %s already fully populated (%d tables).",
            dataset,
            len(targets),
        )
        return True

    working_data = dict(raw_data)
    for schema in schemas:
        for table_name, attributes in schema["tables"].items():
            flag, none_vals = check_keys(
                attributes, working_data, table_name, schema=schema
            )
            if not flag:
                continue
            if none_vals:
                working_data = {**working_data, **none_vals}

            row = build_row(
                table_name,
                attributes,
                working_data,
                schema,
                srcf=srcf,
                dstf=dstf,
                move=False,
            )
            if row_exists(schema, table_name, row):
                continue

            unresolved = [field for field, value in row.items() if value is UNRESOLVED]
            if unresolved:
                logger.warning(
                    "Skipping %s for dataset %s: could not resolve %s "
                    "(source file likely missing). Will retry on a later run.",
                    table_name,
                    dataset,
                    unresolved,
                )
                continue

            logger.info("Populating: %s", table_name)
            schema["dj_tables"][table_name].insert1(
                row, skip_duplicates=SKIP_DUPLICATES
            )
            logger.info("[POPULATED OK] %s", table_name)

    complete = is_dataset_fully_populated(
        collect_population_targets(raw_data, schemas, srcf=srcf, dstf=dstf)
    )
    if not complete:
        logger.warning(
            "Dataset %s population incomplete; raw files were not moved.",
            dataset,
        )
    return complete


def sync_dataset_paths_after_move(
    dataset: str, srcf: str = "/data", dstf: str = "processed"
) -> None:
    """Point Dataset filepath columns at the processed folder after a move."""
    processed_dir = os.path.join(srcf, dstf)
    key = {"dataset": dataset}
    table = dj_schema.vr4mice.Dataset()
    if not (table & key):
        return

    row = (table & key).fetch1()
    updates = {}
    for field in ("exp_teensy_filepath", "exp_session_filepath"):
        current = row.get(field)
        if not current:
            continue
        filename = os.path.basename(str(current))
        new_path = os.path.join(processed_dir, filename)
        if os.path.exists(new_path) and str(current) != new_path:
            updates[field] = new_path

    if updates:
        table.update1({**key, **updates})
        logger.debug("Updated Dataset file paths after move for %s", dataset)


def populate(
    table_name, attributes, raw_data, schema, srcf="/data", dstf="processed", move=True
) -> None:
    """
    Populates the given table in the database with the given attributes and raw data.

    Args:
        table_name (str): The name of the table to populate.
        attributes (list): A list of attributes to populate in the table.
        raw_data (dict): A dictionary containing the raw data to populate the table with.
        schema (dict): A dictionary containing information about the schema and tables.

    Notes:
        - The function populates the given table in the database with the data obtained from the
          raw_data dictionary.
        - If a special processing function is defined for a given attribute, it is used to generate
          the value of that attribute.
        - If duplicates are found, they are skipped and not inserted into the table.
        - The function logs a message indicating whether the population was successful or not.
    """
    data = build_row(
        table_name,
        attributes,
        raw_data,
        schema,
        srcf=srcf,
        dstf=dstf,
        move=move,
    )

    logger.info(f"Populating: {table_name}")

    schema["dj_tables"][table_name].insert1(data, skip_duplicates=SKIP_DUPLICATES)
    logger.info(f"[POPULATED OK] {table_name}")


def parse_date(filename):
    # Regular expression to match the date pattern in the filename
    date_pattern = r"(\d{4}-\d{2}-\d{2})"

    # Search for the date pattern in the filename
    match = re.search(date_pattern, filename)

    if match:
        # Extract the matched date string
        date_str = match.group(1)

        # Parse the date string into a datetime object
        parsed_date = datetime.strptime(date_str, "%Y-%m-%d")

        return parsed_date
    else:
        return None


def _img_src_candidates() -> list:
    """Return IMG_SRC candidate prefixes from env as an ordered list."""
    raw = os.environ.get("IMG_SRC", "Imagingsource,vr4mice")
    # Support comma/semicolon separated lists while remaining backward compatible.
    parts = [p.strip() for chunk in raw.split(";") for p in chunk.split(",")]
    candidates = [p for p in parts if p]
    return candidates or ["Imagingsource"]


def _select_prefix_by_existing_files(
    dataset: str, dlc_video_path: str, candidates: list
) -> str:
    """Pick the first prefix whose DLC/PROC file exists; otherwise return first candidate."""
    for prefix in candidates:
        proc_candidates = [
            Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_PROC"),
            Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_PROC.npy"),
        ]
        dlc_candidates = [
            Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_DLC.hdf5"),
            Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_DLC.h5"),
        ]
        if any(p.is_file() for p in proc_candidates + dlc_candidates):
            return prefix
    return candidates[0]


def _resolve_dlc_filename(prefix: str, dataset: str, dlc_video_path: str) -> str:
    """Resolve existing DLC keypoints filename, supporting .hdf5 and .h5."""
    candidates = [
        Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_DLC.hdf5"),
        Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_DLC.h5"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.name
    return f"{prefix}_{dataset}_DLC.hdf5"


def _resolve_proc_filename(prefix: str, dataset: str, dlc_video_path: str) -> str:
    """Resolve existing PROC filename, supporting extensionless and .npy."""
    candidates = [
        Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_PROC"),
        Path(dlc_video_path).joinpath(f"{prefix}_{dataset}_PROC.npy"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.name
    return f"{prefix}_{dataset}_PROC"


def _resolve_timestamp_filename(prefix: str, dataset: str, dlc_video_path: str) -> str:
    """Resolve existing timestamp filename across legacy and CAMERA* conventions."""
    base = Path(dlc_video_path)

    # Prefer exact historical convention when present.
    exact = base.joinpath(f"{prefix}_{dataset}_TS.npy")
    if exact.exists():
        return exact.name

    # Support newer timestamp conventions seen in rig outputs.
    patterns = [
        f"TS_{prefix}_{dataset}_CAMERA*.npy",
        f"TS_{prefix}_{dataset}*.npy",
        f"{prefix}_{dataset}_TS*.npy",
    ]
    for pattern in patterns:
        matches = sorted(base.glob(pattern))
        if matches:
            return matches[0].name

    # Keep backward-compatible default when no local file exists yet.
    return f"{prefix}_{dataset}_TS.npy"


def get_files_paths(
    dataset,
    remote_src: Optional[str] = None,
    local_src: str = "/data",
    data: str = "/data",
    filename: Optional[str] = None,
):
    """
    Simulation of data from gui .npy, if it's missing

    Args:
        dataset: The name of the dataset, formatting is {mouse_name}-{doe}-{attempt}.
        remote_src: The source path for remote files.
        local_src: The source path for local files.
        data: The data path.
        filename: Optional base filename prefix. If not provided, uses IMG_SRC
            candidates from env (e.g. "Imagingsource,vr4mice") and picks the
            first one matching files on disk.

    """
    dlc_video_path = local_src + "/dlc_video"

    if filename is not None and str(filename).strip():
        prefix = str(filename).strip()
    else:
        candidates = _img_src_candidates()
        prefix = _select_prefix_by_existing_files(dataset, dlc_video_path, candidates)

    dlc_filename = _resolve_dlc_filename(prefix, dataset, dlc_video_path)
    proc_filename = _resolve_proc_filename(prefix, dataset, dlc_video_path)
    timestamp_filename = _resolve_timestamp_filename(prefix, dataset, dlc_video_path)

    logger.debug(
        "Resolved file prefix for %s: %s (IMG_SRC=%r)",
        dataset,
        prefix,
        os.environ.get("IMG_SRC"),
    )

    files_info = {
        "teensy_path": {
            "filename": dataset + ".pickle",
            "src": remote_src,
            "dst": local_src + data,
        },
        "dlc_path": {
            "filename": dlc_filename,
            "src": remote_src,
            "dst": dlc_video_path,
        },
        "camera_path": {
            "filename": timestamp_filename,
            "src": remote_src,
            "dst": dlc_video_path,
        },
        "video_path": {
            "filename": prefix + "_" + dataset + "_VIDEO.avi",
            "src": prefix + "_" + dataset + "_VIDEO.avi",
            "dst": dlc_video_path,  # false (remote only)
        },
        "proc_path": {
            "filename": proc_filename,
            "src": remote_src,
            "dst": dlc_video_path,
        },
        "gui_output": {
            "filename": dataset + ".npy",
            "src": remote_src,
            "dst": local_src + data,
        },
        "video_meta": {"duration": None, "fps": None, "width": None, "height": None},
        "screen_recording_output": {
            "filename": dataset + ".mkv",
            "dst": "/vr4mice_screen_recordings/raw_screen_recordings/",
        },
        "time_stamp": None,
        "doe": parse_date(dataset),
        "dataset": dataset,
    }
    return files_info


def move_dataset_files(
    dataset_name: str,
    base_path: str,
    dst_folder: str,
    srcf: str = "/data",
) -> None:
    """Move pickle/npy session files to processed only after population succeeds."""
    # Match get_path(): session files under .../data/ move to srcf/dst_folder.
    dst_path = os.path.join(srcf, dst_folder)
    os.makedirs(dst_path, exist_ok=True)
    moved = False
    for suffix in [".pickle", ".npy"]:
        filename = f"{dataset_name}{suffix}"
        src = os.path.join(base_path, filename)
        if os.path.exists(src):
            shutil.move(src, os.path.join(dst_path, filename))
            moved = True
    if moved:
        logger.info(f"Moved raw files for {dataset_name} to {dst_path}")
        sync_dataset_paths_after_move(dataset_name, srcf=srcf, dstf=dst_folder)
    else:
        logger.debug(f"No raw files found to move for {dataset_name}")


def is_mouse_missing(dataset, raw_data) -> bool:
    """Warn and return True when the mouse of a dataset is not in mice.Mouse.

    Its Session row could not be inserted, so the dataset has to wait until the
    mouse is registered.
    """
    # Lazy import to avoid database connection on module load
    from base_schemas.schemas import mice

    mouse_name = raw_data.get("mouse_name")
    if mouse_name is None or mice.Mouse() & {"mouse_name": mouse_name}:
        return False

    logger.warning(
        "Skipping session %s: mouse '%s' not found in the database.",
        dataset,
        mouse_name,
    )
    return True


def populate_rig(path="/data/data", srcf="/data", dstf="processed", move=True) -> None:
    """
    Populates database tables with data from files in the specified directory.

    Args:
        path (str): The path to the directory containing data files.
    Raises:
        OSError: If the specified directory does not exist.

    The function looks for data files with extensions ".npy" and ".pickle" in the
    specified directory, and assumes that files with the same name (excluding
    extension) correspond to the same dataset.

    For each ".pickle" file found, the function loads its data into a dictionary.
    It then looks for the corresponding ".npy" file and loads its data into the
    same dictionary. If no corresponding ".npy" file is found, the function logs
    an error message and returns.

    The function then populates every applicable table for the dataset. Population
    and file moves are atomic: raw pickle/npy files are moved to the processed
    folder only after every target table row exists in the database. Partial
    population (e.g. Dataset without State) is retried on the next run.

    dataset = name of file : mouse_name_doe_attempt
    """

    gui = os.environ.get("GUI", "false").lower() in ["true", "1", "yes"]

    if gui:
        ext = [".npy", ".pickle"]
    else:
        ext = [".pickle"]

    dir_list = get_filenames(ext, path)

    if ".pickle" in dir_list.keys():

        for pickle_file in dir_list[".pickle"]:
            try:
                logger.info(f"Processing file: {pickle_file}")
                raw_data_pickle, dataset = get_new_file(pickle_file, path)

                raw_data_npy = None

                if ".npy" in dir_list.keys():
                    for npy_file in dir_list[".npy"]:
                        if Path(npy_file).stem == dataset:
                            logger.info(f"Processing file: {npy_file}")
                            raw_data_npy, dataset = get_new_file(npy_file, path)
                            break

                # if .npy file is missing return
                if raw_data_npy is None:
                    if gui:
                        logger.warning(
                            "Skipping session %s: no .npy file from the GUI (GUI=%s).",
                            dataset,
                            gui,
                        )
                        continue

                    logger.warning(
                        f".npy file from GUI was not found for {dataset}; \
                        As .npy files from gui can be skipped (gui flag is {gui}) the population will be continued."
                    )

                    # as there is no .npy, we have to restore some parts of raw_data
                    # (mostly info about filepaths location)
                    files_info = get_files_paths(
                        dataset=dataset,
                        remote_src=None,
                        local_src=srcf,
                        data=path,
                    )  # paths correspond to docker env
                    raw_data = {**files_info, **raw_data_pickle}
                    schemas = [vr4mice]
                else:
                    if is_mouse_missing(dataset, raw_data_npy):
                        continue
                    raw_data = {**raw_data_pickle, **raw_data_npy}
                    schemas = [base, vr4mice]

                complete = populate_dataset_tables(
                    dataset,
                    raw_data,
                    schemas,
                    srcf=srcf,
                    dstf=dstf,
                )
                if complete and move:
                    move_dataset_files(dataset, path, dstf, srcf=srcf)

            except Exception as e:
                logger.warning(f"Population of raw data failed for {pickle_file}: {e}")

    elif ".npy" in dir_list.keys():  # case no pickle
        for npy_file in dir_list[".npy"]:
            try:
                raw_data_npy, dataset = get_new_file(npy_file, path)
                if is_mouse_missing(dataset, raw_data_npy):
                    continue
                raw_data_npy["rig_id"] = 12
                raw_data_npy["license"] = "N/A"
                files_info = get_files_paths(
                    dataset=dataset, remote_src=None, local_src=srcf, data=path
                )  # paths correspond to docker env
                raw_data = {**files_info, **raw_data_npy}
                schemas = [base]

                complete = populate_dataset_tables(
                    dataset,
                    raw_data,
                    schemas,
                    srcf=srcf,
                    dstf=dstf,
                )
                if complete and move:
                    move_dataset_files(dataset, path, dstf, srcf=srcf)
            except Exception as e:
                logger.warning(f"Population of raw data failed for {npy_file}: {e}")
