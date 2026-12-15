"""Pull the mouse roster and lab lookup tables from the shared lab database.

Copies rows that are missing from this pipeline's database, so that mice
registered in the shared database are known before sync_days and ingest run.
Existing rows are never modified or deleted, and nothing is ever written to the
shared database.

Adapted from SCENE-Collaboration/MLAI-Base-schemas (base_schemas/scripts/sync.py).
"""

import os

import datajoint as dj

from vr4mice.utils.logger import Logger

logger = Logger.get_logger()

# In foreign-key order: a table comes after the ones it references.
# Addressed by name because importing base_schemas would create missing tables.
PULL_TABLES = [
    "`mice`.`#strain`",
    "`mice`.`mouse`",
    "`mice`.`sacrificed`",
    "`mice`.`breed`",
    "`mice`.`#surgery_type`",
    "`mice`.`surgery`",
    "`mice`.`#mouse_licensing_geneva`",
    "`exp`.`#experimenter`",
    "`exp`.`#anesthesia`",
    "`exp`.`#rig`",
    "`exp`.`#task`",
    "`exp`.`#optogenetics_region`",
    "`exp`.`#optogenetics_timing`",
    "`exp`.`#optogenetics_variant`",
    "`exp`.`#optogenetics`",
]

SHARED_VARIABLES = ("SHARED_DJ_HOST", "SHARED_DJ_USER", "SHARED_DJ_PWD")


def _with_port(host):
    return host if ":" in host else f"{host}:3306"


def copy_missing_rows(source, target, table_name):
    """Insert the rows of source that are missing from target; return their number."""
    rows = source.FreeTable(table_name).fetch(as_dict=True)
    target_table = target.FreeTable(table_name)
    before = len(target_table)
    target_table.insert(rows, skip_duplicates=True, ignore_extra_fields=True)
    return len(target_table) - before


def pull_base_schema():
    """Pull PULL_TABLES from the shared database (SHARED_DJ_*) into the local one (DJ_*).

    Does nothing when no SHARED_DJ_* variable is set. A failing table does not
    prevent the others from being copied.

    Returns:
        List of the tables that could not be copied.

    Raises:
        ValueError: If the SHARED_DJ_* settings are incomplete, or point to the
            local database.
    """
    missing = [name for name in SHARED_VARIABLES if not os.environ.get(name)]
    if len(missing) == len(SHARED_VARIABLES):
        logger.info("sync_base: SHARED_DJ_HOST is not set, skipping.")
        return []
    if missing:
        raise ValueError(f"sync_base: missing settings in .env: {', '.join(missing)}")

    shared_host = _with_port(os.environ["SHARED_DJ_HOST"])
    local_host = _with_port(os.environ["DJ_HOST"])
    if shared_host == local_host:
        raise ValueError("sync_base: SHARED_DJ_HOST and DJ_HOST are the same database.")

    shared = dj.Instance(
        host=shared_host,
        user=os.environ["SHARED_DJ_USER"],
        password=os.environ["SHARED_DJ_PWD"],
    )
    local = dj.Instance(
        host=local_host,
        user=os.environ["DJ_USER"],
        password=os.environ["DJ_PWD"],
    )

    failed = []
    for table_name in PULL_TABLES:
        try:
            added = copy_missing_rows(shared, local, table_name)
            logger.info("sync_base: %s, %d rows added", table_name, added)
        except Exception:
            logger.exception("sync_base: could not copy %s", table_name)
            failed.append(table_name)
    return failed
