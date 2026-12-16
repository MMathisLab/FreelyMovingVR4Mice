"""Shared runtime setup for run.py, cron_scenario.py, and other entry points."""

import logging
import sys
import warnings

_verbose = False


class _DataJointNoiseFilter(logging.Filter):
    """Drop repetitive DJ 2.x messages that are safe to ignore after explicit-key fixes."""

    _SKIP_SUBSTRINGS = ("Semantic check disabled: ~lineage table not found",)

    def filter(self, record: logging.LogRecord) -> bool:
        if _verbose:
            return True
        message = record.getMessage()
        return not any(skip in message for skip in self._SKIP_SUBSTRINGS)


def is_verbose() -> bool:
    return _verbose


def _log_uncaught_exception(exc_type, exc_value, exc_traceback):
    """Log uncaught exceptions with their traceback.

    DataJoint 2.x installs an excepthook whose formatter drops the traceback,
    leaving only "Uncaught exception" in the cron logs.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    from vr4mice.utils.logger import Logger

    Logger.get_logger().critical(
        "Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback)
    )


def configure_runtime(*, verbose: bool = False, debug: bool = False):
    """Configure warnings, third-party log levels, and the vr4mice logger."""
    global _verbose
    _verbose = verbose or debug

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings(
        "ignore",
        message=r".*contains underscores.*",
        category=UserWarning,
    )

    dj_logger = logging.getLogger("datajoint")
    dj_logger.addFilter(_DataJointNoiseFilter())
    dj_logger.setLevel(logging.DEBUG if _verbose else logging.WARNING)

    logging.getLogger("settings").setLevel(logging.ERROR)

    from vr4mice.utils.logger import Logger, config_logger

    config_logger(level="INFO", debug=debug or verbose)
    # After the import above, which loads datajoint and its own excepthook.
    sys.excepthook = _log_uncaught_exception
    return Logger.get_logger()
