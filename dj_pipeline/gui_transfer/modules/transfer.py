import shutil
from pathlib import Path

from PyQt5.QtWidgets import QFileDialog, QGridLayout, QLabel, QPushButton, QTextEdit

from config.config import config, logger
from modules.template import Template

try:
    from moviepy.editor import VideoFileClip
except ImportError:
    from moviepy import VideoFileClip
from utils.helpers import get_max, get_pattern
from utils.utils import check_files
from utils.session_files import (
    INPUT_VIDEO_FOLDER,
    INPUT_VIDEO_KEYS,
    PATH_KEYS_FOR_SEARCH,
    camera_number_from_filename,
    dataset_stem_from_filename,
    find_related_files,
)


def get_type(filename):
    """
    Determines the type of given file based on its filename and returns associated key.

    Args:
       filename (str): The name of the file.

    Returns:
       str: A string representing the type of the file. The possible values are:
           - "input_video_path" / "input_ts_path": camera 2 (input screen) video and
             timestamps of the 3-camera setup ("_VIDEO2." / "_CAMERA2.")
           - "back_camera": camera 1 files, not transferred
           - "video_path": If the filename contains "VIDEO".
           - "camera_path": If the file contains "TS" (timestamps from camera gui)
           - "dlc_path": If the file is a DLC model file
           - "proc_path": If the file is a processed data file (contains "PROC")
           - "teensy_path": If the file is not any of the above types, returns "teensy_path"
           (as it's the only one file that hasn't keyword)
    """
    # checked in order: the 3-camera folders hold VIDEO1/2/3 and CAMERA1/2/3 side by
    # side, and only camera 3 (DLC top view) is the session video/timestamps
    types = [
        ("input_video_path", "_VIDEO2."),
        ("input_ts_path", "_CAMERA2."),
        ("back_camera", "_VIDEO1."),
        ("back_camera", "_CAMERA1."),
        ("video_path", "VIDEO"),  # get video type, duration
        ("camera_path", "TS"),
        ("dlc_path", "DLC"),  # precise type : model name
        ("proc_path", "PROC"),
    ]

    for key, value in types:
        if value in filename:
            return key
    return "teensy_path"


def _set_path_format():
    """
    Returns a dictionary containing the file path formats for different types of files.

    Returns:
      dict: A dictionary where each key represents a file type and its value is a string or a list of strings
      specifying the expected file path format(s) for that type.
    """
    return {
        "teensy_path": "*_*_?.pickle",
        "video_path": ["*_*_*_*.avi", "*_*_*_*_VIDEO.*"],  # get video type, duration
        "camera_path": ["TIMESTAMP_*_*_*.npy", "TS_*_*_*.npy", "*_*_*_TS.npy"],
        "dlc_path": [
            "*DLC*.h5",
            "*DLC*_meta.pickle",
            "*_*_*_*_DLC.hdf5",
        ],  # precise type : model name
        "proc_path": ["*PROC"],
        "input_video_path": "*_*_*_*_VIDEO2.avi",
        "input_ts_path": "TS_*_*_*_*_CAMERA2.npy",
    }


def _set_labels():
    """
    Creates a dictionary of labels to be used as prompts for user input during an experiment setup.

    Returns:
        dict: A dictionary containing labels for user prompts.
    """
    return {
        "teensy_path": "teensy",
        "dlc_path": "dlc",
        "camera_path": "camera",  # ts
        "video_path": "video",
        "proc_path": "proc",
        "input_video_path": "input video",
        "input_ts_path": "input timestamps",
        # "self_path"
    }


def _path_is_remote(key):
    """
    Determines whether the specified file type is not sent to the pipeline server.
    It's the case of the video_path-typed file (stays on the rig) and of the input
    videos (copied to the Synology instead, see utils.copy_input_videos)

    Args:
      key (str): The file type (key) to check.

    Returns:
      bool: True if the file type is not sent with scp, False otherwise.
    """
    return key == "video_path" or key in INPUT_VIDEO_KEYS


def get_dst_folder(key):
    """
    Determines the name of destination folder for every file type.
    (used to define the destination remote directory for file transfer)

    Args:
      key (str): The file type to check.

    Returns:
      str: The destination folder for the specified file type.
       If the file type is not teensy_path or gui_output, dlc_video is returned.
    """
    if key == "teensy_path" or key == "gui_output":
        return "data"
    if key in INPUT_VIDEO_KEYS:
        return INPUT_VIDEO_FOLDER
    return "dlc_video"


class Transfer(Template):
    """
    Class to handle file transfer.
    """

    def __init__(self, widget, keys=None):
        """
        Initialize Transfer class.

        Args:
           widget (QWidget): QWidget that the class is running on (main widget)
           keys (list, optional): List of keys to use.
                    Defaults to None that corresponds to the use of all defined keys.
        """
        super().__init__(widget=widget, nick="transfer", labels=_set_labels())

        self.files_labels = dict()
        self.transfer_file = dict()

        self.path_format = _set_path_format()
        self.cache_paths = dict()

        if keys is None:
            keys = _set_labels().keys()
        # the input video slots only show when a Synology destination is configured
        self.keys = [
            k for k in keys if k not in INPUT_VIDEO_KEYS or config.get_input_video_dst
        ]

    def get_nick(self):
        """
        Get the nick name.
        Returns:
           str: The nick name.
        """
        return self.nick

    def get_format(self, key=None):
        """
        Get the path format for the specified key.

        Args:
           key (str, optional): The key to get the path format for.

        Returns:
           dict or str: The path format for the specified key, or all path formats (if key is None)
        """
        if key is not None and key in self.get_keys():
            return self.path_format[key]
        return self.path_format

    def get_labels(self, key=None):
        """
        Get the label(s) for the specified key.

        Args:
            key (str, optional): The key to get the label(s) for.

        Returns:
            list or str: The label(s) for the specified key, or all labels (if key is None)
        """
        if key is not None and key in self.get_keys():
            return self.labels[key]
        return self.labels.values()

    def get_keys(self):
        """
        Get the keys.

        Returns:
          list: The keys.
        """
        return self.keys

    def get_optional_keys(self):
        """
        Keys that can be left empty at submit (checked in utils.check_input_video).
        """
        return [k for k in INPUT_VIDEO_KEYS if k in self.keys]

    def get_input_video_files(self):
        """
        Get the selected input video and timestamps, {key: file info or None}.
        Empty if no Synology destination is configured.
        """
        return {k: self.transfer_file.get(k) for k in self.get_optional_keys()}

    def clear_input_video_files(self):
        """
        Unselect the input video and timestamps (submit the session without them).
        """
        for key in self.get_optional_keys():
            self.transfer_file[key] = None
            self.files_labels[key].setText("")

    def get_info(self):
        """
        Get the transfer files and the info: all data that will be added in .npy output file.

        Returns:
            dict: The transfer files and the info.
        """
        return {**self.transfer_file, **self.info}

    def get_transfer_files(self, key=None, send=False):
        """
        Get all the files that should be transferred (if send true), or just all known files from transfer dictionary.

        Args:
          key (str, optional): The key to get the transfer file for. Defaults to None.
          send (bool, optional): Whether to only return files that are not remote. Defaults to False.

        Returns:
          dict or None: The transfer file for the specified key, or all transfer files.
        """
        if key is not None:
            if key in self.transfer_file:
                return self.transfer_file[key]
            return None

        if send is True:
            ret = dict()
            for k, f in self.transfer_file.items():
                if not _path_is_remote(k):
                    ret[k] = f
            return ret

        return self.transfer_file

    def get_processed_files(self):
        """
        Get files that should be moved to processed_path after a successful submit.

        Every file that was actually transferred (i.e. not remote-only, see
        _path_is_remote) moves to processed_path once submit succeeds -
        that's teensy/dlc/camera/proc plus the GUI-generated gui_output.
        video_path is excluded: videos stay on the rig, they're never
        transferred, so there's nothing to move.
        """
        ret = list()
        for key in ("gui_output", "teensy_path"):
            # not get_transfer_files(key): gui_output is no GUI slot (not in
            # self.keys), so it returned the whole dict of files
            info = self.transfer_file.get(key)
            if info:
                ret.append(info)
        return ret

    def _mouse_is_selected(self, mouse):
        name = mouse.values["mouse_name"].currentText()
        return name not in ("", "-")

    def _sync_metadata_from_file(self, mouse, exp, dj_dict, parsed):
        if parsed is False or not isinstance(parsed, tuple):
            return True
        if not mouse.get_auto():
            return True

        _mouse, _attempt, _date = parsed
        if not mouse.update_mouse(_mouse, dj_dict):
            return False
        if not exp.update_date(_date):
            return False
        if not exp.update_attempt(_attempt):
            return False
        return True

    def get_cache_paths(self):
        """
        Get the cache paths.

        Returns:
            dict: The cache paths.
        """
        return self.cache_paths

    def _transfer_buttons(self, dj_dict, args):
        """
        Create buttons for file transfer.

        Args:
            dj_dict (dict): The datajoint dictionary.
            args (dict): The arguments dictionary
                        that contains links to other fields of gui, to have access to mouse/exp/opto
        """
        section_name = "FILES FOR TRANSFER"
        label = QLabel(section_name)
        self.main_layout.addWidget(label)
        label.setStyleSheet("font-weight: bold")

        layout = QGridLayout()
        self.main_layout.addLayout(layout)
        i = 0
        j = 0
        len_elm = (get_max(self.get_labels()) + 10) * 10

        for key in self.keys:
            self.transfer_file[key] = None

            # no_file = QCheckBox(self)
            # no_file.setText("no file")
            # layout.addWidget(no_file, i, j)

            msg = "Add " + self.get_labels(key) + " file"
            file_browse = QPushButton(msg)
            file_browse.setFixedWidth(len_elm)

            file_browse.clicked.connect(
                lambda evt, key=key, args=args: self._open_file_dialog(
                    evt, key, dj_dict, args
                )
            )

            layout.addWidget(file_browse, i, j)
            self.files_labels[key] = QTextEdit("")  # QLabel("")
            self.files_labels[key].setReadOnly(True)
            # 2 lines: a full rig path fits, longer selections scroll
            text_box = self.files_labels[key]
            text_box.setFixedHeight(
                2 * text_box.fontMetrics().lineSpacing()
                + 2 * int(text_box.document().documentMargin())
                + 2 * text_box.frameWidth()
            )
            layout.addWidget(self.files_labels[key], i, j + 1)

            i += 1

        self.main_layout.addStretch()

    def _open_file_dialog(self, evt, key, dj_dict, args):
        """
        Opens a file dialog to select one or multiple image files and updates the GUI accordingly.

        Args:
          evt: The event that triggered the file dialog.
          key (str): The key of the file selector widget.
          dj_dict: A dictionary of parameters for the data joint pipeline.
          args (dict): A dictionary of arguments including the mouse and experiment parameters.

        Returns:
          bool: False if the file selection is invalid, True otherwise.

        Note:
            according to selected file it updates mouse and exp fields, predicts other files to upload
        """
        mouse = args["mouse"]
        exp = args["exp"]
        # cache = args["cache"]

        format = self.get_format(key)
        multiple_on = False

        if multiple_on and key == "dlc_path":
            filenames, _ = QFileDialog.getOpenFileNames(
                self.widget,
                "Select Files",
                config.get_path(key),
                "Images (" + get_pattern(key, format) + ")",
            )
        else:
            filenames, _ = QFileDialog.getOpenFileName(
                self.widget,
                "Select Files",
                config.get_path(key),  # where
                "Images (" + get_pattern(key, format) + ")",
            )

        if filenames is not None and len(filenames) > 0:
            ret = check_files(key, filenames, self.get_format(key))

            if ret is False:
                return False

            if not self._sync_metadata_from_file(mouse, exp, dj_dict, ret):
                return False

            self._set_file(key, filenames)
            self._set_cache_paths(key, filenames)
            self.files_labels[key].setText(str(filenames))

            processed_keys = self._pre_fetch_files(filenames, skip_path=filenames)
            processed_keys.append(key)
            self._check_video(processed_keys)
            return True

        return False

    def _check_video(self, keys, video_label="video_path"):
        """
        Extracting of video's metadata and updates `self.info` dictionary.
        Args:
            keys (List[str]): List of keys to check for video file.
            video_label (str): Key to video file in `self.transfer_file`
        """

        if video_label in keys:
            info_video = self.transfer_file[video_label]
            filename = Path(info_video["src"]).joinpath(info_video["filename"])
            self.info["video_meta"] = dict()
            self.info["video_meta"]["duration"] = 0
            self.info["video_meta"]["fps"] = 0
            self.info["video_meta"]["width"] = 0
            self.info["video_meta"]["height"] = 0

            try:
                clip = VideoFileClip(str(filename))
                if clip:
                    if clip.duration:
                        self.info["video_meta"]["duration"] = clip.duration
                    if clip.fps:
                        self.info["video_meta"]["fps"] = clip.fps
                    if clip.size:
                        (
                            self.info["video_meta"]["width"],
                            self.info["video_meta"]["height"],
                        ) = clip.size
            except Exception as e:
                logger.warning(f"An error occurred while processing the video: {e}")

    def _pre_fetch_files(self, filenames, skip_path=None):
        """
        Find sibling session files across configured rig folders.

        On multi-camera rigs, the picked file's camera index (if any, e.g.
        "..._CAMERA3.npy" / "..._VIDEO3.avi") constrains which sibling
        camera/video file gets auto-filled, so it matches the camera the
        user actually selected instead of whichever camera sorts first.
        """
        dataset_stem = dataset_stem_from_filename(filenames)
        if not dataset_stem:
            logger.warning(f"Could not parse session from filename: {filenames}")
            return []

        camera_number = camera_number_from_filename(filenames)

        path_by_key = {
            path_key: config.get_path(path_key) for path_key in PATH_KEYS_FOR_SEARCH
        }
        related = find_related_files(
            dataset_stem, path_by_key, get_type, _set_path_format()
        )
        skip_resolved = Path(skip_path).resolve() if skip_path else None

        processed_keys = list()
        for file_key, filepath in related.items():
            if file_key not in self.keys:
                continue
            if skip_resolved and filepath.resolve() == skip_resolved:
                continue
            if not filepath.exists():
                logger.warning(f"Related file not found: {filepath}")
                continue
            self._set_file(file_key, filepath)
            self._set_cache_paths(file_key, filepath)
            self.files_labels[file_key].setText(str(filepath))
            processed_keys.append(file_key)
        return processed_keys

    def _set_file(self, key, filename):
        """
        Sets the file path of a given key and updates the transfer file dictionary.

        Args:
        key (str): The key corresponding to the file.
        filename (str): The path of the file.

        """

        if key in INPUT_VIDEO_KEYS:
            dst_folder = config.get_input_video_dst
        else:
            dst_folder = config.get_dst_path
        dst = Path(dst_folder).joinpath(get_dst_folder(key))

        self.transfer_file[key] = {
            "filename": str(Path(filename).name),
            "src": str(Path(filename).parent),
            "dst": str(dst),
        }

    def set_npy(self, npy_file):
        """
        Sets the file path of a "gui_output" key and updates the transfer file dictionary.
        """
        self._set_file(key="gui_output", filename=npy_file)

    def _set_cache_paths(self, key, filename):
        """
        Updates the cache paths and the configuration with the parent folder of the given file(s).
        Used to pre-charge files from the folder where they were previously detected.

        Args:
          key (str): The key to use when storing the cache path.
          filename (Union[str, Tuple[str], List[str]]): The filename or list of filenames for which to update the cache path.
        """

        if isinstance(filename, tuple) or isinstance(filename, list):
            filename = filename[0]
        path = str(Path(filename).parent)
        self.cache_paths[key] = path
        config.update(key, path)

    def run(self, dj_dict, args):
        """
        Wrapper to keep the unique interface to class entry point
        """
        self._transfer_buttons(dj_dict, args)
