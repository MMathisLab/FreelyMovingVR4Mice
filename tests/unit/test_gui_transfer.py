"""
Unit tests for dj_pipeline/gui_transfer (rig PyQt GUI helpers).

These tests cover config loading, menu fetch, metadata helpers, and localhost
file transfer without opening the GUI window.
"""

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GUI_TRANSFER = PROJECT_ROOT / "dj_pipeline" / "gui_transfer"


@pytest.fixture
def sample_menu_dict():
    return {
        "MouseDict": {"Testmouse": {"mouse_name": "Testmouse"}},
        "experimenter_name": ["alice"],
    }


@pytest.fixture
def gui_config_paths(tmp_path, sample_menu_dict):
    menu_src = tmp_path / "remote_menu.npy"
    np.save(menu_src, sample_menu_dict, allow_pickle=True)
    menu_dst = tmp_path / "host_menu.npy"

    config_data = {
        "ip": "localhost",
        "host": "",
        "remote_dropdown_menu": str(menu_src),
        "host_dropdown_menu": str(menu_dst),
        "gui_output_folder": str(tmp_path / "output"),
        "cache": str(tmp_path / "cache.json"),
        "remote_dst": str(tmp_path / "remote"),
        "raw_data_src": str(tmp_path / "raw"),
        "dlc_path": str(tmp_path / "dlc"),
        "proc_path": str(tmp_path / "proc"),
        "video_path": str(tmp_path / "video"),
        "camera_path": str(tmp_path / "camera"),
        "teensy_path": str(tmp_path / "teensy"),
        "processed_path": str(tmp_path / "processed"),
    }
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config_data))
    return config_file, menu_src, menu_dst, config_data


def _reload_gui_modules(config_file):
    os.environ["config_path"] = str(config_file)
    os.environ["config_name"] = "config.json"

    if str(GUI_TRANSFER) not in sys.path:
        sys.path.insert(0, str(GUI_TRANSFER))

    for name in list(sys.modules):
        if name in {
            "config.config",
            "utils.utils",
            "modules.transfer",
        } or name.startswith(("utils.", "modules.", "config.")):
            del sys.modules[name]

    config_mod = importlib.import_module("config.config")
    return importlib.reload(config_mod)


@pytest.fixture
def gui_modules(gui_config_paths):
    config_file, menu_src, menu_dst, config_data = gui_config_paths
    config_mod = _reload_gui_modules(config_file)
    utils_mod = importlib.import_module("utils.utils")
    return {
        "config": config_mod,
        "utils": utils_mod,
        "menu_src": menu_src,
        "menu_dst": menu_dst,
        "config_data": config_data,
        "config_file": config_file,
    }


@pytest.fixture
def transfer_module(gui_modules):
    return importlib.import_module("modules.transfer")


def test_get_system_config_defaults_without_env(monkeypatch):
    monkeypatch.delenv("config_path", raising=False)
    monkeypatch.delenv("config_name", raising=False)

    if str(GUI_TRANSFER) not in sys.path:
        sys.path.insert(0, str(GUI_TRANSFER))

    config_mod = importlib.import_module("config.config")
    config_mod = importlib.reload(config_mod)

    loaded = config_mod.get_system_config()
    assert isinstance(loaded, dict)
    assert "ip" in loaded


def test_get_menu_path_localhost_copy(gui_modules):
    path = gui_modules["config"].config.get_menu_path
    assert path == str(gui_modules["menu_dst"])
    assert gui_modules["menu_dst"].exists()
    loaded = np.load(gui_modules["menu_dst"], allow_pickle=True).item()
    assert loaded["experimenter_name"] == ["alice"]


def test_get_menu_path_missing_source_returns_false(gui_modules):
    config_data = gui_modules["config_data"]
    config_data["remote_dropdown_menu"] = "/nonexistent/gui_menu.npy"
    gui_modules["config_file"].write_text(json.dumps(config_data))
    config_mod = _reload_gui_modules(gui_modules["config_file"])
    assert config_mod.config.get_menu_path is False


def test_get_menu_path_same_path_skips_copy(gui_modules):
    config_data = gui_modules["config_data"]
    config_data["host_dropdown_menu"] = str(gui_modules["menu_src"])
    gui_modules["config_file"].write_text(json.dumps(config_data))
    config_mod = _reload_gui_modules(gui_modules["config_file"])
    assert config_mod.config.get_menu_path == str(gui_modules["menu_src"])


def test_load_dj_input(gui_modules):
    utils = gui_modules["utils"]
    cache = gui_modules["config_data"]["cache"]
    dj_dict, date, json_dict = utils.load_dj_input(
        path_dj_data=str(gui_modules["menu_src"]),
        path_json=cache,
    )
    assert dj_dict["experimenter_name"] == ["alice"]
    assert isinstance(date, str)
    assert json_dict == {}


def test_get_dataset(gui_modules):
    utils = gui_modules["utils"]
    dataset = utils.get_dataset(
        {"mouse_name": "Testmouse"},
        {"doe": "2023-02-22", "attempt": 2},
    )
    assert dataset == "Testmouse_2023-02-22_2"


def test_check_file_format_teensy(gui_modules):
    utils = gui_modules["utils"]
    result = utils.check_file_format(
        "teensy",
        "Testmouse_2023-02-22_2.pickle",
        "*_*_*.pickle",
    )
    assert result == ("Testmouse", "2", "2023-02-22")


def test_check_file_format_camera(gui_modules):
    utils = gui_modules["utils"]
    result = utils.check_file_format(
        "camera",
        "TS_Testmouse_2023-02-22_2.npy",
        "TS_*_*_*.npy",
    )
    assert result == ("Testmouse", "2", "2023-02-22")


def test_get_type(transfer_module):
    get_type = transfer_module.get_type
    assert get_type("Imagingsource_Testmouse_2023-02-22_2_VIDEO.mp4") == "video_path"
    assert get_type("TS_Testmouse_2023-02-22_2.npy") == "camera_path"
    assert get_type("Imagingsource_Testmouse_2023-02-22_2_DLC.hdf5") == "dlc_path"
    assert get_type("Imagingsource_Testmouse_2023-02-22_2_PROC") == "proc_path"
    assert get_type("Testmouse_2023-02-22_2.pickle") == "teensy_path"


def test_get_processed_files_includes_gui_output(transfer_module, tmp_path):
    """
    Regression test: get_transfer_files(key="gui_output") used to fall back to
    returning the *entire* transfer_file dict, since "gui_output" is not one of
    the button-driven keys in self.keys. get_processed_files() then handed that
    whole blob to move_files(), which crashed with KeyError('src') on submit.
    """
    Transfer = transfer_module.Transfer

    class StubWidget:
        main_layout = None

    transfer = Transfer(widget=StubWidget(), keys=["teensy_path"])

    teensy_file = tmp_path / "Testmouse_2023-02-22_2.pickle"
    teensy_file.write_text("p")
    transfer._set_file("teensy_path", str(teensy_file))

    npy_file = tmp_path / "Testmouse_2023-02-22_2.npy"
    npy_file.write_text("n")
    transfer.set_npy(str(npy_file))

    processed = transfer.get_processed_files()
    assert len(processed) == 2
    for info in processed:
        assert isinstance(info, dict)
        assert "src" in info
        assert "filename" in info


def test_get_processed_files_moves_all_transferred_types_but_not_video(
    transfer_module, tmp_path
):
    """
    dlc_path/camera_path/proc_path get scp'd to the server just like teensy_path,
    so their rig originals must also be queued for processed_path - previously
    only teensy_path and gui_output were. video_path is the one exception: videos
    stay on the rig and are never transferred, so it must NOT show up here.
    """
    Transfer = transfer_module.Transfer

    class StubWidget:
        main_layout = None

    keys = ["teensy_path", "dlc_path", "camera_path", "video_path", "proc_path"]
    transfer = Transfer(widget=StubWidget(), keys=keys)

    for key, suffix in [
        ("teensy_path", ".pickle"),
        ("dlc_path", "_DLC.hdf5"),
        ("camera_path", "_TS.npy"),
        ("video_path", "_VIDEO3.avi"),
        ("proc_path", "_PROC"),
    ]:
        f = tmp_path / f"Testmouse_2023-02-22_2{suffix}"
        f.write_text("x")
        transfer._set_file(key, str(f))

    npy_file = tmp_path / "Testmouse_2023-02-22_2.npy"
    npy_file.write_text("n")
    transfer.set_npy(str(npy_file))

    processed = transfer.get_processed_files()
    processed_filenames = {info["filename"] for info in processed}

    assert processed_filenames == {
        "Testmouse_2023-02-22_2.pickle",
        "Testmouse_2023-02-22_2_DLC.hdf5",
        "Testmouse_2023-02-22_2_TS.npy",
        "Testmouse_2023-02-22_2_PROC",
        "Testmouse_2023-02-22_2.npy",
    }
    assert "Testmouse_2023-02-22_2_VIDEO3.avi" not in processed_filenames


def test_transfer_file_localhost_copy(gui_modules, tmp_path):
    utils = gui_modules["utils"]
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    sample = src_dir / "Testmouse_2023-02-22_2.pickle"
    sample.write_text("pickle-bytes")

    ok, path = utils._transfer_file(
        {"src": str(src_dir), "dst": str(dst_dir), "filename": sample.name},
        "localhost:",
    )
    assert ok is True
    assert (dst_dir / sample.name).exists()
    assert path == sample


def test_check_file_format_dlc(gui_modules):
    utils = gui_modules["utils"]
    result = utils.check_file_format(
        "dlc_path",
        "Imagingsource_Testmouse_2023-02-22_2_DLC.hdf5",
        ["*DLC*.h5", "*DLC*_meta.pickle", "*_*_*_*_DLC.hdf5"],
    )
    assert result == ("Testmouse", "2", "2023-02-22")


def test_move_files(gui_modules, tmp_path):
    utils = gui_modules["utils"]
    processed = Path(gui_modules["config_data"]["processed_path"])
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    sample = src_dir / "Testmouse_2023-02-22_2.pickle"
    sample.write_text("pickle-bytes")

    utils.move_files(
        [
            {
                "src": str(src_dir),
                "dst": str(tmp_path / "remote"),
                "filename": sample.name,
            }
        ]
    )
    assert (processed / sample.name).exists()
    assert not sample.exists()


def test_config_validate(gui_modules):
    ok, message = gui_modules["config"].Config.validate()
    assert ok is True
    assert message == ""


def test_find_related_files(gui_modules, tmp_path):
    from utils.session_files import find_related_files
    from modules.transfer import get_type

    config_data = gui_modules["config_data"]
    dlc_dir = Path(config_data["dlc_path"])
    teensy_dir = Path(config_data["teensy_path"])
    dlc_dir.mkdir(parents=True, exist_ok=True)
    teensy_dir.mkdir(parents=True, exist_ok=True)

    stem = "Testmouse_2023-02-22_2"
    teensy = teensy_dir / f"{stem}.pickle"
    ts = dlc_dir / f"TS_{stem}.npy"
    dlc = dlc_dir / f"Imagingsource_{stem}_DLC.hdf5"
    teensy.write_text("p")
    ts.write_text("t")
    dlc.write_text("d")

    path_by_key = {
        k: config_data[k]
        for k in config_data
        if k.endswith("_path") or k == "raw_data_src"
    }
    related = find_related_files(stem, path_by_key, get_type)
    assert related["teensy_path"] == teensy
    assert related["camera_path"] == ts
    assert related["dlc_path"] == dlc


def test_camera_number_from_filename():
    from utils.session_files import camera_number_from_filename

    assert (
        camera_number_from_filename("TS_vr4mice_Yurumi_2026-07-23_1_CAMERA3.npy") == 3
    )
    assert camera_number_from_filename("vr4mice_Yurumi_2026-07-23_1_VIDEO3.avi") == 3
    assert (
        camera_number_from_filename("Imagingsource_Testmouse_2023-02-22_2_VIDEO.mp4")
        is None
    )
    assert camera_number_from_filename("Testmouse_2023-02-22_2.pickle") is None


def test_find_related_files_multi_camera_matches_selected_camera(gui_modules):
    """
    On a multi-camera rig, picking the CAMERA3 timestamps file should find the
    matching VIDEO3 file, not whichever camera number sorts first.
    """
    from utils.session_files import find_related_files

    def get_type(filename):
        if "VIDEO" in filename:
            return "video_path"
        if "CAMERA" in filename:
            return "camera_path"
        return "teensy_path"

    config_data = gui_modules["config_data"]
    camera_dir = Path(config_data["camera_path"])
    video_dir = Path(config_data["video_path"])
    camera_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    stem = "Yurumi_2026-07-23_1"
    for n in (1, 2, 3):
        (camera_dir / f"TS_vr4mice_{stem}_CAMERA{n}.npy").write_text("t")
        (video_dir / f"vr4mice_{stem}_VIDEO{n}.avi").write_text("v")

    path_by_key = {
        k: config_data[k]
        for k in config_data
        if k.endswith("_path") or k == "raw_data_src"
    }

    related = find_related_files(stem, path_by_key, get_type, camera_number=3)
    assert related["camera_path"] == camera_dir / f"TS_vr4mice_{stem}_CAMERA3.npy"
    assert related["video_path"] == video_dir / f"vr4mice_{stem}_VIDEO3.avi"


def _setup_ambiguous_cameras(gui_modules, stem, camera_numbers, with_dlc=True):
    def get_type(filename):
        if "VIDEO" in filename:
            return "video_path"
        if "CAMERA" in filename:
            return "camera_path"
        if "DLC" in filename:
            return "dlc_path"
        return "teensy_path"

    config_data = gui_modules["config_data"]
    camera_dir = Path(config_data["camera_path"])
    video_dir = Path(config_data["video_path"])
    dlc_dir = Path(config_data["dlc_path"])
    camera_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    dlc_dir.mkdir(parents=True, exist_ok=True)

    for n in camera_numbers:
        (camera_dir / f"TS_vr4mice_{stem}_CAMERA{n}.npy").write_text("t")
        (video_dir / f"vr4mice_{stem}_VIDEO{n}.avi").write_text("v")
    if with_dlc:
        (dlc_dir / f"vr4mice_{stem}_DLC.hdf5").write_text("d")

    path_by_key = {
        k: config_data[k]
        for k in config_data
        if k.endswith("_path") or k == "raw_data_src"
    }
    return get_type, path_by_key, camera_dir, video_dir


def test_find_related_files_multi_camera_leaves_blank_when_default_absent(
    gui_modules,
):
    """
    Picking a file with no camera suffix (e.g. DLC output) gives no camera
    number to match on. When DEFAULT_CAMERA_NUMBER (3) isn't among the
    present cameras, there's no safe default to autocomplete to, so those
    roles are left out of the result rather than falling back to e.g. the
    highest camera number.
    """
    from utils.session_files import find_related_files

    stem = "Yurumi_2026-07-23_1"
    get_type, path_by_key, camera_dir, video_dir = _setup_ambiguous_cameras(
        gui_modules, stem, (1, 2, 4)
    )

    related = find_related_files(stem, path_by_key, get_type, camera_number=None)
    assert "camera_path" not in related
    assert "video_path" not in related


def test_find_related_files_multi_camera_prefers_default_camera_when_ambiguous(
    gui_modules,
):
    """
    When DEFAULT_CAMERA_NUMBER (3) is among the present cameras, it should be
    preferred over the max camera number.
    """
    from utils.session_files import find_related_files

    stem = "Yurumi_2026-07-23_1"
    get_type, path_by_key, camera_dir, video_dir = _setup_ambiguous_cameras(
        gui_modules, stem, (1, 2, 3, 4)
    )

    related = find_related_files(stem, path_by_key, get_type, camera_number=None)
    assert related["camera_path"] == camera_dir / f"TS_vr4mice_{stem}_CAMERA3.npy"
    assert related["video_path"] == video_dir / f"vr4mice_{stem}_VIDEO3.avi"


def test_find_related_files_explicit_camera_absent_leaves_role_unfilled(gui_modules):
    """
    If the requested camera_number has no matching file for a role, that
    role is simply left out of the result rather than falling back.
    """
    from utils.session_files import find_related_files

    stem = "Yurumi_2026-07-23_1"
    get_type, path_by_key, camera_dir, video_dir = _setup_ambiguous_cameras(
        gui_modules, stem, (1, 2), with_dlc=False
    )

    related = find_related_files(stem, path_by_key, get_type, camera_number=3)
    assert "camera_path" not in related
    assert "video_path" not in related


def test_find_related_files_explicit_camera_prefers_exact_over_unnumbered(
    gui_modules,
):
    """
    When camera_number is set and a role has both an exact-numbered match
    and a legacy unnumbered file, the exact match must win.
    """
    from utils.session_files import find_related_files

    def get_type(filename):
        return "video_path"

    config_data = gui_modules["config_data"]
    video_dir = Path(config_data["video_path"])
    video_dir.mkdir(parents=True, exist_ok=True)

    stem = "Yurumi_2026-07-23_1"
    legacy = video_dir / f"vr4mice_{stem}_VIDEO.avi"
    exact = video_dir / f"vr4mice_{stem}_VIDEO3.avi"
    legacy.write_text("legacy")
    exact.write_text("exact")

    path_by_key = {
        k: config_data[k]
        for k in config_data
        if k.endswith("_path") or k == "raw_data_src"
    }

    related = find_related_files(stem, path_by_key, get_type, camera_number=3)
    assert related["video_path"] == exact


def test_adjust_keys_uses_display_text(gui_modules):
    utils = gui_modules["utils"]
    info = {"Rig": "12 - AR"}
    key2info = {"12 - AR": 12}
    primary_keys = {"Rig": "rig_id"}
    utils.adjust_keys(info, {"Rig": None}, key2info, primary_keys)
    assert info == {"rig_id": 12}


def test_get_type_three_cameras(transfer_module):
    get_type = transfer_module.get_type
    ds = "vr4mice_Xestia_2026-08-21_1"
    assert get_type(f"{ds}_VIDEO2.avi") == "input_video_path"
    assert get_type(f"TS_{ds}_CAMERA2.npy") == "input_ts_path"
    assert get_type(f"{ds}_VIDEO1.avi") == "back_camera"
    assert get_type(f"TS_{ds}_CAMERA1.npy") == "back_camera"
    assert get_type(f"{ds}_VIDEO3.avi") == "video_path"
    assert get_type(f"TS_{ds}_CAMERA3.npy") == "camera_path"


@pytest.mark.parametrize("camera_number", [None, 3])
def test_find_related_files_three_cameras(transfer_module, tmp_path, camera_number):
    from utils.session_files import find_related_files

    stem = "Xestia_2026-08-21_1"
    run = tmp_path / stem / "run_0001"
    run.mkdir(parents=True)
    for name in (
        f"TS_vr4mice_{stem}_CAMERA1.npy",
        f"TS_vr4mice_{stem}_CAMERA2.npy",
        f"TS_vr4mice_{stem}_CAMERA3.npy",
        f"vr4mice_{stem}_VIDEO1.avi",
        f"vr4mice_{stem}_VIDEO2.avi",
        f"vr4mice_{stem}_VIDEO3.avi",
    ):
        (run / name).write_text("x")
    related = find_related_files(
        stem,
        {"dlc_path": str(run)},
        transfer_module.get_type,
        camera_number=camera_number,
    )
    assert related["camera_path"].name == f"TS_vr4mice_{stem}_CAMERA3.npy"
    assert related["video_path"].name == f"vr4mice_{stem}_VIDEO3.avi"
    assert related["input_video_path"].name == f"vr4mice_{stem}_VIDEO2.avi"
    assert related["input_ts_path"].name == f"TS_vr4mice_{stem}_CAMERA2.npy"


def test_find_related_files_prefers_expected_format(transfer_module, tmp_path):
    from utils.session_files import find_related_files

    # rig folders since 2026-12: .mp4 videos (copied to .avi) and unprefixed
    # duplicates of the DLC/PROC files
    stem = "Kagu_2026-12-14_1"
    run = tmp_path / stem / "run_0001"
    run.mkdir(parents=True)
    for name in (
        f"{stem}_DLC.hdf5",
        f"{stem}_PROC",
        f"{stem}_opencv_cam2.mp4",
        f"vr4mice_{stem}_DLC.hdf5",
        f"vr4mice_{stem}_PROC",
        f"vr4mice_{stem}_VIDEO2.mp4",
        f"vr4mice_{stem}_VIDEO2.avi",
        f"vr4mice_{stem}_VIDEO3.mp4",
        f"vr4mice_{stem}_VIDEO3.avi",
    ):
        (run / name).write_text("x")
    related = find_related_files(
        stem,
        {"dlc_path": str(run)},
        transfer_module.get_type,
        transfer_module._set_path_format(),
    )
    assert related["dlc_path"].name == f"vr4mice_{stem}_DLC.hdf5"
    assert related["proc_path"].name == f"vr4mice_{stem}_PROC"
    assert related["video_path"].name == f"vr4mice_{stem}_VIDEO3.avi"
    assert related["input_video_path"].name == f"vr4mice_{stem}_VIDEO2.avi"


def test_input_videos_not_sent_with_scp(transfer_module):
    for key in ("input_video_path", "input_ts_path"):
        assert transfer_module._path_is_remote(key)
        assert transfer_module.get_dst_folder(key) == "raw_input_videos"
    assert not transfer_module._path_is_remote("camera_path")


def _input_pair(folder, dataset, day=None, times=None):
    from datetime import datetime

    folder.mkdir(parents=True, exist_ok=True)
    video = folder / f"vr4mice_{dataset}_VIDEO2.avi"
    stamps = folder / f"TS_vr4mice_{dataset}_CAMERA2.npy"
    video.write_bytes(b"v" * 20)
    if times is None:
        start = datetime.fromisoformat(day or dataset.split("_")[1]).timestamp()
        times = start + 12 * 3600 + np.arange(100) * 0.008
    np.save(stamps, np.asarray(times, dtype=float))
    return video, stamps


def test_check_input_video_pair_ok(gui_modules, tmp_path):
    from utils.session_files import check_input_video_pair

    dataset = "Xestia_2026-08-21_1"
    video, stamps = _input_pair(tmp_path / dataset / "run_0001", dataset)
    assert check_input_video_pair(dataset, video, stamps) == []


def test_check_input_video_pair_problems(gui_modules, tmp_path):
    from utils.session_files import check_input_video_pair

    dataset = "Yurumi_2026-08-11_2"
    # rig naming bug: files of the _2 session named after attempt 1
    video, stamps = _input_pair(tmp_path / dataset / "run_0001", "Yurumi_2026-08-11_1")
    problems = check_input_video_pair("Yurumi_2026-08-11_1", video, stamps)
    assert problems == [f"the files are in the folder of session {dataset}"]
    assert len(check_input_video_pair(dataset, video, stamps)) == 2  # both names

    video, stamps = _input_pair(tmp_path / "a", dataset, day="2026-09-01")
    assert "recorded on 2026-09-01" in check_input_video_pair(dataset, video, stamps)[0]

    video, stamps = _input_pair(tmp_path / "b", dataset, times=[1.0, 2.0])
    assert "unix times" in check_input_video_pair(dataset, video, stamps)[0]

    video, stamps = _input_pair(tmp_path / "c", dataset)
    times = np.load(stamps)
    np.save(stamps, times[::-1])
    assert "go backwards" in check_input_video_pair(dataset, video, stamps)[0]
    # a repeated time (camera glitch) is accepted, as in the pipeline
    times[50] = times[49]
    np.save(stamps, times)
    assert check_input_video_pair(dataset, video, stamps) == []

    assert "missing" in check_input_video_pair(dataset, video, None)[0]

    other_video, _ = _input_pair(tmp_path / "d", dataset)
    assert check_input_video_pair(dataset, other_video, stamps) == [
        "the video and the timestamps are in different folders"
    ]


def test_copy_input_videos(gui_modules, tmp_path):
    utils = gui_modules["utils"]
    dataset = "Xestia_2026-08-21_1"
    video, stamps = _input_pair(tmp_path / "rig", dataset)
    share = tmp_path / "share" / "raw_input_videos"
    files = {
        "input_video_path": {
            "src": str(video.parent),
            "dst": str(share),
            "filename": video.name,
        },
        "input_ts_path": {
            "src": str(stamps.parent),
            "dst": str(share),
            "filename": stamps.name,
        },
    }
    assert utils.copy_input_videos(files) == (True, "")
    assert (share / video.name).read_bytes() == video.read_bytes()
    assert video.exists()  # stays on the rig
    assert not list(share.glob("*.part"))

    assert utils.copy_input_videos(files) == (True, "")  # already there
    (share / video.name).write_bytes(b"other")
    ok, message = utils.copy_input_videos(files)
    assert not ok and "not overwritten" in message
    assert (share / video.name).read_bytes() == b"other"
    assert utils.copy_input_videos({"input_video_path": None}) == (True, "")


def test_input_video_copy_checked_before_sending(gui_modules, tmp_path):
    utils = gui_modules["utils"]
    dataset = "Xestia_2026-08-21_1"
    video, stamps = _input_pair(tmp_path / "rig", dataset)

    def files(share):
        return {
            "input_video_path": {
                "src": str(video.parent),
                "dst": str(share / "raw_input_videos"),
                "filename": video.name,
            },
            "input_ts_path": None,
        }

    # Synology (Z:) not mapped: its folder is missing
    ok, message = utils.check_input_video_copy(files(tmp_path / "unmapped"))
    assert not ok and "not reachable" in message

    share = tmp_path / "share"
    share.mkdir()
    assert utils.check_input_video_copy(files(share)) == (True, "")
    assert not list((share / "raw_input_videos").iterdir())  # probe removed

    # A different file under the same name would block the copy
    (share / "raw_input_videos" / video.name).write_bytes(b"other")
    ok, message = utils.check_input_video_copy(files(share))
    assert not ok and "not overwritten" in message


def test_input_video_dst_optional(gui_modules):
    config = gui_modules["config"].config
    assert config.get_input_video_dst is None
    assert gui_modules["config"].Config.validate()[0]
    config.update("input_video_dst", "/share")
    assert config.get_input_video_dst == "/share"


def test_copy_runs_off_the_qt_thread(gui_modules, monkeypatch):
    # A long copy must not block the window: Qt events keep being processed
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import time

    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication([])
    gui = importlib.import_module("gui")
    window = QWidget()
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(20)

    def slow_copy(seconds):
        time.sleep(seconds)
        return True, ""

    assert gui.Gui._run_in_background(window, "Copying", slow_copy, 0.5) == (True, "")
    timer.stop()
    assert len(ticks) >= 5  # the window kept running during the copy

    def broken():
        raise OSError("share gone")

    with pytest.raises(OSError, match="share gone"):
        gui.Gui._run_in_background(window, "Copying", broken)
    assert app is not None
