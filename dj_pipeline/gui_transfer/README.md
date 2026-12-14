# Transfer GUI (`gui_transfer`)

PyQt5 GUI for capturing experiment metadata on the rig and transferring session files to the pipeline server. Videos remain on the rig; the GUI queues `.pickle`, `.npy`, and related rig outputs.

**Full setup** (server menu export, SSH/`scp`, path layout): [Setup & Usage — GUI dropdown menu and rig setup](../../docs/software/install_dj_pipeline.md#gui-dropdown-menu-and-rig-setup).

## Deployment checklist

Use this order on a **new rig** or when replacing an old `-aux` checkout:

| Step | Where | Action |
|------|-------|--------|
| 1 | Pipeline server | Deploy `FreelyMovingVR4Mice/dj_pipeline` (see main [install guide](../../docs/software/install_dj_pipeline.md)) |
| 2 | Pipeline server | Ensure `/shared` exists and is writable (`SHARED_PATH` in `.env.compose`) |
| 3 | Pipeline server | Refresh dropdown menu: `python run.py fetch` → writes `/shared/gui_menu.npy` |
| 4 | Rig | Copy **`dj_pipeline/gui_transfer/`** folder to the rig (not the old `-aux/vr4mice/gui_transfer` tree) |
| 5 | Rig | `make env` — installs PyQt5, numpy, moviepy |
| 6 | Rig | `cp config/local_config.json.example config/config.json` and edit paths |
| 7 | Rig | Configure SSH key access to the server user (`host@ip`) if not using `localhost` |
| 8 | Rig | `make run_gui` (Linux) or `run_gui.bat` (Windows) |

**Canonical code path:** `FreelyMovingVR4Mice/dj_pipeline/gui_transfer/`  
**Legacy (do not deploy):** `auxPipelines-DataJoint_Mathis/vr4mice/gui_transfer/` (flat layout, March 2023-era)

## Quick setup (Linux / macOS)

1. Copy this folder to the rig computer.
2. Install dependencies:
   ```bash
   make env
   ```
3. Create config (do not commit):
   ```bash
   cp config/local_config.json.example config/config.json
   ```
4. Edit `config/config.json` — key fields:

   | Key | Purpose |
   |-----|---------|
   | `ip` | Pipeline server IP (`localhost` for local testing) |
   | `host` | SSH user on the server (required for remote `scp`; empty for `localhost`) |
   | `remote_dropdown_menu` | Menu file on the server (default `/shared/gui_menu.npy`) |
   | `host_dropdown_menu` | Local copy on the rig (default `./gui_menu.npy`) |
   | `remote_dst` | Upload destination on the server |
   | `gui_output_folder` | Where the GUI writes session metadata locally |
   | `teensy_path`, `processed_path`, … | Rig paths for file transfer (see `config/config.py` example) |
   | `input_video_dst` | Optional: Synology folder for input videos (see [Input videos](#input-videos-3-camera-setup)) |

5. Start the GUI:
   ```bash
   make run_gui
   ```

## Windows rig setup

VR rigs often run Windows 10/11. You do **not** need Docker or Make on the rig — only Python, the `gui_transfer/` folder, and SSH/`scp` to the pipeline server.

### Prerequisites

| Requirement | Notes |
|-------------|--------|
| **Python 3.9+** | Install from [python.org](https://www.python.org/downloads/windows/). Enable **“Add python.exe to PATH”** during setup. |
| **OpenSSH client** | Required for `scp` to the server. Settings → Apps → Optional features → add **OpenSSH Client** (usually pre-installed on Windows 10/11). |
| **SSH key to server** | Passwordless login recommended. See step 4 below. |
| **Pipeline server menu** | Server must run `python run.py fetch` so `/shared/gui_menu.npy` exists (see **Server-side prerequisite**). |

Verify in **Command Prompt** or **PowerShell**:

```bat
python --version
scp
ssh
```

If `python` is not found, use the **Python Launcher**: `py -3 --version` and replace `python` with `py -3` below.

### Step 1 — Copy the GUI folder

Copy the whole folder from the repo to the rig, e.g.:

```
C:\vr4mice\gui_transfer\
```

Minimum contents: `main.py`, `gui.py`, `config/`, `modules/`, `utils/`, `run_gui.bat`, `check_rig_setup.py`, `check_rig_setup.bat`.

You can clone the repo on the rig or copy only `dj_pipeline/gui_transfer/` from a USB stick / shared drive.

### Step 2 — Install Python packages

Open **Command Prompt**, go to the GUI folder, and install dependencies:

```bat
cd C:\vr4mice\gui_transfer
python -m pip install --upgrade pip
python -m pip install PyQt5 numpy "moviepy>=1.0.3"
```

### Step 3 — Create `config\config.json`

Do **not** commit this file (it contains rig-specific paths).

```bat
cd C:\vr4mice\gui_transfer\config
copy local_config.json.example config.json
```

For Windows paths, you can start from the dedicated template:

```bat
copy windows_config.json.example config.json
```

Edit `config\config.json` in Notepad or VS Code. Use forward slashes in paths (`C:/vr4mice/...`) — they work reliably in JSON on Windows.

| Key | Windows example | Purpose |
|-----|-----------------|---------|
| `ip` | `192.168.1.10` | Pipeline server IP (not `localhost` on a real rig) |
| `host` | `vr4mice` | SSH username on the server (**required** when `ip` is remote) |
| `remote_dropdown_menu` | `/shared/gui_menu.npy` | Path **on the Linux server** (inside the pipeline container mount) |
| `host_dropdown_menu` | `C:/vr4mice/gui_transfer/gui_menu.npy` | Local copy updated at GUI startup |
| `remote_dst` | `/data/data` | Upload destination on the server |
| `gui_output_folder` | `C:/vr4mice/gui_output/raw` | Local metadata output |
| `teensy_path` | `C:/vr4mice/raw` | Folder with `.pickle` files |
| `dlc_path`, `camera_path`, … | `C:/vr4mice/dlc_video_raw` | Folders scanned for related session files |
| `processed_path` | `C:/vr4mice/processed_rig` | Where files move after successful submit |
| `input_video_dst` | `Z:/vr4mice` | Optional: Synology folder for input videos (see [Input videos](#input-videos-3-camera-setup)) |

Adjust every path to match your rig’s Teensy / camera / DLC layout.

### Step 4 — SSH access to the server

The GUI uses `scp` at startup (menu file) and on submit (data upload). Test from the rig:

```bat
ssh vr4mice@192.168.1.10
scp vr4mice@192.168.1.10:/shared/gui_menu.npy C:\vr4mice\gui_transfer\gui_menu.npy
```

If `scp` asks for a password every time, set up an SSH key:

```bat
ssh-keygen -t ed25519
type %USERPROFILE%\.ssh\id_ed25519.pub
```

Add the printed public key to `~/.ssh/authorized_keys` on the server (ask your admin).

### Step 5 — Preflight check (recommended)

Before the first real session, run the setup checker from the GUI folder:

```bat
cd C:\vr4mice\gui_transfer
check_rig_setup.bat
```

This verifies Python, PyQt5/moviepy, `scp`, and `config\config.json`. To test menu download from the server (uses `scp -o BatchMode=yes` — requires SSH keys, no password prompt):

```bat
check_rig_setup.bat --test-menu
```

On Linux rigs the same script works: `python check_rig_setup.py [--test-menu]`.

If preflight fails, fix the reported items before starting the GUI.

### Step 6 — Start the GUI

**Option A — double-click**

Double-click `run_gui.bat` in `C:\vr4mice\gui_transfer\`.

**Option B — Command Prompt**

```bat
cd C:\vr4mice\gui_transfer
run_gui.bat
```

**Option C — manual**

```bat
cd C:\vr4mice\gui_transfer
set config_path=default
set config_name=config.json
python main.py
```

If the window closes immediately, run from Command Prompt (not double-click) to see the error, or check `logs/` if present.

### Windows troubleshooting

| Symptom | Fix |
|---------|-----|
| `'python' is not recognized` | Reinstall Python with “Add to PATH”, or use `py -3 main.py` |
| `'scp' is not recognized` | Install **OpenSSH Client** (Windows optional feature) |
| GUI exits on start | Run `check_rig_setup.bat --test-menu`; ensure `python run.py fetch` on server |
| `ModuleNotFoundError: PyQt5` / `moviepy` | Re-run pip install (step 2) in the same Python you use to start the GUI |
| Wrong folders in file picker | Fix paths in `config\config.json` |
| Upload fails at Submit | Check `host`, `ip`, `remote_dst`, and SSH key |

More detail: [install guide — GUI dropdown menu and rig setup](../../docs/software/install_dj_pipeline.md#gui-dropdown-menu-and-rig-setup).

On startup, `config.get_menu_path` copies the server dropdown menu (`gui_menu.npy`) to the rig:
- **`localhost`**: copies `remote_dropdown_menu` → `host_dropdown_menu` locally
- **remote server**: `scp host@ip:remote_dropdown_menu` → `host_dropdown_menu`

If the copy or `scp` fails, the GUI logs a warning and exits. Run `python run.py fetch` on the server first (see **Server-side prerequisite** below).

## Local test (no rig, no SSH)

Linux/macOS only — uses `make` and `/tmp` paths. For headless logic checks without opening the GUI window, use [unit tests](#unit-tests-no-display) below.

This harness runs the full PyQt GUI against **`localhost`**: fake dropdown menu, fake session files, local copy on submit (no `scp`). Use it to try file prefetch, metadata fill, submit, and post-submit move before deploying to a rig.

### Prerequisites

```bash
cd dj_pipeline/gui_transfer
make env    # PyQt5, numpy, moviepy — once per Python env
```

You need a display (local desktop or X11). The GUI will not open in a headless SSH session without `DISPLAY`.

**Config note:** local test uses `test/test_config.json`, **not** `config/config.json`. The default `config/config.json` in the repo may point at machine-specific paths and is meant for other setups.

### One-shot demo

From `gui_transfer/test/`:

```bash
make menu config build_tree
make run_gui
```

| Step | What it does |
|------|----------------|
| `make menu` | Writes `test/menu.npy` (fake mice, tasks, rigs, …) |
| `make config` | Writes `test/test_config.json` (`ip: localhost`, paths under `/tmp/vr4mice_test_gui`) |
| `make build_tree` | Creates fake session files under `/tmp/vr4mice_test_gui/dlc_video_raw/` |
| `make run_gui` | Sets `config_path` to `test/test_config.json` and runs `main.py` |

### Fake data layout

After `make menu config build_tree`:

| Path | Purpose |
|------|---------|
| `/tmp/vr4mice_test_gui/dlc_video_raw/` | Pick session files here (file picker + sibling prefetch) |
| `/tmp/vr4mice_test_gui/remote/` | Upload destination on submit (`shutil.copy`, not scp) |
| `/tmp/vr4mice_test_gui/processed_rig/` | Rig files moved here after successful submit |
| `/tmp/vr4mice_test_gui/raw/` | GUI metadata output (`.npy` / `.json`) |
| `/tmp/vr4mice_test_gui/menu.npy` | Local copy of dropdown menu at startup |

Example session files (empty placeholders — enough to test transfer):

| File |
|------|
| `Testmouse_2023-02-22_2.pickle` |
| `Testmouse_2023-02-22_2_TS.npy` |
| `Imagingsource_Testmouse_2023-02-22_2_DLC.hdf5` |
| `Imagingsource_Testmouse_2023-02-22_2_PROC` |
| `Imagingsource_Testmouse_2023-02-22_2_VIDEO.mp4` |

Names follow the [rig filename contract](#rig-filename-contract) so prefetch and auto-fill behave like on a real rig.

### What to try in the GUI

1. Window opens — dropdowns show **Testmouse**, tasks, rigs from the fake menu.
2. Fill experiment fields (mouse, date, attempt, task, …).
3. In **transfer**, pick `Testmouse_2023-02-22_2.pickle` — siblings in the same folder should auto-fill.
4. **Submit** — files copy to `/tmp/vr4mice_test_gui/remote/`; originals move to `processed_rig/`.

Verify:

```bash
ls /tmp/vr4mice_test_gui/remote/
ls /tmp/vr4mice_test_gui/processed_rig/
ls /tmp/vr4mice_test_gui/raw/
```

### Form cache (`cache.json`)

With `"cache": "default"` in test config, the GUI reads/writes `config/cache.json` between runs.

- **Fresh form:** delete or empty `config/cache.json` before launch.
- **Pre-filled form:** keep an existing `cache.json` (or edit it by hand).

### Preflight and manual launch

Optional check before opening the window:

```bash
cd dj_pipeline/gui_transfer
export config_path="$(pwd)/test/test_config.json"
export config_name="test_config.json"
python check_rig_setup.py --test-menu
```

Same env vars to start manually (equivalent to `make run_gui` from `test/`):

```bash
cd dj_pipeline/gui_transfer
export config_path="$(pwd)/test/test_config.json"
export config_name="test_config.json"
python main.py
```

### Reset fake data

```bash
cd dj_pipeline/gui_transfer/test
make clean
make menu config build_tree
```

### Harness source files

| File | Role |
|------|------|
| `test/Makefile` | Targets above (`menu`, `config`, `build_tree`, `run_gui`, `clean`) |
| `test/create_menu.py` | Generates fake `menu.npy` |
| `test/create_config.py` | Generates `test_config.json` |
| `test/test_config.json` | Example localhost config (regenerated by `make config`) |

### Unit tests (no display)

From the repo root:

```bash
cd tests && python -m pytest unit/test_gui_transfer.py -v --confcutdir=unit
```

Or from `gui_transfer/`: `make test`. These cover helpers and file ops only — not the PyQt window.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| GUI exits immediately on start | Menu file missing or `scp` failed | Run `python run.py fetch` on server; check `remote_dropdown_menu` path and SSH |
| `ModuleNotFoundError: moviepy` | Dependencies not installed | Run `make env` |
| `Config not found` | Missing `config/config.json` | Copy from `config/local_config.json.example` |
| Empty dropdowns | Stale or empty `gui_menu.npy` | Re-run `python run.py fetch` on server |
| Wrong pipeline / old GUI behaviour | Deployed legacy `-aux` checkout | Replace with this folder from `FreelyMovingVR4Mice` |
| Windows: `'scp' is not recognized` | OpenSSH Client not installed | Windows Settings → Optional features → OpenSSH Client |
| Windows: GUI closes instantly | Menu/`scp`/config error | Run `python main.py` from cmd to see the message |
| Auto-fill / prefetch does not find files | Filename does not match [rig filename contract](#rig-filename-contract) | Rename files or update code (see contract section) |
| Local test: GUI exits or empty paths | Used `config/config.json` instead of test harness | Run from `test/` with `make run_gui`, or set `config_path` to `test/test_config.json` |

## Rig filename contract

The rig GUI and the pipeline **`populate_rig`** logic share the same implicit naming rules. Auto-discovery (pick one file → find siblings), mouse/date/attempt sync, and server ingest all depend on this contract.

Patterns are defined in code (not in `config.json`). If rig output naming changes, update GUI and pipeline **in the same PR**.

### Dataset stem (session ID)

Every session file should embed:

```text
{mouse_name}_{YYYY-MM-DD}_{attempt}
```

Example stem: `Testmouse_2023-02-22_2`

Parsed by `utils/session_files.py` (`SESSION_RE`). Also used for GUI output files (`{stem}.npy`, `{stem}.json`) and the pipeline `dataset` field.

**Limitation:** mouse names must not contain underscores — the regex takes the first `_`-delimited segment as the mouse name.

### Expected files per session

With camera prefix from `IMG_SRC` (default `Imagingsource`), a full session typically looks like:

| Role | Example filename | GUI key |
|------|------------------|---------|
| Teensy / state | `Testmouse_2023-02-22_2.pickle` | `teensy_path` |
| GUI metadata (generated on submit) | `Testmouse_2023-02-22_2.npy` | `gui_output` |
| Camera timestamps | `Imagingsource_Testmouse_2023-02-22_2_TS.npy` | `camera_path` |
| DLC output | `Imagingsource_Testmouse_2023-02-22_2_DLC.hdf5` | `dlc_path` |
| Processed kinematics | `Imagingsource_Testmouse_2023-02-22_2_PROC` | `proc_path` |
| Video (metadata only; stays on rig) | `Imagingsource_Testmouse_2023-02-22_2_VIDEO.avi` | `video_path` |
| Input video, camera 2 (to the Synology) | `vr4mice_Testmouse_2023-02-22_2_VIDEO2.avi` | `input_video_path` |
| Input video timestamps (to the Synology) | `TS_vr4mice_Testmouse_2023-02-22_2_CAMERA2.npy` | `input_ts_path` |

In 3-camera sessions (`<dataset>/run_XXXX/` folders), camera 3 is the DLC top view (`VIDEO3`, `TS_..._CAMERA3.npy` → `video_path` / `camera_path`), camera 2 films the input screen, and camera 1 (back camera) is not transferred.

The server-side mirror is `vr4mice/actions/populate_rig.py` → `get_files_paths()`.

### Multi-camera rigs

Some rigs run more than one camera at once (currently 3). Each camera's timestamp/video file
carries its camera index as a suffix directly after the keyword, with no underscore in between:

| Role | Example filename | GUI key |
|------|------------------|---------|
| Camera timestamps (camera 3) | `TS_vr4mice_Testmouse_2023-02-22_2_CAMERA3.npy` | `camera_path` |
| Video (camera 3) | `vr4mice_Testmouse_2023-02-22_2_VIDEO3.avi` | `video_path` |

`camera_number_from_filename()` in `utils/session_files.py` extracts that index (`CAMERA\d+` /
`VIDEO\d+`, case-insensitive). `find_related_files()` uses it so autofill stays consistent
across a single camera's files:

- Pick a numbered `camera_path`/`video_path` file by hand → the sibling of the *other* role is
  constrained to the same camera number, instead of grabbing whichever camera sorts first.
- Pick a file with no camera number of its own (DLC, PROC, teensy) → which camera to autofill is
  ambiguous, so it defaults to `DEFAULT_CAMERA_NUMBER` (currently `3`) rather than camera 1.
- Single-camera rigs (no `CAMERA`/`VIDEO` suffix anywhere) are unaffected — this logic only
  kicks in once more than one camera number is present for a session.

### How the GUI classifies files

1. **Validation** — `modules/transfer.py` → `_set_path_format()` (glob patterns for the file picker).
2. **Type tag** — `get_type()` scans for keywords: `VIDEO`, `TS`, `DLC`, `PROC`; otherwise `teensy_path`.
3. **Sibling search** — `find_related_files()` lists configured rig folders, keeps files whose
   stem matches the selected session, and (see *Multi-camera rigs* above) disambiguates by
   camera number when more than one camera's files are present.

### If formats change

| Change | What breaks | Manual workaround |
|--------|-------------|-------------------|
| New suffix (e.g. `_TIMESTAMPS` instead of `_TS`) | Validation + prefetch + populate | Use file buttons to attach each file by hand |
| Different date format | Stem parsing, auto-fill | Enter mouse/date/attempt manually |
| New file category | Not shown in transfer section | Requires new GUI key + populate path |
| Mouse names with `_` | Wrong stem split | Avoid underscores in mouse names or update regex |
| Rig's default camera count/index changes | Ambiguous DLC/PROC/teensy pick defaults to the wrong camera | Update `DEFAULT_CAMERA_NUMBER` in `utils/session_files.py`, or select camera/video files by hand |

### Code to update (checklist)

When changing rig naming, edit **together**:

| File | What to change |
|------|----------------|
| `gui_transfer/utils/session_files.py` | `SESSION_RE`, `CAMERA_NUMBER_RE`, `DEFAULT_CAMERA_NUMBER`, validation helpers |
| `gui_transfer/modules/transfer.py` | `_set_path_format()`, `get_type()`, transfer keys |
| `vr4mice/actions/populate_rig.py` | `get_files_paths()` |
| `tests/unit/test_gui_transfer.py` | Golden filename examples |
| This README + [install guide](../../docs/software/install_dj_pipeline.md#rig-filename-contract) | Examples and troubleshooting |

Run tests after changes:

```bash
cd tests && python -m pytest unit/test_gui_transfer.py -v --confcutdir=unit
```

## Input videos (3-camera setup)

With `input_video_dst` set in `config.json`, the transfer section has two more slots, **input video** (`*_VIDEO2.avi`) and **input timestamps** (`TS_*_CAMERA2.npy`). They fill in like the other files when you pick a file of the session's `run_XXXX/` folder.

They are not sent to the pipeline server with `scp`: after the server transfer succeeds, the GUI copies them to `<input_video_dst>/raw_input_videos/`. That folder is where the pipeline's `InputVideo` table reads them (`input_video_dst` is the Synology folder mounted as `SCREEN_RECORDINGS_PATH` on the server). The files stay on the rig.

Before anything is sent, Submit checks the pair against the session:

- both files are present, named `<prefix>_<dataset>_VIDEO2.avi` and `TS_<prefix>_<dataset>_CAMERA2.npy` with the session's dataset, and sit in the same folder;
- that folder is not another session's (catches files named after the wrong attempt);
- the timestamps are unix times from the session's day and increasing.

A failed check blocks the submit and lists the problems. If no input video is selected, the GUI asks whether to submit without it.

On the Synology, a file is copied to `<name>.part` and renamed when complete. An existing file is never overwritten: the same size counts as already copied, a different size stops with an error. The pipeline runs the remaining checks: frame count against the timestamps, the sync square against the photodiode, and coverage of the game. Failures go to `FailedSession` and `VideoFileIssue`.

`python check_rig_setup.py` reports whether `input_video_dst` is reachable. Older input videos are copied with `dj_pipeline/backup/transfer_input_videos.py`.

## GUI modules

The GUI has three modules (more can be added by subclassing the template in `modules/`):

1. **Mouse information** — subject metadata from dropdowns
2. **Experimental sessions** — session / rig / task fields
3. **Data transfer** — queue rig files for upload (blocks video paths)

![Screenshot](https://user-images.githubusercontent.com/43879378/234045182-c1e69d48-b6a2-4f76-b7f5-938bc3de840b.png)

Each module defines label/value dictionaries that drive PyQt widgets. On submit, values are written to a cache JSON and included in transfer metadata. See module classes under `modules/` and the template in `modules/template.py`.

## Server-side prerequisite

The pipeline server must export the menu file before dropdowns work on the rig:

```bash
python run.py fetch   # writes /shared/gui_menu.npy in the client container
```

This runs automatically at the end of local `cron_scenario.py` runs. AWS cron runs do not refresh the menu.
