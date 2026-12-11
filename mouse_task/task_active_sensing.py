"""
This module contains the `ActiveSensingTask` class for Augmented Reality Visual discrimination tasks.
It uses DLClive for position tracking and Unity for visual flow. This class is designed to be integrated
with the teensyexp module, inheriting from `UnityTask` and `GuiTask` classes for dynamic task loading via GUI.

Note: Ensure the model path is defined in the local `task_config.json` file.
"""

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

import pathlib
import numpy as np
import time

from mouse_task.helpers import CONFIG_DIR, _load_yaml, load_task_config, process_config

from teensyexp.tasks_abc.unity_task import UnityTask
from teensyexp.tasks_abc.dlc_deque_socket import DLCClient
from teensyexp.teensy import Teensy
from mouse_task.kfilter import OneEuroFilter
from mouse_task.live_dv import LiveDVModel, proba_target

from typing import List, Optional

# Machine-specific config holding the absolute Unity build path.
_DEFAULT_CONFIG_FILE = pathlib.Path(__file__).parent / "task_config.json"

# Marks a param not explicitly passed, so it is resolved from task_config.
_UNSET = object()

# Closed-loop probe params added after the original parameter set: when the task
# is built without task_config and they are not passed, take them from
# configs/common.yaml (probes off).
_PROBE_KEYS = (
    "probe_prob",
    "probe_types",
    "probe_thresholds_switch",
    "probe_thresholds_unveil",
    "probe_hold_s",
    "probe_unveil_below_aperture",
    "dv_model_path",
)

# Relative dv_model_path values are resolved from the mouse_task package.
_PACKAGE_DIR = pathlib.Path(__file__).parent


class ActiveSensingTask(UnityTask):
    """
    Active Sensing Task Class

    This class represents a visual discrimination task for mice using augmented reality.
    It inherits from UnityTask and GuiTask from the `teensyexp` module.

    Attributes:
        teensy: Teensy object, instance of teensy class that controls the teensy microcontroller.
        monitor: Not used.
        write_video: Boolean, default is `False`. If `True`, video output will be recorded.
        fps: Float, frames per second for recorded video (default is `60.0`, **currently not used**).
        session_label: List, contains the name of the task type (This will change depending on which training task is imported`).
        epochs: List, contains the number of epochs (or trials) (default is `[250]`).
        epoch_labels: List, contains epoch labels or names of the blocks, Single teardrop is default and highlights that only one tear drop is shown to the animal.
        config_file_path: Path object, path to the configuration **.json** file (see `helpers.py` for more information).
        reward_size: Integer, This specifies how may ms the water valve should be open for. This should be adjusted such that the reward given is approximately **3µL** (default is `100`).
        cropped_image: List, contains the dimensions of the cropped image (default is `[0, 530, 0, 510]` - [left, right, top, bottom]).
        unity_arena_size: List, contains the dimensions of the Unity arena (default is `[-9, 9, -10, -2]` - [left, right, top, bottom]).
        r_report_box: List, contains the dimensions of the right report box (default is `[5, 10, -4, -2]` - [left, right, top, bottom]).
        l_report_box: List, contains the dimensions of the left report box (default is `[-10, -5, -4, -2]` - [left, right, top, bottom]).
        start_box: List, contains the dimensions of the start box and its angle (default is `[-4, 4, -7, -3, 80]` - [left, right, top, bottom]).
        rotate_camera: Integer, rotation angle of the camera (default is `90`). This needs to be adjusted to your rig and then not changed.
        prop_obj_on_Left: Float, probability of the OOI being on the left side (default is `0.5`). This parameter is used if the block length is set to 1, if the block length is > 1 then prob block coherence is used.
        prob_block_coherence: Float, this is the probability that the OOI will appear on the same side as the block. ie if the block was a left block and the prob_block_coherence was 1 then it would appear on the left (default is 0.5). This parameter is only used if the block length is greater that 1.
        mouse_report_delay: Float, mouse report delay default is `0`.
        slit_size: List, this is a list of numbers [min_slit_size, max_slit_size, number_of_slit_sizes] ie. [10,20,5] would give a range of 5 slit sizes with 10 being the minimum and 20 being the max. If you want to pass a custom number on multiple slit sizes you can pass this in as a list of numbers ie [12,8,6,5,3] as long as the len of that list if > 3
        slit_depth: Float, this parameter controls the depth or thickness of the walls (default = 0.2). 
        target_selection: Integer, this parameter selects what object for the OOI (`0.` = white cube, `1.` = black cube, `2.` = teardrop grey, `3.` = pacman grey, `4.` = teardrop black, `5.` = pacman black, `6.` = teardrop white, `7.` = pacman white,`8.`= zebra teardrop, `9.`= zebra ball, `10.`=white ball, `11.`=light gray zebra teardrop, `12.` = dark gray zebra teardrop )
        distractor_selection: Integer, this parameter selects what object for the distractor (`0.` = white cube, `1.` = black cube, `2.` = teardrop grey, `3.` = pacman grey, `4.` = teardrop black, `5.` = pacman black, `6.` = teardrop white, `7.` = pacman white,`8.`= zebra teardrop, `9.`= zebra ball, `10.`=white ball, `11.`=light gray zebra teardrop, `12.` = dark gray zebra teardrop )
        occlusion_type: Integer, allows the user to select the type of occlusion that they want to use. (`0` = no occlusion, `1` = slit occlusion, `2` = central wall), default is no occlusion.
        camera_type: Integer, allows the user to select between on (Camera_type = `0`) and off axis camera (Camera_type = `1`) modes.
        target_spread: Float, specifies the distance between the targets.
        target_rotation: Float, altering this parameter causes the tips of the targets to be rotated inward making them easier for the animal to see.
        target_size: Integer, specifies the size of the targets i recommend using size `1` for the teardrop and double teardrop.
        target_height: Float, specifies the height at which the targets are spawned.
        block_length: Float, specifies how many rewards the mouse has to get correct before the OOI switches sides. To enforce this make sure that you have the prop_object_on left parameter set to `1.0`. If prob_object_on_left is set to `.5` then this block length parameter has no effect as there is a 50% chance of the object appearing on the each side.
        start_box_delay: Float, specifies the time that the animal needs to spend in the start box under the velocity threshold.
        velocity_threshold: Float, the animal must be below this value in the start box for a trial to be initiated.
        distractor: Integer, specifies whether the distractor is present or not. (`0` = no distractor, `1` = distractor)
        grey_screen_active: Integer, specifies whether to show the grey ITI screen or not (`0` = no grey screen, `1` = grey screen)
        target_distance: Integer, specifies the distance of the targets in y.
        use_dlc: Bool, specifies whether to use the dlc socket or not, this is mainly used for debugging, it should be set to true for the task to run.
        probe_prob: Float, probability that a trial is a closed-loop probe trial (default `0.0` = no probes). The live decision variable (DV) is computed every step from trial onset to report (see `mouse_task/live_dv.py`): the model predicts P(left choice), converted to P(target) = probability of choosing the current target side. On a probe trial the probe fires once when P(target) >= the trial's threshold. If the threshold is never reached the trial stays a normal trial.
        probe_types: List of str, probe manipulations drawn uniformly per probe trial: `"switch"` = swap target/distractor sides (the rewarded side follows the target), `"unveil"` = remove the occluder walls.
        probe_thresholds_switch: List of float, P(target) thresholds for switch probes.
        probe_thresholds_unveil: List of float, P(target) thresholds for unveil probes. Each probe trial draws one (type, threshold) condition uniformly among all of them (types in `probe_types`).
        probe_unveil_below_aperture: Float, unveil probes are only drawn on trials whose slit size is below this value (an unveil at a wide aperture brings little information); on the other trials a probe trial draws among the remaining conditions (e.g. switch only).
        probe_hold_s: Float, P(target) must stay >= the threshold (and not behind the start box) for this long, in seconds, before the probe fires, so single-sample spikes do not trigger it (`0` = fire on the first sample above threshold).
        dv_model_path: Str, path to the `.npz` DV model written by `dj_pipeline/vr4mice/live_dv/train.py` (default `models/live_dv.npz`; relative paths are from the `mouse_task` folder). Loaded only when `probe_prob > 0`.
    """

    def __init__(
        self,
        teensy: Teensy,
        task_config: Optional[str] = None,
        config_file_path: pathlib.Path = _DEFAULT_CONFIG_FILE,
        session_label: List[str] = _UNSET,
        monitor: Optional[bool] = _UNSET,
        write_video: bool = _UNSET,
        fps: float = _UNSET,
        epochs: int = _UNSET,
        epoch_labels: List[str] = _UNSET,
        reward_size: int = _UNSET,
        cropped_image: List[int] = _UNSET,
        unity_arena_size: List[int] = _UNSET,
        r_report_box: List[int] = _UNSET,
        l_report_box: List[int] = _UNSET,
        start_box: List[int] = _UNSET,
        rotate_camera: float = _UNSET,
        prob_obj_on_left: float = _UNSET,
        prob_block_coherence: float = _UNSET,
        mouse_report_delay: float = _UNSET,
        slit_size: List[int] = _UNSET,
        slit_depth: float = _UNSET,
        target_selection: float = _UNSET,
        distractor_selection: float = _UNSET,
        occlusion_type: float = _UNSET,
        camera_type: float = _UNSET,
        target_spread: float = _UNSET,
        target_rotation: float = _UNSET,
        target_size: float = _UNSET,
        target_height: float = _UNSET,
        block_length: float = _UNSET,
        start_box_delay: float = _UNSET,
        velocity_threshold: float = _UNSET,
        distractor: float = _UNSET,
        grey_screen_active: float = _UNSET,
        target_distance: float = _UNSET,
        use_dlc: bool = _UNSET,
        probe_prob: float = _UNSET,
        probe_types: List[str] = _UNSET,
        probe_thresholds_switch: List[float] = _UNSET,
        probe_thresholds_unveil: List[float] = _UNSET,
        probe_hold_s: float = _UNSET,
        probe_unveil_below_aperture: float = _UNSET,
        dv_model_path: str = _UNSET,
    ):

        # Resolve params: explicit args win, else fall back to task_config.
        _explicit = {k: v for k, v in locals().items() if v is not _UNSET}
        if task_config is not None:
            merged = load_task_config(task_config)
            merged.update({k: v for k, v in _explicit.items() if k in merged})
        else:
            merged = _explicit
        if any(k not in merged for k in _PROBE_KEYS):
            common = _load_yaml(CONFIG_DIR / "common.yaml")
            for k in _PROBE_KEYS:
                merged.setdefault(k, common[k])
        _missing = [k for k, v in locals().items() if v is _UNSET and k not in merged]
        if _missing:
            raise ValueError(
                "Missing task parameters (pass them explicitly or via task_config): "
                + ", ".join(sorted(_missing))
            )
        session_label = merged["session_label"]
        monitor = merged["monitor"]
        write_video = merged["write_video"]
        fps = merged["fps"]
        epochs = merged["epochs"]
        epoch_labels = merged["epoch_labels"]
        reward_size = merged["reward_size"]
        cropped_image = merged["cropped_image"]
        unity_arena_size = merged["unity_arena_size"]
        r_report_box = merged["r_report_box"]
        l_report_box = merged["l_report_box"]
        start_box = merged["start_box"]
        rotate_camera = merged["rotate_camera"]
        prob_obj_on_left = merged["prob_obj_on_left"]
        prob_block_coherence = merged["prob_block_coherence"]
        mouse_report_delay = merged["mouse_report_delay"]
        slit_size = merged["slit_size"]
        slit_depth = merged["slit_depth"]
        target_selection = merged["target_selection"]
        distractor_selection = merged["distractor_selection"]
        occlusion_type = merged["occlusion_type"]
        camera_type = merged["camera_type"]
        target_spread = merged["target_spread"]
        target_rotation = merged["target_rotation"]
        target_size = merged["target_size"]
        target_height = merged["target_height"]
        block_length = merged["block_length"]
        start_box_delay = merged["start_box_delay"]
        velocity_threshold = merged["velocity_threshold"]
        distractor = merged["distractor"]
        grey_screen_active = merged["grey_screen_active"]
        target_distance = merged["target_distance"]
        use_dlc = merged["use_dlc"]
        probe_prob = merged["probe_prob"]
        probe_types = merged["probe_types"]
        probe_thresholds = {
            "switch": merged["probe_thresholds_switch"],
            "unveil": merged["probe_thresholds_unveil"],
        }
        probe_hold_s = merged["probe_hold_s"]
        probe_unveil_below_aperture = merged["probe_unveil_below_aperture"]
        dv_model_path = merged["dv_model_path"]

        # Initialized in init_DLC_live()
        self.t_count = None
        self.filt = None
        self.params = None
        if use_dlc == True:
            self.address = ("localhost", 6000)
            self.dlcClient = DLCClient(address=self.address)
        self.t_count = 0
        self.degrees = 0
        self.correct = 0
        self.session_label = session_label
        self.grey_screen_active = grey_screen_active

        config_dict = process_config(config_file_path)

        if config_dict is None:
            # Fail fast so callers can surface the configuration issue to the user.
            raise FileNotFoundError(
                f"Missing/invalid 'ar_env_unity_absolute_path' in {config_file_path}"
            )

        env_path = config_dict["ar_env_unity_absolute_path"]

        super().__init__(
            teensy=teensy,
            env=env_path,
            monitor=monitor,
            write_video=write_video,
            fps=fps,
            epochs=epochs,
            epoch_trials=True,
        )

        # Game parameters
        self.cropped_image = cropped_image
        self.unity_arena_size = unity_arena_size
        self.rotate_camera = rotate_camera
        self.r_report_box = r_report_box
        self.l_report_box = l_report_box
        self.start_box = start_box

        self.start_box_delay = start_box_delay
        self.velocity_threshold = velocity_threshold

        self.previous = np.array([9, -5, 0, 0,], dtype=np.float16,).reshape(1, -1)

        # Game trial parameters
        # add to class and enforce list structure
        self.reward_size = self.as_list(reward_size)
        self.slit_size = slit_size
        slit_sizes_list = self.as_list(slit_size)
        self.slit_sizes = self.get_slit_sizes(slit_sizes_list)

        self.slit_depth = self.as_list(slit_depth)
        self.slit_depth_param = slit_depth
        self.epoch_labels = self.as_list(epoch_labels)
        self.target_spread = self.as_list(target_spread)
        self.target_spread_param = target_spread
        self.target_height = self.as_list(target_height)
        self.target_height_param = target_height
        self.mouse_report_delay = self.as_list(mouse_report_delay)
        self.target_rotation = self.as_list(target_rotation)
        self.target_rotation_param = target_rotation
        self.mouse_report_delay_param = mouse_report_delay

        self.prob_obj_on_left = prob_obj_on_left
        self.prob_block_coherence = prob_block_coherence

        self.block_Left = np.random.choice([0.0, 1.0], p=[0.5, 0.5])

        if self.block_Left == 0.0:
            print("Right block")
            self.object_on_left = np.random.choice(
                [0.0, 1.0], p=[self.prob_block_coherence, 1 - self.prob_block_coherence]
            )

        else:
            print("Left block")
            self.object_on_left = np.random.choice(
                [0.0, 1.0], p=[1 - self.prob_block_coherence, self.prob_block_coherence]
            )

        self.block_length = block_length
        self.distractor = distractor
        self.target_size = target_size
        self.target_selection = self.as_list(target_selection)
        self.target_selection_param = target_selection
        self.distractor_selection = self.as_list(distractor_selection)
        self.distractor_selection_param = distractor_selection
        self.occlusion_type = self.as_list(occlusion_type)
        self.occlusion_type_param = occlusion_type
        self.camera_type = camera_type
        self.target_distance = self.as_list(target_distance)
        self.target_distance_param = target_distance
        self.use_dlc = use_dlc
        self.epoch_param = epochs

        self.n_rewards = 0

        # Create empty vectors to keep track of game parameters per trial
        self.trial_epoch_labels = []
        self.trial_reward_size = []
        self.trial_prob_obj_on_left = []
        self.trial_slit_size = []
        self.trial_slit_depth = []
        self.trial_target_spread = []
        self.trial_target_height = []
        self.trial_target_selection = []
        self.trial_distractor_selection = []
        self.trial_occlusion_type = []
        self.trial_target_distance = []
        self.trial_target_rotation = []

        self.dlc_read_time = []
        self.dlc_x = []
        self.dlc_y = []
        self.dlc_heading = []
        self.dlc_time_step = []
        self.trial_mouse_report_delay = []

        # Closed-loop probe trials driven by the live decision variable (DV)
        self._init_probes(
            probe_prob,
            probe_types,
            probe_thresholds,
            dv_model_path,
            probe_hold_s,
            probe_unveil_below_aperture,
        )

    def stop(self):
        """Stop the task: parent's teardown, plus closing the DLC socket client if one was opened."""
        super().stop()
        dlc_client = getattr(self, "dlcClient", None)
        if dlc_client is not None:
            dlc_client.close()

    # Unity probe codes (``probe_event`` channel parameter, ``state[13]``)
    PROBE_CODES = {"switch": 1, "unveil": 2}

    def _init_probes(
        self,
        probe_prob,
        probe_types,
        probe_thresholds,
        dv_model_path,
        probe_hold_s,
        probe_unveil_below_aperture,
    ):
        """Validate probe parameters, load the DV model and create the logs."""
        probe_prob = float(probe_prob)
        if not 0.0 <= probe_prob <= 1.0:
            raise ValueError(f"probe_prob must be in [0, 1], got {probe_prob}")
        probe_hold_s = float(probe_hold_s)
        if not probe_hold_s >= 0.0:
            raise ValueError(f"probe_hold_s must be >= 0, got {probe_hold_s}")
        self.probe_hold_s = probe_hold_s
        self.probe_unveil_below_aperture = float(probe_unveil_below_aperture)
        probe_types = [str(p) for p in self.as_list(probe_types)]
        unknown = [p for p in probe_types if p not in self.PROBE_CODES]
        if unknown:
            raise ValueError(
                f"Unknown probe_types {unknown}; valid: {list(self.PROBE_CODES)}"
            )
        probe_thresholds = self._parse_probe_thresholds(probe_thresholds, probe_types)
        # thresholds for types not in probe_types are ignored
        conditions = [
            (t, thr) for t in probe_types for thr in probe_thresholds.get(t, [])
        ]
        if probe_prob > 0 and not conditions:
            raise ValueError(
                "probe_prob > 0 needs probe_types and probe_thresholds_<type>"
            )

        self.probe_prob = probe_prob
        self.probe_types = probe_types
        self.probe_thresholds = probe_thresholds  # {type: [thresholds]}
        self.probe_conditions = conditions  # (type, threshold), drawn uniformly
        self.dv_model_path = str(dv_model_path or "")
        self.dv_model = None
        if probe_prob > 0:
            if not self.dv_model_path:
                raise ValueError(
                    "probe_prob > 0 requires dv_model_path (DV model .npz)"
                )
            path = pathlib.Path(self.dv_model_path)
            if not path.is_absolute():
                path = _PACKAGE_DIR / path
            if not path.is_file():
                raise FileNotFoundError(
                    f"DV model not found: {path}. Train it with "
                    "dj_pipeline/vr4mice/live_dv/train.py and copy /shared/live_dv/live_dv.npz "
                    "from the pipeline server to this path."
                )
            self.dv_model = LiveDVModel.load(path)
            self.dv_model_path = str(path)

        # Current-trial probe state
        self._probe_armed = False
        self._probe_type = ""
        self._probe_threshold = np.nan
        self._probe_fired = False
        self._probe_above_since = None  # time P(target) went above threshold
        self._probe_nonce = 0  # makes every fired probe_event value unique

        # Per-trial logs (appended in set_channel, updated when a probe fires)
        self.trial_object_on_left = []  # target side at trial onset
        self.trial_is_probe = []
        self.trial_probe_type = []
        self.trial_probe_threshold = []
        self.trial_probe_fired = []
        self.trial_probe_fired_step = []
        self.trial_probe_fired_time = []
        self.trial_probe_fired_proba = []
        self.trial_probe_fired_x = []
        self.trial_probe_fired_z = []
        # Per-step P(left) (one entry per get_action call, i.e. aligned with
        # `step`); P(target) = P(left) if trial_object_on_left else 1 - P(left)
        self.dv_proba_left = []

    @staticmethod
    def _parse_probe_thresholds(probe_thresholds, probe_types):
        """``{type: [thresholds]}`` for the types in ``probe_types``.

        Args:
            probe_thresholds: ``{type: list}`` (``probe_thresholds_<type>``
                parameters) or one list used for every type.
        """
        if not isinstance(probe_thresholds, dict):
            probe_thresholds = {t: probe_thresholds for t in probe_types}
        parsed = {
            t: [float(v) for v in np.atleast_1d(probe_thresholds.get(t, []))]
            for t in probe_types
        }
        for t, values in parsed.items():
            if any(not 0.5 < v < 1.0 for v in values):
                raise ValueError(
                    f"probe_thresholds_{t} are P(target) values and must be in "
                    f"(0.5, 1), got {values}"
                )
        return parsed

    def _conditions_at(self, slit_size):
        """Probe conditions allowed on a trial with this slit size: no unveil at
        or above ``probe_unveil_below_aperture``."""
        if slit_size is None:
            return list(self.probe_conditions)
        return [
            (t, thr)
            for t, thr in self.probe_conditions
            if t != "unveil" or float(slit_size) < self.probe_unveil_below_aperture
        ]

    def _draw_probe(self, slit_size=None):
        """Per-trial probe draw; called from set_channel at every trial start,
        once the trial's slit size is drawn. A probe trial draws one condition
        uniformly among those allowed at ``slit_size`` (``_conditions_at``)."""
        conditions = self._conditions_at(slit_size)
        self._probe_armed = bool(np.random.rand() < self.probe_prob) and bool(
            conditions
        )
        if self._probe_armed:
            probe_type, threshold = conditions[np.random.randint(len(conditions))]
            self._probe_type = str(probe_type)
            self._probe_threshold = float(threshold)
        else:
            self._probe_type = ""
            self._probe_threshold = np.nan
        self._probe_fired = False
        self._probe_above_since = None
        if self.dv_model is not None:
            self.dv_model.reset()
        # Clear any probe from the previous trial before Unity starts the episode.
        self.channel.set_float_parameter("probe_event", 0.0)

        self.trial_object_on_left.append(float(self.object_on_left))
        self.trial_is_probe.append(self._probe_armed)
        self.trial_probe_type.append(self._probe_type)
        self.trial_probe_threshold.append(self._probe_threshold)
        self.trial_probe_fired.append(False)
        self.trial_probe_fired_step.append(-1)
        self.trial_probe_fired_time.append(np.nan)
        self.trial_probe_fired_proba.append(np.nan)
        self.trial_probe_fired_x.append(np.nan)
        self.trial_probe_fired_z.append(np.nan)

    def _update_dv(self, pose):
        """Compute the live DV on the current pose and fire the probe if due.

        Args:
            pose: The action sent to Unity this step, ``[x, z, heading_deg, ...]``
                in unity coordinates. Unity sets the agent to exactly this pose
                and echoes it in ``state[0:3]``, the signal the offline training
                DataFrame is built from.

        The DV is evaluated and logged from trial onset to report (``state[4]``
        ITI flag == 0), including while the mouse is still in the start box;
        the probe cannot fire behind the start box (``_not_behind_start_box``)
        and fires once P(target) has stayed >= threshold for ``probe_hold_s``.
        """
        p_left = np.nan
        pose = np.asarray(pose, dtype=float).reshape(-1)
        if (
            self.dv_model is not None
            and self.state is not None
            and len(self.state) > 4
            and self.state[4] == 0
        ):
            p_left = self.dv_model.update(self.cur_time, pose[0], pose[1], pose[2])
        self.dv_proba_left.append(p_left)

        if self._probe_armed and not self._probe_fired:
            above = (
                np.isfinite(p_left)
                and self._not_behind_start_box(pose[1])
                and proba_target(p_left, self.object_on_left) >= self._probe_threshold
            )
            if not above:
                self._probe_above_since = None
            else:
                if self._probe_above_since is None:
                    self._probe_above_since = self.cur_time
                held = self.cur_time - self._probe_above_since
                if held >= self.probe_hold_s - 1e-9:  # float tolerance
                    p_target = proba_target(p_left, self.object_on_left)
                    self._fire_probe(p_target, pose)
        return p_left

    def _not_behind_start_box(self, z_unity):
        """False while the mouse is behind the start box (further from the screen).

        Probes can fire anywhere from the start box onwards (inside it
        included), but not behind it, where wandering trials would trigger.
        ``start_box`` z bounds are unity coordinates; the screen side is the
        larger z (report boxes at z -4..-2), so the back edge is
        ``min(start_box[2], start_box[3])`` (-9 by default, i.e. physical
        y = -20.25).
        """
        back = min(float(self.start_box[2]), float(self.start_box[3]))
        return float(z_unity) >= back

    def _fire_probe(self, p_target, pose):
        """Send the probe to Unity (applied on the next env.step) and log it."""
        code = self.PROBE_CODES[self._probe_type]
        self._probe_nonce += 1
        # Unity applies a value once (code = value % 10), see Mouse_move.CheckProbeEvent
        self.channel.set_float_parameter(
            "probe_event", float(code + 10 * self._probe_nonce)
        )
        self._probe_fired = True
        self.trial_probe_fired[-1] = True
        self.trial_probe_fired_step[-1] = self.step
        self.trial_probe_fired_time[-1] = self.cur_time
        self.trial_probe_fired_proba[-1] = p_target
        self.trial_probe_fired_x[-1] = float(pose[0])
        self.trial_probe_fired_z[-1] = float(pose[1])
        print(
            f"___ Probe '{self._probe_type}' fired: P(target)={p_target:.2f} "
            f"(threshold {self._probe_threshold}) ___"
        )

    def _get_dlc_on_frame(self):
        """
        Runs DLC on every frame.

        It is used in ``get_action()``, called by teensyexp's module Agent.
        This is run on every frame after the dlc processor is initialized.
        """

        # run DLC on every frame to be given as input to the agent
        this_read = self.dlcClient.read()

        if this_read != None:
            self.params = np.array(this_read["vals"][1:])
            if self.t_count == 0:
                self.filt = OneEuroFilter(
                    t0=self.t_count,
                    x0=np.array(self.params),
                    beta=0.01,
                    min_cutoff=0.01,
                )
            else:
                self.params = self.filt(self.t_count, np.array(self.params))
            self.t_count = self.t_count + 1
            x = self.params[0]
            z = self.params[1]
            head_angle = self.params[2]
            photodiode_intensity = np.array(this_read["vals"])[-1]
            self.dlc_x.append(x)
            self.dlc_y.append(z)
            self.dlc_heading.append(head_angle)
            self.dlc_read_time.append(this_read["time"])

            # interp mouse pixel space into arena space
            x = np.interp(
                x,
                [self.cropped_image[0], self.cropped_image[1]],
                [self.unity_arena_size[0], self.unity_arena_size[1]],
            )
            z = np.interp(
                z,
                [self.cropped_image[2], self.cropped_image[3]],
                [self.unity_arena_size[2], self.unity_arena_size[3]],
            )
            self.degrees = (head_angle - (self.rotate_camera)) % 360
            output = np.array([x, z, self.degrees, photodiode_intensity])
            self.previous = output
        else:
            time.sleep(0)
            output = self.previous
        return output.reshape((1, -1))

    def set_channel(self):
        """
        Send parameters to unity when the game is reset i.e. at the beginning of each trial

        Method inherited from task parent class interface.

        Note: can use this function to save data to the .pickle file and send parameters to unity
        """

        if self.block_length == 1:
            self.random_target_location()
        if self.block_length > 1:
            self.block_sampler()

        this_prob_obj_left = self.prob_obj_on_left
        this_slit_size = np.random.choice(self.slit_sizes)
        this_slit_depth = self.get_epoch_value("slit_depth")
        this_target_spread = self.get_epoch_value("target_spread")
        this_target_height = self.get_epoch_value("target_height")
        this_mouse_report_delay = self.get_epoch_value("mouse_report_delay")
        this_target_selection = self.get_epoch_value("target_selection")
        this_distractor_selection = self.get_epoch_value("distractor_selection")
        this_occlusion_type = self.get_epoch_value("occlusion_type")
        this_target_distance = self.get_epoch_value("target_distance")
        this_target_rotation = self.get_epoch_value("target_rotation")

        self.channel.set_float_parameter("cameraSelection", self.camera_type)
        self.channel.set_float_parameter("target_selection", this_target_selection)
        self.channel.set_float_parameter(
            "distractor_selection", this_distractor_selection
        )
        self.channel.set_float_parameter("object_on_left", self.object_on_left)
        self.channel.set_float_parameter("slitSize", this_slit_size)
        self.channel.set_float_parameter("slit_depth", this_slit_depth)
        self.channel.set_float_parameter("targetsFromMidline", this_target_spread)
        self.channel.set_float_parameter("targetsHeight", this_target_height)
        self.channel.set_float_parameter("mouseReportDelay", this_mouse_report_delay)
        self.channel.set_float_parameter("startBoxDelay", self.start_box_delay)
        self.channel.set_float_parameter("velocityThreshold", self.velocity_threshold)
        self.channel.set_float_parameter("occlusion_type", this_occlusion_type)
        self.channel.set_float_parameter("targetsZpos", this_target_distance)
        self.channel.set_float_parameter("target_rotation", this_target_rotation)

        # set properties for start box, left report box and right report box
        self.channel.set_float_parameter("L_box_x_min", self.l_report_box[0])
        self.channel.set_float_parameter("L_box_x_max", self.l_report_box[1])
        self.channel.set_float_parameter("L_box_z_min", self.l_report_box[2])
        self.channel.set_float_parameter("L_box_z_max", self.l_report_box[3])

        self.channel.set_float_parameter("R_box_x_min", self.r_report_box[0])
        self.channel.set_float_parameter("R_box_x_max", self.r_report_box[1])
        self.channel.set_float_parameter("R_box_z_min", self.r_report_box[2])
        self.channel.set_float_parameter("R_box_z_max", self.r_report_box[3])

        self.channel.set_float_parameter("TT_box_x_min", self.start_box[0])
        self.channel.set_float_parameter("TT_box_x_max", self.start_box[1])
        self.channel.set_float_parameter("TT_box_z_min", self.start_box[2])
        self.channel.set_float_parameter("TT_box_z_max", self.start_box[3])
        self.channel.set_float_parameter("TT_box_angle", self.start_box[4])
        self.channel.set_float_parameter("distractor", self.distractor)
        self.channel.set_float_parameter("targetSize", self.target_size)
        self.channel.set_float_parameter("Grey_screen_active", self.grey_screen_active)

        # add trial parameters to trial vectors so that we can save them to the log file
        self.trial_epoch_labels.append(self.get_epoch_value("epoch_labels"))
        self.trial_slit_size.append(this_slit_size)
        self.trial_slit_depth.append(this_slit_depth)
        self.trial_target_spread.append(this_target_spread)
        self.trial_target_height.append(this_target_height)
        self.trial_mouse_report_delay.append(this_mouse_report_delay)
        self.trial_distractor_selection.append(this_distractor_selection)
        self.trial_target_selection.append(this_target_selection)
        self.trial_occlusion_type.append(this_occlusion_type)
        self.trial_target_distance.append(this_target_distance)
        self.trial_target_rotation.append(this_target_rotation)
        self.trial_reward_size.append(self.reward_size)
        self.trial_prob_obj_on_left.append(self.prob_obj_on_left)

        self._draw_probe(this_slit_size)

    def get_action(self):
        """
        Get actions from DLC and parse them to unity.

        Called by teensyexp's module Agent.
        This function is called on every frame of the game.
        """
        if self.use_dlc == False:
            output = self.previous
        else:
            output = self._get_dlc_on_frame()

        self._update_dv(output)
        return output

    def check_reward(self):
        """
        Set up the reward.
        """
        if self.reward > 0:
            self.correct += 1

            if self.state[7] > 0:
                print("___ Rewarded - left ___")
                self.teensy.write("l_water", [self.reward_size[0]])
            else:
                print("___ Rewarded - right ___")
                self.teensy.write("r_water", [self.reward_size[0]])
            self.n_rewards += 1

    def random_target_location(self):
        self.object_on_left = np.random.choice(
            [0.0, 1.0], p=[1 - self.prob_obj_on_left, self.prob_obj_on_left]
        )

    def block_sampler(self):
        if self.correct == self.block_length:
            if self.block_Left == 0.0:
                self.block_Left = 1.0
            else:
                self.block_Left = 0.0
            self.correct = 0
        if self.block_Left == 0.0:
            self.object_on_left = np.random.choice(
                [0.0, 1.0], p=[self.prob_block_coherence, 1 - self.prob_block_coherence]
            )
        else:
            self.object_on_left = np.random.choice(
                [0.0, 1.0], p=[1 - self.prob_block_coherence, self.prob_block_coherence]
            )
        
    def get_slit_sizes(self, slit_sizes_list: list):
        """ Create a vector of slit sizes which can be passed to the uniform random sampler in the set.channel() function.
        
        Args: 
            slit_sizes_list: List, of numbers [min_slit_size, max_slit_size, number_of_slit_sizes] ie. [10,20,5] would give
            a range of 5 slit sizes with 10 being the minimum and 20 being the max.
            If you want to pass a custom number on multiple slit sizes you can pass this in as a 
            list of numbers ie [12,8,6,5,3] as long as the len of that list if > 3.
        
        Returns: 
            np.array, of slit sizes to be sampled from.
        """
 
        if len(slit_sizes_list) == 0:
            raise ValueError("slit_sizes_list cannot be empty.")
    
        if len(slit_sizes_list) < 3:
            raise ValueError("slit_sizes_list must have at least 3 elements.")
     
        for x in slit_sizes_list:
            if not isinstance(x, (int, float)):
                raise TypeError(f"All elements in slit_sizes_list must be numeric, got {x} which is a {type(x)}.")
        
        if len(slit_sizes_list) == 3:
            data = np.linspace(slit_sizes_list[0], slit_sizes_list[1], int(slit_sizes_list[2]))
            print(f"3 elements found in slit size list: using linspace function, here are your occluder sizes: {data}")
        else:
            data = np.array(slit_sizes_list)
            print(f"{len(slit_sizes_list)} elements found, using the slit size list explicitly, here are you occluder sizes: {data}")
        return data
            

    def reset_environment(self):
        """
        Reset environment.

        Use parent method implementation call.
        """
        super().reset_environment()

    def get_info(self):
        """
        Get information about position and angle on the GUI

        Returns:
            Dictionary with 'position' and 'h_angle' keys.
        """
        pos = (
            None
            if self.state is None
            else "%0.3f, %0.3f" % (self.state[0], self.state[1])
        )
        h_angle = None if self.state is None else "%0.2f" % (self.state[2])
        velocity = None if self.state is None else "%0.2f" % (self.state[9])
        in_left_box = None if self.state is None else "%0.2f" % (self.state[7])
        in_right_box = None if self.state is None else "%0.2f" % (self.state[8])
        start_box_delay = None if self.state is None else "%0.2f" % (self.state[12])
        photodiode_state = None if self.state is None else "%0.2f" % (self.state[11])
        accuracy = (
            0.0
            if self.episode == 0
            else "%0.2f" % (float(self.n_rewards) / self.episode)
        )

        return {
            "session time": round(self.cur_time, 1),
            "epoch": self.epoch_labels[self.epoch],
            "episode": self.episode,
            "position": pos,
            "h_angle": h_angle,
            "degrees": self.degrees,
            "rewards": self.n_rewards,
            "accuracy": accuracy,
            "velocity": velocity,
            "in_left_box": in_left_box,
            "in_right_box": in_right_box,
            "photodiode": photodiode_state,
            "start_box_delay": start_box_delay,
        }

    def get_data(self):
        """
        Get data, parent method implementation call

        Returns:
            Dictionary with data
        """
        data_dict = super().get_data()
        data_dict["session_label"] = self.session_label
        data_dict["dlc_read_time"] = np.array(self.dlc_read_time)
        data_dict["dlc_x"] = np.array(self.dlc_x)
        data_dict["dlc_y"] = np.array(self.dlc_y)
        data_dict["dlc_heading"] = np.array(self.dlc_heading)
        data_dict["block_labels"] = np.array(self.trial_epoch_labels)
        data_dict["slit_size"] = np.array(self.trial_slit_size)
        data_dict["trial_slit_depth"] = np.array(self.trial_slit_depth)
        data_dict["r_report_box"] = np.array(self.r_report_box)
        data_dict["l_report_box"] = np.array(self.l_report_box)
        data_dict["start_box"] = np.array(self.start_box)
        data_dict["cropped_image"] = np.array(self.cropped_image)
        data_dict["unity_arena_size"] = np.array(self.unity_arena_size)
        data_dict["camera_rotation"] = np.array(self.rotate_camera)
        data_dict["mouse_report_delay"] = np.array(self.trial_mouse_report_delay)
        data_dict["velocity_threshold"] = self.velocity_threshold
        data_dict["start_box_delay"] = self.start_box_delay
        data_dict["distractor"] = self.distractor
        data_dict["target_size"] = self.target_size
        data_dict["grey_screen_active"] = self.grey_screen_active
        data_dict["camera_type"] = self.camera_type
        data_dict["target_selection"] = np.array(self.trial_target_selection)
        data_dict["distractor_selection"] = np.array(self.trial_distractor_selection)
        data_dict["occlusion_type"] = np.array(self.trial_occlusion_type)
        data_dict["target_distance"] = np.array(self.trial_target_distance)
        data_dict["target_rotation"] = np.array(self.trial_target_rotation)
        data_dict["reward_size"] = np.array(self.trial_reward_size)
        data_dict["prob_obj_on_left"] = self.prob_obj_on_left
        data_dict["slit_size_param"] = np.array(self.slit_size)
        data_dict["block_length_param"] = np.array(self.block_length)
        data_dict["rotate_camera_param"] = self.rotate_camera
        data_dict["epoch_param"] = self.epoch_param
        data_dict["mouse_report_delay_param"] = self.mouse_report_delay_param
        data_dict["prob_block_coherence"] = np.array(self.prob_block_coherence)
        data_dict["slit_depth_param"] = self.slit_depth_param
        data_dict["target_selection_param"] = self.target_selection_param
        data_dict["distractor_selection_param"] = self.distractor_selection_param
        data_dict["occlusion_type_param"] = self.occlusion_type_param
        data_dict["target_spread_param"] = self.target_spread_param
        data_dict["target_rotation_param"] = self.target_rotation_param
        data_dict["target_height_param"] = self.target_height_param
        data_dict["target_distance_param"] = self.target_distance_param
        data_dict["trial_prob_object_left"] = np.array(self.trial_prob_obj_on_left)
        data_dict["trial_target_spread"] = np.array(self.trial_target_spread)
        data_dict["trial_target_height"] = np.array(self.trial_target_height)

        # Closed-loop probe trials
        data_dict["probe_prob"] = self.probe_prob
        data_dict["probe_types_param"] = np.array(self.probe_types)
        data_dict["probe_thresholds_param"] = dict(self.probe_thresholds)
        data_dict["probe_conditions_param"] = list(self.probe_conditions)
        data_dict["probe_hold_s"] = self.probe_hold_s
        data_dict["probe_unveil_below_aperture"] = self.probe_unveil_below_aperture
        data_dict["dv_model_path"] = self.dv_model_path
        data_dict["dv_proba_left"] = np.array(self.dv_proba_left, dtype=float)
        data_dict["trial_object_on_left"] = np.array(
            self.trial_object_on_left, dtype=float
        )
        data_dict["trial_is_probe"] = np.array(self.trial_is_probe, dtype=bool)
        data_dict["trial_probe_type"] = np.array(self.trial_probe_type)
        data_dict["trial_probe_threshold"] = np.array(
            self.trial_probe_threshold, dtype=float
        )
        data_dict["trial_probe_fired"] = np.array(self.trial_probe_fired, dtype=bool)
        data_dict["trial_probe_fired_step"] = np.array(self.trial_probe_fired_step)
        data_dict["trial_probe_fired_time"] = np.array(
            self.trial_probe_fired_time, dtype=float
        )
        data_dict["trial_probe_fired_proba"] = np.array(
            self.trial_probe_fired_proba, dtype=float
        )
        data_dict["trial_probe_fired_x"] = np.array(
            self.trial_probe_fired_x, dtype=float
        )
        data_dict["trial_probe_fired_z"] = np.array(
            self.trial_probe_fired_z, dtype=float
        )
        return data_dict
