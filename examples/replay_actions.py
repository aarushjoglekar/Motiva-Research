ACTIONS_FILE = "twinkle_twinkle_actions.npy"  # Relative to this script's folder (examples/).
AUDIO_MAPPING = "default" # "default" or # "recal"
CONSTANT_VELOCITY_SOUND = False
PRINT_NOTES = True 
AUTOPLAY = True

import sys
from pathlib import Path

import numpy as np
from dm_env_wrappers import CanonicalSpecWrapper, EnvironmentWrapper

# dynamics_eval.py lives in the repo root, next to main.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dynamics_eval  # noqa: E402
from robopianist import suite
from robopianist.viewer import application
from robopianist.models.piano import piano_constants
from robopianist.music.constants import KEY_NUMBER_TO_NOTE_NAME

ENVIRONMENT_NAME = "RoboPianist-debug-TwinkleTwinkleRousseau-v0"

TASK_KWARGS = dict(
    n_steps_lookahead=10,
    trim_silence=True,
    gravity_compensation=True,
    reduced_action_space=False,
    control_timestep=0.05,
    primitive_fingertip_collisions=False,
    disable_fingering_reward=False,
    disable_forearm_reward=False,
    disable_colorization=False,
    disable_hand_collisions=False,
    change_color_on_activation=True,
)

AUDIO_PRESETS = {
    "default": {},
    "recal": dict(AUDIO_QVEL_TO_MIDI_HI=5.0, AUDIO_MIN_MIDI_VELOCITY=25,
                  AUDIO_MAX_MIDI_VELOCITY=67),
}


class LiveDynamics(EnvironmentWrapper):
    """Tracks dynamics every step; prints strikes and an end-of-episode summary."""

    def __init__(self, environment) -> None:
        super().__init__(environment)
        self._tracker = dynamics_eval.DynamicsTracker(
            environment.task, song=ENVIRONMENT_NAME.split("-")[-2]
        )

    def reset(self):
        timestep = self._environment.reset()
        self._tracker.reset()
        print("\n--- episode start ---")
        return timestep

    def step(self, action):
        timestep = self._environment.step(action)
        n_before = len(self._tracker.events)
        self._tracker.record_step()
        if PRINT_NOTES:
            for e in self._tracker.events[n_before:]:
                name = KEY_NUMBER_TO_NOTE_NAME[e["key"]]
                target = "  -" if e["target"] is None else f"{e['target']:3.0f}"
                print(f"t={e['time']:5.2f}s  {name:4s} struck {e['achieved']:3.0f} "
                      f"(score {target}, {e['qvel']:4.1f} rad/s)  {e['kind']}")
        if timestep.last():
            m = self._tracker.finish().metrics
            gap = m["loud_soft_gap"] or {}
            print("--- episode end ---")
            print(f"notes struck {m['first']}/{m['score_notes']} · velocity MAE "
                  f"{_fmt(m['velocity_mae'])} · bias {_fmt(m['velocity_bias'])}")
            print(f"loud-soft gap {_fmt(gap.get('gap'))} (score {_fmt(gap.get('score_gap'))})"
                  f" · restrikes {m['restrikes']} · strays {m['strays']} · frame recall "
                  f"{_fmt(m['frame_recall'], 3)}")
            print("Press Backspace in the viewer to replay.")
        return timestep


def _fmt(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


class ReplayPolicy:
    """Returns the recorded actions in order; restarts with each new episode."""

    def __init__(self, actions: np.ndarray) -> None:
        self._actions = actions
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    def __call__(self, timestep) -> np.ndarray:
        if timestep.first():
            self._idx = 0
        action = self._actions[min(self._idx, len(self._actions) - 1)]
        self._idx += 1
        return action


def make_env():
    env = suite.load(environment_name=ENVIRONMENT_NAME, seed=0, task_kwargs=TASK_KWARGS)
    env = LiveDynamics(env)
    return CanonicalSpecWrapper(env)


def main() -> None:
    preset = AUDIO_PRESETS[AUDIO_MAPPING]
    if CONSTANT_VELOCITY_SOUND:
        preset = dict(AUDIO_MIN_MIDI_VELOCITY=127, AUDIO_MAX_MIDI_VELOCITY=127)
    for name, value in preset.items():
        setattr(piano_constants, name, value)
    sound = "constant velocity 127" if CONSTANT_VELOCITY_SOUND else AUDIO_MAPPING
    actions = np.load(Path(__file__).resolve().parent / ACTIONS_FILE)
    env = make_env()
    if actions.shape[1:] != env.action_spec().shape:
        raise ValueError(
            f"{ACTIONS_FILE} has actions of shape {actions.shape[1:]}, but the env "
            f"expects {env.action_spec().shape}."
        )
    print(f"Replaying {len(actions)} steps from {ACTIONS_FILE} (sound: {sound}).")
    app = application.Application(title="RoboPianist dynamics test", width=1024, height=768)
    if AUTOPLAY:
        app._pause_subject.value = False
    else:
        print("Press Space in the viewer to start.")
    app.launch(environment_loader=make_env, policy=ReplayPolicy(actions))


if __name__ == "__main__":
    main()
