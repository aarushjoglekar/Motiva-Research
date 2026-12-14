JOINT = "THJ2"
LEFT_HAND = False 
CONTINUOUS_MOVEMENT = False # when True, snaps join to the middle when within 5% of end of range
DASHBOARD_SECONDS = 5.0

import multiprocessing as mp
from collections import deque
from types import SimpleNamespace

import numpy as np


def run_dashboard(joint_name, target_value, kp_value, data_queue, stop_event, dashboard_points):
    import matplotlib

    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import TextBox

    plt.ion()
    fig, ax = plt.subplots(num=f"Velocity kP Tuner - {joint_name}")
    fig.subplots_adjust(bottom=0.3)
    ax.set_xlabel("simulated time (s), one point per 5 ms substep")
    ax.set_ylabel("velocity (rad/s, or m/s for forearm)")

    try:
        fig.canvas.manager.window.tk.call("tk", "scaling", 1.0)
    except Exception:
        pass
    (target_line,) = ax.plot([], [], label="target")
    (actual_line,) = ax.plot([], [], label="actual")
    (contact_line,) = ax.plot([], [], ".", color="red", markersize=3, label="actual, hand touching a key")
    ax.legend(loc="upper left")

    target_box = TextBox(fig.add_axes([0.2, 0.15, 0.2, 0.05]), "target vel", initial=str(target_value.value))
    kp_box = TextBox(fig.add_axes([0.6, 0.15, 0.2, 0.05]), "kP", initial=str(kp_value.value))

    def on_target_submit(text):
        try:
            target_value.value = float(text)
        except ValueError:
            pass

    def on_kp_submit(text):
        try:
            kp_value.value = float(text)
        except ValueError:
            pass

    target_box.on_submit(on_target_submit)
    kp_box.on_submit(on_kp_submit)

    times = deque(maxlen=dashboard_points)
    targets = deque(maxlen=dashboard_points)
    actuals = deque(maxlen=dashboard_points)
    contacts = deque(maxlen=dashboard_points)

    while plt.fignum_exists(fig.number) and not stop_event.is_set():
        updated = False
        while not data_queue.empty():
            for t, target, actual, touching in data_queue.get():
                times.append(t)
                targets.append(target)
                actuals.append(actual)
                contacts.append(actual if touching else np.nan)
            updated = True
        if updated:
            target_line.set_data(times, targets)
            actual_line.set_data(times, actuals)
            contact_line.set_data(times, contacts)
            ax.relim()
            ax.autoscale_view()
        plt.pause(0.05)

    stop_event.set()


def _make_tuner_task():
    from dm_env import specs
    from mujoco_utils import spec_utils

    from robopianist.models.arenas import stage
    from robopianist.suite.tasks import base

    class _TunerTask(base.PianoTask):
        """Both hands over the piano in velocity control: no song, no reward, no end."""

        def __init__(self) -> None:
            super().__init__(
                arena=stage.Stage(),
                gravity_compensation=True,
                primitive_fingertip_collisions=True,
                reduced_action_space=True,
                velocity_control=True,
            )

        @property
        def midi(self):
            return SimpleNamespace(title="Velocity kP tuner (no song)", n_notes=0)

        def before_step(self, physics, action, random_state) -> None:
            action_right, action_left = np.split(action[:-1], 2)
            self.right_hand.apply_action(physics, action_right, random_state)
            self.left_hand.apply_action(physics, action_left, random_state)

        def action_spec(self, physics) -> specs.BoundedArray:
            hands_spec = spec_utils.merge_specs(
                [self.right_hand.action_spec(physics), self.left_hand.action_spec(physics)]
            )
            sustain_spec = specs.BoundedArray(
                shape=(1,), dtype=hands_spec.dtype, minimum=[0.0], maximum=[1.0], name="sustain"
            )
            return spec_utils.merge_specs([hands_spec, sustain_spec])

    return _TunerTask()


def tune_velocity_kp(
    joint_name: str,
    is_left_hand: bool,
    continuous_movement: bool = False,
    dashboard_seconds: float = 5.0,
) -> None:
    print("Tuning joint:", joint_name, "(left hand)" if is_left_hand else "(right hand)")

    from dm_control import composer

    task = _make_tuner_task()
    env = composer.Environment(task, strip_singleton_obs_buffer_dim=True, random_state=42)
    hand = task.left_hand if is_left_hand else task.right_hand
    keys = [hand._actuator_key(a) for a in hand.actuators]
    key = joint_name if joint_name.startswith("forearm") else f"A_{joint_name}"
    if key not in keys:
        raise ValueError(f"No actuator {joint_name!r}; available: {[k.removeprefix('A_') for k in keys]}")
    joint_index = keys.index(key)
    actuator = hand.actuators[joint_index]
    action_index = joint_index + (len(task.right_hand.actuators) if is_left_hand else 0)
    max_speed = float(hand.velocity_max_speeds[joint_index])
    print(f"Max speed for {joint_name}: {max_speed:g} (targets are clipped to +/-{max_speed:g})")

    if actuator.joint is not None:
        joints = [actuator.joint]
    else:
        joints = [c.joint for c in actuator.tendon.all_children() if c.tag == "joint"]

    piano_geoms = set(int(i) for i in env.physics.bind(task.piano._key_geoms).element_id)
    hand_geoms = set(int(env.physics.bind(g).element_id) for g in hand.mjcf_model.find_all("geom"))
    dt = env.physics.timestep()
    dashboard_points = int(round(dashboard_seconds / dt))

    target_value = mp.Value("d", 0.0)
    kp_value = mp.Value("d", float(hand.velocity_kp_gain(key)))
    data_queue = mp.Queue()
    stop_event = mp.Event()

    dashboard_process = mp.Process(
        target=run_dashboard,
        args=(joint_name, target_value, kp_value, data_queue, stop_event, dashboard_points),
        daemon=True,
    )
    dashboard_process.start()

    n_substeps = 0 
    batch = [] 
    n_actions = len(task.right_hand.actuators) + len(task.left_hand.actuators) + 1

    def after_substep(physics, random_state):
        nonlocal n_substeps
        del random_state  # Unused.
        n_substeps += 1
        data = physics.data
        touching = any(
            (c.geom1 in piano_geoms and c.geom2 in hand_geoms)
            or (c.geom2 in piano_geoms and c.geom1 in hand_geoms)
            for c in data.contact[: data.ncon]
        )
        batch.append(
            (n_substeps * dt, last_target[0], float(physics.bind(actuator).velocity), touching)
        )

    env.add_extra_hook("after_substep", after_substep)

    def policy(timestep):
        del timestep  # Unused.
        physics = env.physics
        if batch:
            data_queue.put(list(batch))
            batch.clear()

        hand._velocity_controller.kp[joint_index] = kp_value.value

        target = float(np.clip(target_value.value, -max_speed, max_speed))
        last_target[0] = target
        action = np.zeros(n_actions)
        action[action_index] = target

        if continuous_movement:
            recentered = False
            for joint in joints:
                j = physics.bind(joint)
                lo, hi = j.range
                margin = 0.05 * (hi - lo)
                if j.qpos <= lo + margin or j.qpos >= hi - margin:
                    j.qpos = (lo + hi) / 2
                    recentered = True
            if recentered:
                physics.forward()
        return action

    last_target = [0.0]

    from robopianist.viewer import application

    app = application.Application(title=f"Velocity kP Tuner - {joint_name}", width=1024, height=768)
    app._pause_subject.toggle()
    print("Viewer running (space pauses/resumes, backspace resets the hands).")

    try:
        app.launch(environment_loader=lambda: env, policy=policy)
    finally:
        stop_event.set()
        dashboard_process.join(timeout=2)
        if dashboard_process.is_alive():
            dashboard_process.terminate()
            dashboard_process.join()

    print(f"Tuned kP for joint {joint_name}: {kp_value.value}")


if __name__ == "__main__":
    tune_velocity_kp(
        JOINT,
        LEFT_HAND,
        continuous_movement=CONTINUOUS_MOVEMENT,
        dashboard_seconds=DASHBOARD_SECONDS,
    )
