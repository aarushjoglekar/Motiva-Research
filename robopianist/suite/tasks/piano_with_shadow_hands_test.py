# Copyright 2023 The RoboPianist Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for piano_with_shadow_hands_test.py."""

import itertools
from typing import Optional

import numpy as np
from absl.testing import absltest, parameterized
from dm_control import composer
from mujoco_utils import spec_utils
from note_seq.protobuf import music_pb2

from robopianist.music import midi_file
from robopianist.suite.tasks import piano_with_shadow_hands


def _get_test_midi(dt: float = 0.01) -> midi_file.MidiFile:
    seq = music_pb2.NoteSequence()

    # C6 for 2 dts.
    seq.notes.add(
        start_time=0.0,
        end_time=2 * dt,
        velocity=80,
        pitch=midi_file.note_name_to_midi_number("C6"),
        part=1,  # Right hand index.
    )
    # G5 for 1 dt.
    seq.notes.add(
        start_time=2 * dt,
        end_time=3 * dt,
        velocity=80,
        pitch=midi_file.note_name_to_midi_number("G5"),
        part=0,  # Left hand thumb.
    )

    seq.total_time = 3 * dt
    seq.tempos.add(qpm=60)
    return midi_file.MidiFile(seq=seq)


def _get_env(
    control_timestep: float = 0.01,
    n_steps_lookahead: int = 0,
    n_seconds_lookahead: Optional[float] = None,
    wrong_press_termination: bool = False,
    disable_fingering_reward: bool = False,
    **task_kwargs,
) -> composer.Environment:
    task = piano_with_shadow_hands.PianoWithShadowHands(
        midi=_get_test_midi(dt=control_timestep),
        n_steps_lookahead=n_steps_lookahead,
        n_seconds_lookahead=n_seconds_lookahead,
        control_timestep=control_timestep,
        wrong_press_termination=wrong_press_termination,
        change_color_on_activation=True,
        disable_fingering_reward=disable_fingering_reward,
        **task_kwargs,
    )
    return composer.Environment(task, strip_singleton_obs_buffer_dim=True)


class PianoWithShadowHandsTest(parameterized.TestCase):
    @parameterized.parameters(True, False)
    def test_observables(self, disable_fingering_reward: bool) -> None:
        env = _get_env(disable_fingering_reward=disable_fingering_reward)
        timestep = env.reset()

        # Piano observables.
        self.assertIn("piano/state", timestep.observation)
        self.assertIn("piano/sustain_state", timestep.observation)

        # Goal observables.
        self.assertIn("goal", timestep.observation)
        if disable_fingering_reward:
            self.assertNotIn("fingering", timestep.observation)
        else:
            self.assertIn("fingering", timestep.observation)

        # Hand observables.
        for name in ["rh_shadow_hand", "lh_shadow_hand"]:
            self.assertIn(f"{name}/joints_pos", timestep.observation)
            # self.assertIn(f"{name}/position", timestep.observation)

    def test_action_spec(self) -> None:
        env = _get_env()
        rh_action_spec = env.task.right_hand.action_spec(env.physics)
        lh_action_spec = env.task.left_hand.action_spec(env.physics)
        combined_spec = spec_utils.merge_specs([rh_action_spec, lh_action_spec])
        actual_shape = env.action_spec().shape[0] - 1  # Don't include sustain pedal.
        expected_shape = combined_spec.shape[0]
        self.assertEqual(actual_shape, expected_shape)

        right_action = np.random.uniform(
            low=rh_action_spec.minimum, high=rh_action_spec.maximum
        ).astype(rh_action_spec.dtype)
        left_action = np.random.uniform(
            low=lh_action_spec.minimum, high=lh_action_spec.maximum
        ).astype(lh_action_spec.dtype)
        action = np.concatenate([right_action, left_action, [0]])
        env.task.before_step(env.physics, action, env.random_state)

        actual_rh_action = env.physics.bind(env.task.right_hand.actuators).ctrl
        np.testing.assert_array_equal(actual_rh_action, right_action)
        actual_lh_action = env.physics.bind(env.task.left_hand.actuators).ctrl
        np.testing.assert_array_equal(actual_lh_action, left_action)

    def test_termination_and_discount(self) -> None:
        env = _get_env()
        action_spec = env.action_spec()
        env.reset()

        # With a dt of 0.01 and a 3 dt long midi, the episode should end after 4 steps.
        zero_action = np.zeros(action_spec.shape)
        for _ in range(3):
            timestep = env.step(zero_action)
            self.assertFalse(env.task.should_terminate_episode(env.physics))
            np.testing.assert_array_equal(env.task.get_discount(env.physics), 1.0)

        # 1 more step to terminate.
        timestep = env.step(zero_action)
        self.assertTrue(timestep.last())
        self.assertTrue(env.task.should_terminate_episode(env.physics))
        # No failure, so discount should be 1.0.
        np.testing.assert_array_equal(env.task.get_discount(env.physics), 1.0)

    @parameterized.parameters(itertools.product([0.01, 0.05, 0.1], [0, 0.01, 0.1, 1]))
    def test_n_seconds_lookahead(
        self, control_timestep: float, n_seconds_lookahead: float
    ) -> None:
        env = _get_env(
            control_timestep=control_timestep, n_seconds_lookahead=n_seconds_lookahead
        )

        actual_n_steps_lookahead = env.task._n_steps_lookahead
        expected_n_steps_lookahead = int(
            np.ceil(n_seconds_lookahead / control_timestep)
        )
        self.assertEqual(actual_n_steps_lookahead, expected_n_steps_lookahead)

    @parameterized.parameters(0, 1, 2, 5)
    def test_goal_observable_lookahead(self, n_steps_lookahead: int) -> None:
        env = _get_env(control_timestep=0.01, n_steps_lookahead=n_steps_lookahead)
        action_spec = env.action_spec()
        zero_action = np.zeros(action_spec.shape)
        timestep = env.reset()

        midi = _get_test_midi(dt=0.01)
        note_traj = midi_file.NoteTrajectory.from_midi(
            midi, dt=env.task.control_timestep
        )
        notes = note_traj.notes
        sustains = note_traj.sustains
        self.assertLen(notes, 4)

        for i in range(len(notes)):
            expected_goal = np.zeros((n_steps_lookahead + 1, env.task.piano.n_keys + 1))

            t_start = i
            t_end = min(i + n_steps_lookahead + 1, len(notes))
            for j, t in enumerate(range(t_start, t_end)):
                keys = [note.key for note in notes[t]]
                expected_goal[j, keys] = 1.0
                expected_goal[j, -1] = sustains[t]

            actual_goal = timestep.observation["goal"]
            np.testing.assert_array_equal(actual_goal, expected_goal.ravel())

            # Check that the 0th goal is always the goal at the current timestep.
            expected_current = np.zeros((env.task.piano.n_keys + 1,))
            keys = [note.key for note in notes[i]]
            expected_current[keys] = 1.0
            expected_current[-1] = sustains[i]
            actual_current = timestep.observation["goal"][0 : env.task.piano.n_keys + 1]
            np.testing.assert_array_equal(actual_current, expected_current)

            timestep = env.step(zero_action)

            # In the `after_step` method, we cache the goal for the current timestep
            # to compute the reward. Let's check that it matches the expected goal.
            np.testing.assert_array_equal(expected_current, env.task._goal_current)

    def test_fingering_observable(self) -> None:
        env = _get_env(control_timestep=0.01)
        action_spec = env.action_spec()
        zero_action = np.zeros(action_spec.shape)
        timestep = env.reset()

        midi = _get_test_midi(dt=0.01)
        note_traj = midi_file.NoteTrajectory.from_midi(
            midi, dt=env.task.control_timestep
        )
        notes = note_traj.notes
        self.assertLen(notes, 4)

        for i in range(len(notes)):
            expected_fingering = np.zeros((2, 5))
            idxs = [note.fingering for note in notes[i]]
            rh_idxs = [idx for idx in idxs if idx < 5]
            lh_idxs = [idx - 5 for idx in idxs if idx >= 5]
            expected_fingering[0, rh_idxs] = 1.0
            expected_fingering[1, lh_idxs] = 1.0

            actual_fingering = timestep.observation["fingering"]
            np.testing.assert_array_equal(actual_fingering, expected_fingering.ravel())

            timestep = env.step(zero_action)

            # In the `after_step` method, we cache the fingering information for the
            # current timestep to compute the reward. Let's check that it matches the
            # expected one.
            actual_rh_current = [r[1] for r in env.task._rh_keys_current]
            np.testing.assert_array_equal(rh_idxs, actual_rh_current)
            actual_lh_current = [r[1] for r in env.task._lh_keys_current]
            np.testing.assert_array_equal(lh_idxs, actual_lh_current)

    def test_failure_termination(self) -> None:
        env = _get_env(wrong_press_termination=True)
        action_spec = env.action_spec()
        zero_action = np.zeros(action_spec.shape)
        env.reset()

        # Simulate a wrong press by applying a generalized force on all the keys.
        env.physics.bind(env.task.piano.joints).qfrc_applied = 3.0

        # The episode should terminate in a single step.
        timestep = env.step(zero_action)
        self.assertTrue(timestep.last())
        self.assertTrue(env.task.should_terminate_episode(env.physics))
        # Failure, so discount should be 0.0.
        np.testing.assert_array_equal(env.task.get_discount(env.physics), 0.0)

    @absltest.skip("this observable is disabled")
    def test_steps_left_observable(self) -> None:
        env = _get_env(control_timestep=0.01)
        action_spec = env.action_spec()
        zero_action = np.zeros(action_spec.shape)

        timestep = env.reset()
        self.assertEqual(timestep.observation["steps_left"], 1.0)

        for i in range(3):
            timestep = env.step(zero_action)
            self.assertAlmostEqual(
                timestep.observation["steps_left"], 1.0 - (i + 1) / 3
            )

    @parameterized.parameters(True, False)
    def test_fingering_reward_presence(self, disable_fingering_reward: bool) -> None:
        env = _get_env(disable_fingering_reward=disable_fingering_reward)
        action_spec = env.action_spec()
        zero_action = np.zeros(action_spec.shape)
        env.reset()

        env.step(zero_action)
        reward_terms = env.task.reward_fn.reward_terms

        if disable_fingering_reward:
            self.assertNotIn("fingering_reward", reward_terms)
        else:
            self.assertIn("fingering_reward", reward_terms)

    # TODO(kevin): Add unit tests for individual reward components.
    # TODO(kevin): Add unit tests for augmentation / midi selection.


_C6 = midi_file.note_name_to_midi_number("C6") - 21  # Piano key indices.
_G5 = midi_file.note_name_to_midi_number("G5") - 21


class VelocityRewardTest(parameterized.TestCase):
    def _make_task(self):
        env = _get_env(velocity_reward=True)
        env.reset()
        return env.task

    def _step(self, task, goal: dict, strikes: dict, raw: bool = False) -> float:
        n = task.piano.n_keys
        goal_current = np.zeros(n + 1)
        goal_velocity = np.zeros(n)
        for key, target in goal.items():
            goal_current[key] = 1.0
            goal_velocity[key] = target / 127
        onset = np.zeros(n)
        for key, velocity in strikes.items():
            onset[key] = velocity
        task._goal_current = goal_current
        task._goal_velocity_current = goal_velocity
        task.piano.midi_module._onset_velocity[:] = onset
        task._update_velocity_credit()
        reward = task._compute_velocity_reward(None)
        return reward if raw else reward / piano_with_shadow_hands._VELOCITY_REWARD_COEF

    @parameterized.parameters(False, True)
    def test_reward_registered_only_when_enabled(self, velocity_reward: bool) -> None:
        env = _get_env(velocity_reward=velocity_reward)
        env.reset()
        env.step(np.zeros(env.action_spec().shape))
        terms = env.task.reward_fn.reward_terms
        if velocity_reward:
            self.assertIn("velocity_reward", terms)
        else:
            self.assertNotIn("velocity_reward", terms)

    def test_observation_unchanged_when_disabled(self) -> None:
        default = _get_env().observation_spec()
        disabled = _get_env(velocity_reward=False).observation_spec()
        self.assertEqual(set(default), set(disabled))
        self.assertNotIn("goal_velocity", default)
        for name in default:
            self.assertEqual(default[name].shape, disabled[name].shape)

    @parameterized.parameters(
        dict(velocity_reward=True, enable_goal=False),
        dict(velocity_reward=False, enable_goal=True),
    )
    def test_goal_velocity_observable(
        self, velocity_reward: bool, enable_goal: bool
    ) -> None:
        n_steps_lookahead = 1
        env = _get_env(
            n_steps_lookahead=n_steps_lookahead,
            velocity_reward=velocity_reward,
            enable_velocity_goal=enable_goal,
        )
        timestep = env.reset()
        goal_velocity = timestep.observation["goal_velocity"]
        n_keys = env.task.piano.n_keys
        self.assertEqual(goal_velocity.shape, ((n_steps_lookahead + 1) * n_keys,))
        frames = goal_velocity.reshape(n_steps_lookahead + 1, n_keys)
        expected = np.zeros_like(frames)
        expected[:, _C6] = 80 / 127
        np.testing.assert_allclose(frames, expected)

    def test_exact_strike_earns_full_reward(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)

    def test_close_strike_is_full_far_strike_is_less(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 85}), 1.0)
        self._step(task, {}, {})
        far = self._step(task, {_C6: 80}, {_C6: 20})
        self.assertGreater(far, 0.0)
        self.assertLess(far, 0.5)

    def test_first_strike_credited_once(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)
        self.assertEqual(self._step(task, {_C6: 80}, {_C6: 80}), 0.0)
        self.assertEqual(self._step(task, {_C6: 80}, {}), 0.0)
        self.assertEqual(self._step(task, {_C6: 80}, {_C6: 80}), 0.0)

    def test_new_note_on_same_key_after_gap(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)
        self.assertEqual(self._step(task, {}, {}), 0.0)
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)

    def test_late_first_strike_is_credited(self) -> None:
        task = self._make_task()
        self.assertEqual(self._step(task, {_C6: 80}, {}), 0.0)
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)

    def test_stray_strike_does_not_consume_credit(self) -> None:
        task = self._make_task()
        self.assertEqual(self._step(task, {_C6: 80}, {_G5: 80}), 0.0)
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)

    def test_missed_notes_cost_credit(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80, _G5: 40}, {_C6: 80}), 0.5)
        self.assertAlmostEqual(self._step(task, {_C6: 80, _G5: 40}, {_G5: 40}), 0.5)

    def test_no_goal_no_reward(self) -> None:
        task = self._make_task()
        self.assertEqual(self._step(task, {}, {_C6: 80}), 0.0)

    def test_reward_weight_is_1_5(self) -> None:
        task = self._make_task()
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}, raw=True), 1.5)

    def test_credit_resets_each_episode(self) -> None:
        env = _get_env(velocity_reward=True)
        env.reset()
        task = env.task
        self._step(task, {_C6: 80}, {_C6: 80})
        env.reset()
        self.assertFalse(task._struck_this_note.any())
        self.assertAlmostEqual(self._step(task, {_C6: 80}, {_C6: 80}), 1.0)


if __name__ == "__main__":
    absltest.main()
