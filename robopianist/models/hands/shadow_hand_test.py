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

"""Tests for shadow_hand.py."""

import numpy as np
from absl.testing import absltest, parameterized
from dm_control import composer, mjcf

from robopianist.models.arenas import stage
from robopianist.models.hands import base as base_hand
from robopianist.models.hands import shadow_hand
from robopianist.models.hands import shadow_hand_constants as consts
from robopianist.models.hands.base import HandSide
from robopianist.suite.tasks import base as base_task


def _get_env():
    task = base_task.PianoTask(arena=stage.Stage())
    env = composer.Environment(
        task=task, time_limit=1.0, strip_singleton_obs_buffer_dim=True
    )
    return env


class ShadowHandConstantsTest(absltest.TestCase):
    def test_fingertip_bodies_order(self) -> None:
        expected_order = ["thdistal", "ffdistal", "mfdistal", "rfdistal", "lfdistal"]
        self.assertEqual(consts.FINGERTIP_BODIES, tuple(expected_order))


class ShadowHandTest(parameterized.TestCase):
    @parameterized.product(
        side=[base_hand.HandSide.RIGHT, base_hand.HandSide.LEFT],
        primitive_fingertip_collisions=[False, True],
        restrict_yaw_range=[False, True],
        reduced_action_space=[False, True],
    )
    def test_compiles_and_steps(
        self,
        side: base_hand.HandSide,
        primitive_fingertip_collisions: bool,
        restrict_yaw_range: bool,
        reduced_action_space: bool,
    ) -> None:
        robot = shadow_hand.ShadowHand(
            side=side,
            primitive_fingertip_collisions=primitive_fingertip_collisions,
            restrict_wrist_yaw_range=restrict_yaw_range,
            reduced_action_space=reduced_action_space,
        )
        physics = mjcf.Physics.from_mjcf_model(robot.mjcf_model)
        physics.step()

    def test_set_name(self) -> None:
        robot = shadow_hand.ShadowHand(name="larry")
        self.assertEqual(robot.name, "larry")
        self.assertEqual(robot.mjcf_model.model, "larry")

    def test_default_name(self) -> None:
        robot = shadow_hand.ShadowHand(side=HandSide.RIGHT)
        self.assertEqual(robot.name, "rh_shadow_hand")
        robot = shadow_hand.ShadowHand(side=HandSide.LEFT)
        self.assertEqual(robot.name, "lh_shadow_hand")

    def test_raises_value_error_on_invalid_forearm_dofs(self) -> None:
        with self.assertRaises(ValueError):
            shadow_hand.ShadowHand(forearm_dofs=("invalid",))

    def test_joints(self) -> None:
        robot = shadow_hand.ShadowHand()
        for joint in robot.joints:
            self.assertEqual(joint.tag, "joint")
        expected_dofs = consts.NQ + robot.n_forearm_dofs
        self.assertLen(robot.joints, expected_dofs)

    @parameterized.named_parameters(
        {"testcase_name": "full_action_space", "reduced_action_space": False},
        {"testcase_name": "reduced_action_space", "reduced_action_space": True},
    )
    def test_actuators(self, reduced_action_space: bool) -> None:
        robot = shadow_hand.ShadowHand(reduced_action_space=reduced_action_space)
        for actuator in robot.actuators:
            self.assertEqual(actuator.tag, "position")
        expected_acts = consts.NU + robot.n_forearm_dofs
        if reduced_action_space:
            expected_acts -= len(shadow_hand._REDUCED_ACTION_SPACE_EXCLUDED_DOFS)
        self.assertLen(robot.actuators, expected_acts)

    def test_restrict_wrist_yaw_range(self) -> None:
        robot = shadow_hand.ShadowHand(restrict_wrist_yaw_range=True)
        physics = mjcf.Physics.from_mjcf_model(robot.mjcf_model)
        jnt_range = physics.bind(robot.joints[0]).range  # W2 is the first joint.
        self.assertEqual(jnt_range[0], -0.174533)
        self.assertEqual(jnt_range[1], 0.174533)

    def test_fingertip_sites_order(self) -> None:
        expected_order = ["thdistal", "ffdistal", "mfdistal", "rfdistal", "lfdistal"]
        robot = shadow_hand.ShadowHand()
        for i, site in enumerate(robot.fingertip_sites):
            self.assertEqual(site.tag, "site")
            self.assertEqual(site.name, f"{expected_order[i]}_site")

    @parameterized.named_parameters(
        {"testcase_name": "left_hand", "side": HandSide.LEFT},
        {"testcase_name": "right_hand", "side": HandSide.RIGHT},
    )
    def test_action_spec(self, side: HandSide) -> None:
        robot = shadow_hand.ShadowHand(side=side)
        physics = mjcf.Physics.from_mjcf_model(robot.mjcf_model)
        action_spec = robot.action_spec(physics)
        expected_shape = (consts.NU + robot.n_forearm_dofs,)
        self.assertEqual(action_spec.shape, expected_shape)


class ShadowHandObservableTest(parameterized.TestCase):
    @parameterized.parameters(
        [
            "root_body",
        ]
    )
    def test_get_element_property(self, name: str) -> None:
        attribute_value = getattr(shadow_hand.ShadowHand(), name)
        self.assertIsInstance(attribute_value, mjcf.Element)

    @parameterized.parameters(
        [
            "actuators",
            "joints",
            "joint_torque_sensors",
            "actuator_velocity_sensors",
            "actuator_force_sensors",
            "fingertip_sites",
            "fingertip_touch_sensors",
        ]
    )
    def test_get_element_tuple_property(self, name: str) -> None:
        attribute_value = getattr(shadow_hand.ShadowHand(), name)
        self.assertNotEmpty(attribute_value)
        for element in attribute_value:
            self.assertIsInstance(element, mjcf.Element)

    @parameterized.parameters(
        [
            "joints_pos",
            "joints_pos_cos_sin",
            "joints_vel",
            "joints_torque",
            "actuators_force",
            "actuators_velocity",
            "actuators_power",
            "position",
            "fingertip_force",
        ]
    )
    def test_evaluate_observable(self, name: str) -> None:
        env = _get_env()
        physics = env.physics
        for hand in [env.task.right_hand, env.task.left_hand]:
            observable = getattr(hand.observables, name)
            observation = observable(physics)
            self.assertIsInstance(observation, (float, np.ndarray))


class ShadowHandVelocityControlTest(parameterized.TestCase):
    """Velocity-control mode (actions are joint velocities)."""

    def _hand_and_physics(self, **kwargs):
        hand = shadow_hand.ShadowHand(velocity_control=True, **kwargs)
        physics = mjcf.Physics.from_mjcf_model(hand.mjcf_model)
        hand.initialize_episode(physics, np.random.RandomState(0))
        return hand, physics

    def test_position_mode_is_the_default(self) -> None:
        hand = shadow_hand.ShadowHand()
        self.assertFalse(hand.velocity_control)
        self.assertEqual({a.tag for a in hand.actuators}, {"position"})

    @parameterized.parameters(True, False)
    def test_actuators_are_unlimited_motors(self, reduced_action_space: bool) -> None:
        hand, physics = self._hand_and_physics(reduced_action_space=reduced_action_space)
        position_hand = shadow_hand.ShadowHand(reduced_action_space=reduced_action_space)
        self.assertEqual(
            [a.name for a in hand.actuators], [a.name for a in position_hand.actuators]
        )
        self.assertEqual({a.tag for a in hand.actuators}, {"motor"})
        bound = physics.bind(hand.actuators)
        np.testing.assert_array_equal(bound.ctrllimited, 0)
        np.testing.assert_array_equal(bound.gainprm[:, 0], 1.0)
        np.testing.assert_array_equal(bound.biasprm[:, :3], 0.0)
        np.testing.assert_array_equal(bound.forcelimited, 1)

    @parameterized.parameters(HandSide.RIGHT, HandSide.LEFT)
    def test_action_spec_is_max_speeds(self, side: HandSide) -> None:
        hand, physics = self._hand_and_physics(side=side, reduced_action_space=True)
        spec = hand.action_spec(physics)
        max_speed = hand.velocity_max_speeds
        np.testing.assert_array_equal(spec.minimum, -max_speed)
        np.testing.assert_array_equal(spec.maximum, max_speed)
        position_hand = shadow_hand.ShadowHand(side=side, reduced_action_space=True)
        position_physics = mjcf.Physics.from_mjcf_model(position_hand.mjcf_model)
        self.assertEqual(spec.name, position_hand.action_spec(position_physics).name)
        names = [a.name for a in hand.actuators]
        self.assertEqual(max_speed[names.index(hand._prefix + "A_FFJ0")], 6.0)
        self.assertEqual(max_speed[names.index("forearm_tx")], 0.3)
        self.assertEqual(max_speed[names.index("forearm_ty")], 0.2)

    def test_velocity_kp_is_on_knuckles_wrist_and_forearm_only(self) -> None:
        hand, _ = self._hand_and_physics(reduced_action_space=True)
        names = [a.name.replace(hand._prefix, "") for a in hand.actuators]
        expected = {"A_FFJ3": 0.04, "A_MFJ3": 0.04, "A_RFJ3": 0.04, "A_LFJ3": 0.04,
                    "A_WRJ1": 0.6, "forearm_tx": 70.0, "forearm_ty": 70.0}
        kp = hand._velocity_controller.kp
        for i, name in enumerate(names):
            self.assertEqual(kp[i], expected.get(name, 0.0), name)

    def test_feedforward_gains_come_from_the_model(self) -> None:
        hand, physics = self._hand_and_physics(reduced_action_space=True)
        c = hand._velocity_controller
        names = [a.name for a in hand.actuators]
        for name in names:
            i = names.index(name)
            act = hand.actuators[i]
            if act.joint is not None:
                joint = physics.bind(act.joint)
                self.assertAlmostEqual(c.kv[i], float(np.ravel(joint.damping)[0]))
                self.assertAlmostEqual(c.ks[i], float(np.ravel(joint.frictionloss)[0]))
        self.assertAlmostEqual(c.kv[names.index("rh_A_FFJ0")], 0.025)
        self.assertAlmostEqual(c.ks[names.index("rh_A_FFJ0")], 0.01)
        self.assertEqual(c.kp[names.index("forearm_tx")], 70.0)
        self.assertEqual(c.kp[names.index("rh_A_FFJ3")], 0.04)
        self.assertEqual(c.kp[names.index("rh_A_FFJ0")], 0.0)

    def test_force_law(self) -> None:
        hand, physics = self._hand_and_physics(reduced_action_space=True)
        c = hand._velocity_controller
        rng = np.random.RandomState(1)
        target = rng.uniform(-1, 1, len(hand.actuators)) * hand.velocity_max_speeds
        velocity = rng.uniform(-0.5, 0.5, physics.model.nv)
        physics.data.qvel[:] = velocity
        hand.apply_action(physics, target, rng)
        hand.before_substep(physics, rng)
        actual = c.transmission @ velocity[c.dof_ids]
        expected = np.clip(
            c.kp * (target - actual) + c.kv * target + c.ks * np.sign(target),
            c.force_min,
            c.force_max,
        )
        np.testing.assert_allclose(physics.data.ctrl[c.ctrl_ids], expected)

    def test_tendon_velocity_is_sum_of_its_joints(self) -> None:
        hand, physics = self._hand_and_physics(reduced_action_space=True)
        c = hand._velocity_controller
        names = [a.name for a in hand.actuators]
        i = names.index("rh_A_FFJ0")
        j1 = physics.bind(mjcf_utils_find(hand, "rh_FFJ1")).dofadr
        j2 = physics.bind(mjcf_utils_find(hand, "rh_FFJ2")).dofadr
        physics.data.qvel[:] = 0.0
        physics.data.qvel[int(np.ravel(j1)[0])] = 0.3
        physics.data.qvel[int(np.ravel(j2)[0])] = 0.2
        velocity = c.transmission @ physics.data.qvel[c.dof_ids]
        self.assertAlmostEqual(velocity[i], 0.5)

    def test_zero_action_holds_still_after_reset(self) -> None:
        hand, physics = self._hand_and_physics()
        hand.before_substep(physics, np.random.RandomState(0))
        np.testing.assert_array_equal(physics.data.ctrl, 0.0)

    def test_unsupported_forearm_dof_raises(self) -> None:
        with self.assertRaises(ValueError):
            shadow_hand.ShadowHand(
                velocity_control=True, forearm_dofs=("forearm_tx", "forearm_pitch")
            )

    def test_task_steps_in_velocity_mode(self) -> None:
        task = base_task.PianoTask(arena=stage.Stage(), velocity_control=True)
        env = composer.Environment(task=task, time_limit=0.5)
        spec = env.action_spec()
        rng = np.random.RandomState(0)
        timestep = env.reset()
        while not timestep.last():
            timestep = env.step(rng.uniform(spec.minimum, spec.maximum))
        self.assertTrue(np.isfinite(env.physics.data.qpos).all())


def mjcf_utils_find(hand, name):
    return hand.mjcf_model.find("joint", name)


if __name__ == "__main__":
    absltest.main()
