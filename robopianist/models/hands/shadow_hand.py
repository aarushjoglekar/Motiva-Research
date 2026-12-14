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

"""Shadow hand composer class."""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from dm_control import composer, mjcf
from dm_control.composer.observation import observable
from dm_env import specs
from mujoco_utils import mjcf_utils, physics_utils, spec_utils, types

from robopianist.models.hands import base
from robopianist.models.hands import shadow_hand_constants as consts


@dataclass(frozen=True)
class Dof:
    """Forearm degree of freedom."""

    joint_type: str
    axis: Tuple[int, int, int]
    stiffness: float
    joint_range: Tuple[float, float]
    reflect: bool = False


_FOREARM_DOFS: Dict[str, Dof] = {
    "forearm_tx": Dof(
        joint_type="slide",
        axis=(-1, 0, 0),
        stiffness=300,
        # Note this is a dummy range, it will be set to the piano's length at task
        # initialization, see `robopianist/suite/tasks/base.py`.
        joint_range=(-1, 1),
    ),
    "forearm_ty": Dof(
        joint_type="slide", axis=(0, 0, 1), stiffness=300, joint_range=(0.0, 0.06)
    ),
    "forearm_tz": Dof(
        joint_type="slide", axis=(0, 1, 0), stiffness=1000, joint_range=(-0.04, 0.0)
    ),
    "forearm_roll": Dof(
        joint_type="hinge", axis=(0, 0, 1), stiffness=300, joint_range=(-0.25, 0.25)
    ),
    "forearm_pitch": Dof(
        joint_type="hinge", axis=(1, 0, 0), stiffness=50, joint_range=(0, 0.15)
    ),
    "forearm_yaw": Dof(
        joint_type="hinge",
        axis=(0, -1, 0),
        stiffness=300,
        joint_range=(-0.25, 0.25),
        reflect=True,
    ),
}

_RESTRICTED_WRJ2_RANGE: Tuple[float, float] = (-0.174533, 0.174533)

_REDUCED_ACTION_SPACE_EXCLUDED_DOFS: Tuple[str, ...] = (
    "A_THJ5",
    "A_THJ1",
    "A_LFJ5",
)

_REDUCED_THUMB_RANGE: Tuple[float, float] = (0.0, 0.698132)

_FINGERTIP_OFFSET = 0.026
_THUMBTIP_OFFSET = 0.0275

_VELOCITY_MAX_SPEED: Dict[str, float] = {
    "A_WRJ2": 2.0,
    "A_WRJ1": 3.4,
    "A_THJ5": 4.0,
    "A_THJ4": 4.0,
    "A_THJ3": 2.0,
    "A_THJ2": 4.0,
    "A_THJ1": 3.0,
    "A_FFJ4": 2.0,
    "A_FFJ3": 4.0,
    "A_FFJ0": 6.0,
    "A_MFJ4": 2.0,
    "A_MFJ3": 4.0,
    "A_MFJ0": 6.0,
    "A_RFJ4": 2.0,
    "A_RFJ3": 4.0,
    "A_RFJ0": 6.0,
    "A_LFJ5": 4.0,
    "A_LFJ4": 2.0,
    "A_LFJ3": 4.0,
    "A_LFJ0": 6.0,
    "forearm_tx": 0.3,
    "forearm_ty": 0.2,
}

_VELOCITY_KP: Dict[str, float] = {
    "A_FFJ3": 0.04,
    "A_MFJ3": 0.04,
    "A_RFJ3": 0.04,
    "A_LFJ3": 0.04,
    "A_WRJ1": 0.6,
    "forearm_tx": 70.0,
    "forearm_ty": 70.0,
}

_VELOCITY_FOREARM_FORCERANGE: Dict[str, Tuple[float, float]] = {
    "forearm_tx": (-50.0, 50.0),
    "forearm_ty": (-50.0, 50.0),
}


@dataclass(frozen=True)
class _VelocityController:
    ctrl_ids: np.ndarray
    dof_ids: np.ndarray
    transmission: np.ndarray  # (n_actuators, n_dofs): actuator velocity = T @ qvel.
    kp: np.ndarray
    kv: np.ndarray
    ks: np.ndarray
    force_min: np.ndarray
    force_max: np.ndarray


def _scalar(x, cast=float):
    return cast(np.ravel(x)[0])


# Which dofs to add to the forearm.
_DEFAULT_FOREARM_DOFS = ("forearm_tx", "forearm_ty")


class ShadowHand(base.Hand):
    """A Shadow Hand E3M5."""

    def _build(
        self,
        name: Optional[str] = None,
        side: base.HandSide = base.HandSide.RIGHT,
        primitive_fingertip_collisions: bool = False,
        restrict_wrist_yaw_range: bool = False,
        reduced_action_space: bool = False,
        forearm_dofs: Sequence[str] = _DEFAULT_FOREARM_DOFS,
        velocity_control: bool = False,
    ) -> None:
        """Initializes a ShadowHand.

        Args:
            name: Name of the hand. Used as a prefix in the MJCF name attributes.
            side: Which side (left or right) to model.
            primitive_fingertip_collisions: Whether to use capsule approximations for
                the fingertip colliders or the true meshes. Using primitive colliders
                speeds up the simulation.
            restrict_wrist_yaw_range: Whether to restrict the range of the wrist yaw
                joint.
            reduced_action_space: Whether to use a reduced action space.
            forearm_dofs: Which dofs to add to the forearm.
            velocity_control: If True, actions are joint velocities: every actuator
                becomes a motor driven by a velocity controller each physics substep.
                If False (default), actions are joint position targets for MuJoCo
                position actuators, exactly as in the original RoboPianist.
        """
        if side == base.HandSide.RIGHT:
            self._prefix = "rh_"
            xml_file = consts.RIGHT_SHADOW_HAND_XML
        elif side == base.HandSide.LEFT:
            self._prefix = "lh_"
            xml_file = consts.LEFT_SHADOW_HAND_XML
        name = name or self._prefix + "shadow_hand"

        self._hand_side = side
        self._mjcf_root = mjcf.from_path(str(xml_file))
        self._mjcf_root.model = name
        self._n_forearm_dofs = 0
        self._reduce_action_space = reduced_action_space
        self._forearm_dofs = forearm_dofs
        self._velocity_control = velocity_control
        self._velocity_controller: Optional[_VelocityController] = None
        self._velocity_target: Optional[np.ndarray] = None

        if restrict_wrist_yaw_range:
            joint = mjcf_utils.safe_find(
                self._mjcf_root, "joint", self._prefix + "WRJ2"
            )
            joint.range = _RESTRICTED_WRJ2_RANGE
            actuator = mjcf_utils.safe_find(
                self._mjcf_root, "actuator", self._prefix + "A_WRJ2"
            )
            actuator.ctrlrange = _RESTRICTED_WRJ2_RANGE

        if velocity_control:
            self._convert_actuators_to_motors()

        # Important: call before parsing.
        self._add_dofs()

        self._parse_mjcf_elements()
        self._add_mjcf_elements()

        if primitive_fingertip_collisions:
            for geom in self._mjcf_root.find_all("geom"):
                if (
                    geom.dclass.dclass == "plastic_collision"
                    and geom.mesh is not None
                    and geom.mesh.name is not None
                    and geom.mesh.name.endswith("distal_pst")
                ):
                    geom.type = "capsule"

        if velocity_control:
            missing = [
                a.name for a in self._actuators
                if self._actuator_key(a) not in _VELOCITY_MAX_SPEED
            ]
            if missing:
                raise ValueError(
                    f"Velocity control has no max speed for actuators {missing}. "
                    "Add them to _VELOCITY_MAX_SPEED in shadow_hand.py."
                )

        self._action_spec = None

    def _build_observables(self) -> "ShadowHandObservables":
        return ShadowHandObservables(self)

    def _parse_mjcf_elements(self) -> None:
        joints = mjcf_utils.safe_find_all(self._mjcf_root, "joint")
        actuators = mjcf_utils.safe_find_all(self._mjcf_root, "actuator")
        if self._reduce_action_space:
            # Disable some actuators.
            for act_name in _REDUCED_ACTION_SPACE_EXCLUDED_DOFS:
                act = [a for a in actuators if a.name == self._prefix + act_name][0]
                actuators.remove(act)
                act.remove()
                jnt = [j for j in joints if j.name == self._prefix + act_name[2:]][0]
                joints.remove(jnt)
                jnt.remove()
            # Reduce THJ2 range.
            joint = mjcf_utils.safe_find(
                self._mjcf_root, "joint", self._prefix + "THJ2"
            )
            joint.range = _REDUCED_THUMB_RANGE
            actuator = mjcf_utils.safe_find(
                self._mjcf_root, "actuator", self._prefix + "A_THJ2"
            )
            actuator.ctrlrange = _REDUCED_THUMB_RANGE
            # Store indices of joints associated with disabled actuators.
            names = [self._prefix + n[2:] for n in _REDUCED_ACTION_SPACE_EXCLUDED_DOFS]
            self._disabled_idxs = [i for i, j in enumerate(joints) if j.name in names]
        self._joints = tuple(joints)
        self._actuators = tuple(actuators)

        # Remove "grasp_site".
        if self._hand_side == base.HandSide.RIGHT:
            mjcf_utils.safe_find(self._mjcf_root, "site", "grasp_site").remove()

    def _add_mjcf_elements(self) -> None:
        # Add sites to the tips of the fingers.
        fingertip_sites = []
        for tip_name in consts.FINGERTIP_BODIES:
            tip_elem = mjcf_utils.safe_find(
                self._mjcf_root, "body", self._prefix + tip_name
            )
            offset = _THUMBTIP_OFFSET if tip_name == "thdistal" else _FINGERTIP_OFFSET
            tip_site = tip_elem.add(
                "site",
                name=tip_name + "_site",
                pos=(0.0, 0.0, offset),
                type="sphere",
                size=(0.004,),
                group=composer.SENSOR_SITES_GROUP,
            )
            fingertip_sites.append(tip_site)
        self._fingertip_sites = tuple(fingertip_sites)

        # Add joint torque sensors.
        joint_torque_sensors = []
        for joint_elem in self._joints:
            site_elem = joint_elem.parent.add(
                "site",
                name=joint_elem.name + "_site",
                size=(0.001, 0.001, 0.001),
                type="box",
                rgba=(0, 1, 0, 1),
                group=composer.SENSOR_SITES_GROUP,
            )
            torque_sensor_elem = joint_elem.root.sensor.add(
                "torque",
                site=site_elem,
                name=joint_elem.name + "_torque",
            )
            joint_torque_sensors.append(torque_sensor_elem)
        self._joint_torque_sensors = tuple(joint_torque_sensors)

        # Add velocity and force sensors to the actuators.
        actuator_velocity_sensors = []
        actuator_force_sensors = []
        for actuator_elem in self._actuators:
            velocity_sensor_elem = self._mjcf_root.sensor.add(
                "actuatorvel",
                actuator=actuator_elem,
                name=actuator_elem.name + "_velocity",
            )
            actuator_velocity_sensors.append(velocity_sensor_elem)

            force_sensor_elem = self._mjcf_root.sensor.add(
                "actuatorfrc",
                actuator=actuator_elem,
                name=actuator_elem.name + "_force",
            )
            actuator_force_sensors.append(force_sensor_elem)
        self._actuator_velocity_sensors = tuple(actuator_velocity_sensors)
        self._actuator_force_sensors = tuple(actuator_force_sensors)

        # Add touch sensors to the fingertips.
        fingertip_touch_sensors = []
        for tip_name in consts.FINGERTIP_BODIES:
            tip_elem = mjcf_utils.safe_find(
                self._mjcf_root, "body", self._prefix + tip_name
            )
            offset = _THUMBTIP_OFFSET if tip_name == "thdistal" else _FINGERTIP_OFFSET
            touch_site = tip_elem.add(
                "site",
                name=tip_name + "_touch_site",
                pos=(0.0, 0.0, offset),
                type="sphere",
                size=(0.01,),
                group=composer.SENSOR_SITES_GROUP,
                rgba=(0, 1, 0, 0.6),
            )
            touch_sensor = self._mjcf_root.sensor.add(
                "touch",
                site=touch_site,
                name=tip_name + "_touch",
            )
            fingertip_touch_sensors.append(touch_sensor)
        self._fingertip_touch_sensors = tuple(fingertip_touch_sensors)

    def _add_dofs(self) -> None:
        """Add forearm degrees of freedom."""

        def _maybe_reflect_axis(
            axis: Sequence[float], reflect: bool
        ) -> Sequence[float]:
            if self._hand_side == base.HandSide.LEFT and reflect:
                return tuple([-a for a in axis])
            return axis

        for dof_name in self._forearm_dofs:
            if dof_name not in _FOREARM_DOFS:
                raise ValueError(
                    f"Invalid forearm DOF: {dof_name}. Valid DOFs are: "
                    f"{_FOREARM_DOFS}."
                )

            dof = _FOREARM_DOFS[dof_name]

            joint = self.root_body.add(
                "joint",
                type=dof.joint_type,
                name=dof_name,
                axis=_maybe_reflect_axis(dof.axis, dof.reflect),
                range=dof.joint_range,
            )

            joint.damping = physics_utils.get_critical_damping_from_stiffness(
                dof.stiffness, joint.full_identifier, self.mjcf_model
            )

            if self._velocity_control:
                if dof_name not in _VELOCITY_FOREARM_FORCERANGE:
                    raise ValueError(
                        f"Velocity control does not support forearm dof {dof_name}."
                    )
                self._mjcf_root.actuator.add(
                    "motor",
                    name=dof_name,
                    joint=joint,
                    ctrllimited=False,
                    forcerange=_VELOCITY_FOREARM_FORCERANGE[dof_name],
                )
            else:
                self._mjcf_root.actuator.add(
                    "position",
                    name=dof_name,
                    joint=joint,
                    ctrlrange=dof.joint_range,
                    kp=dof.stiffness,
                )

            self._n_forearm_dofs += 1

    def _convert_actuators_to_motors(self) -> None:
        specs_ = []
        for act in list(self._mjcf_root.actuator.all_children()):
            attrs = dict(name=act.name, dclass=act.dclass, ctrllimited=False)
            if act.joint is not None:
                attrs["joint"] = act.joint
            else:
                attrs["tendon"] = act.tendon
            specs_.append(attrs)
            act.remove()
        for attrs in specs_:
            self._mjcf_root.actuator.add("motor", **attrs)

    def _actuator_key(self, actuator: types.MjcfElement) -> str:
        name = actuator.name
        return name[len(self._prefix):] if name.startswith(self._prefix) else name

    def initialize_episode(
        self, physics: mjcf.Physics, random_state: np.random.RandomState
    ) -> None:
        super().initialize_episode(physics, random_state)
        if self._velocity_control:
            self._velocity_controller = self._make_velocity_controller(physics)
            self._velocity_target = np.zeros(len(self._actuators))

    def _make_velocity_controller(self, physics: mjcf.Physics) -> _VelocityController:
        rows = []  # Per actuator: [(dof id, coef), ...].
        kv = np.zeros(len(self._actuators))
        ks = np.zeros(len(self._actuators))
        for i, act in enumerate(self._actuators):
            if act.joint is not None:
                j = physics.bind(act.joint)
                rows.append([(_scalar(j.dofadr, int), 1.0)])
                kv[i] = _scalar(j.damping)
                ks[i] = _scalar(j.frictionloss)
            else:
                tendon = act.tendon
                terms, inv_kv, fric = [], 0.0, 0.0
                for child in tendon.all_children():
                    if child.tag != "joint":
                        continue
                    j = physics.bind(child.joint)
                    coef = float(child.coef if child.coef is not None else 1.0)
                    terms.append((_scalar(j.dofadr, int), coef))
                    inv_kv += coef**2 / _scalar(j.damping)
                    fric = max(fric, _scalar(j.frictionloss) / abs(coef))
                t = physics.bind(tendon)
                rows.append(terms)
                kv[i] = 1.0 / inv_kv + _scalar(t.damping)
                ks[i] = fric + _scalar(t.frictionloss)
        dof_ids = np.array(sorted({d for row in rows for d, _ in row}), dtype=int)
        col = {d: k for k, d in enumerate(dof_ids)}
        transmission = np.zeros((len(rows), len(dof_ids)))
        for i, row in enumerate(rows):
            for d, coef in row:
                transmission[i, col[d]] = coef

        acts = physics.bind(self._actuators)
        limited = acts.forcelimited.astype(bool)
        force_min = np.where(limited, acts.forcerange[:, 0], -np.inf)
        force_max = np.where(limited, acts.forcerange[:, 1], np.inf)
        kp = np.array([self.velocity_kp_gain(self._actuator_key(a)) for a in self._actuators])
        return _VelocityController(
            ctrl_ids=np.asarray(acts.element_id, dtype=int),
            dof_ids=dof_ids,
            transmission=transmission,
            kp=kp,
            kv=kv,
            ks=ks,
            force_min=force_min,
            force_max=force_max,
        )

    def _compute_velocity_forces(self, physics: mjcf.Physics) -> np.ndarray:
        c = self._velocity_controller
        velocity = c.transmission @ physics.data.qvel[c.dof_ids]
        target = self._velocity_target
        force = c.kp * (target - velocity) + c.kv * target + c.ks * np.sign(target)
        return np.clip(force, c.force_min, c.force_max)

    def before_substep(
        self, physics: mjcf.Physics, random_state: np.random.RandomState
    ) -> None:
        """Velocity mode: recomputes the motor forces at every physics substep."""
        del random_state  # Unused.
        if self._velocity_control:
            physics.data.ctrl[self._velocity_controller.ctrl_ids] = (
                self._compute_velocity_forces(physics)
            )

    # Accessors.

    @property
    def velocity_control(self) -> bool:
        return self._velocity_control

    @property
    def velocity_max_speeds(self) -> np.ndarray:
        speeds = []
        for a in self._actuators:
            key = self._actuator_key(a)
            speeds.append(_VELOCITY_MAX_SPEED[key])
        return np.array(speeds)

    def velocity_kp_gain(self, actuator_key: str) -> float:
        return _VELOCITY_KP.get(actuator_key, 0.0)

    @property
    def hand_side(self) -> base.HandSide:
        return self._hand_side

    @property
    def mjcf_model(self) -> types.MjcfRootElement:
        return self._mjcf_root

    @property
    def name(self) -> str:
        return self._mjcf_root.model

    @property
    def n_forearm_dofs(self) -> int:
        return self._n_forearm_dofs

    @composer.cached_property
    def root_body(self) -> types.MjcfElement:
        return mjcf_utils.safe_find(self._mjcf_root, "body", self._prefix + "forearm")

    @composer.cached_property
    def fingertip_bodies(self) -> Sequence[types.MjcfElement]:
        return tuple(
            mjcf_utils.safe_find(self._mjcf_root, "body", self._prefix + name)
            for name in consts.FINGERTIP_BODIES
        )

    @property
    def joints(self) -> Sequence[types.MjcfElement]:
        return self._joints

    @property
    def actuators(self) -> Sequence[types.MjcfElement]:
        return self._actuators

    @property
    def joint_torque_sensors(self) -> Sequence[types.MjcfElement]:
        return self._joint_torque_sensors

    @property
    def fingertip_sites(self) -> Sequence[types.MjcfElement]:
        return self._fingertip_sites

    @property
    def actuator_velocity_sensors(self) -> Sequence[types.MjcfElement]:
        return self._actuator_velocity_sensors

    @property
    def actuator_force_sensors(self) -> Sequence[types.MjcfElement]:
        return self._actuator_force_sensors

    @property
    def fingertip_touch_sensors(self) -> Sequence[types.MjcfElement]:
        return self._fingertip_touch_sensors

    # Action specs.

    def action_spec(self, physics: mjcf.Physics) -> specs.BoundedArray:
        if self._action_spec is None:
            if self._velocity_control:
                max_speed = self.velocity_max_speeds
                self._action_spec = specs.BoundedArray(
                    shape=(len(self.actuators),),
                    dtype=np.float64,
                    minimum=-max_speed,
                    maximum=max_speed,
                    name="\t".join(f"{self.name}{a.name}" for a in self.actuators),
                )
            else:
                self._action_spec = spec_utils.create_action_spec(
                    physics=physics, actuators=self.actuators, prefix=self.name
                )

        return self._action_spec

    def apply_action(
        self,
        physics: mjcf.Physics,
        action: np.ndarray,
        random_state: np.random.RandomState,
    ) -> None:
        del random_state  # Unused.
        if self._velocity_control:
            self._velocity_target = np.array(action, dtype=np.float64) # before_substep converts to forces
        else:
            physics.bind(self.actuators).ctrl = action


class ShadowHandObservables(base.HandObservables):
    """ShadowHand observables."""

    _entity: ShadowHand

    @composer.observable
    def actuators_force(self):
        """Returns the actuator forces."""
        return observable.MJCFFeature("sensordata", self._entity.actuator_force_sensors)

    @composer.observable
    def actuators_velocity(self):
        """Returns the actuator velocities."""
        return observable.MJCFFeature(
            "sensordata", self._entity.actuator_velocity_sensors
        )

    @composer.observable
    def actuators_power(self):
        """Returns the actuator powers."""

        def _get_actuator_power(physics: mjcf.Physics) -> np.ndarray:
            force = physics.bind(self._entity.actuator_force_sensors).sensordata
            velocity = physics.bind(self._entity.actuator_velocity_sensors).sensordata
            return abs(force) * abs(velocity)

        return observable.Generic(raw_observation_callable=_get_actuator_power)

    @composer.observable
    def fingertip_positions(self):
        """Returns the fingertip positions in world coordinates."""

        def _get_fingertip_positions(physics: mjcf.Physics) -> np.ndarray:
            return physics.bind(self._entity.fingertip_sites).xpos.ravel()

        return observable.Generic(raw_observation_callable=_get_fingertip_positions)

    @composer.observable
    def fingertip_force(self):
        """Returns for each finger, the sum of forces felt at the fingertip."""

        def _get_fingertip_force(physics: mjcf.Physics) -> np.ndarray:
            return physics.bind(self._entity.fingertip_touch_sensors).sensordata

        return observable.Generic(raw_observation_callable=_get_fingertip_force)
