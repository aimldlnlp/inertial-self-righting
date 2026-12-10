"""Bounded joint position control."""

import mujoco
import numpy as np

from felis0.model import ACTIVE, JOINTS

KP = np.array([25.0, 25.0, 8.0])
KD = np.array([1.5, 1.5, 0.4])
TORQUE_LIMIT = np.array([8.0, 8.0, 2.0])
JOINT_LIMIT = np.array([1.0472, 1.0472, 1.5708])


def validate_config(model: mujoco.MjModel, config: dict) -> None:
    """Reject configuration that disagrees with the implemented controller or MJCF."""
    for i, name in enumerate(JOINTS):
        values = config["actuators"][name]
        expected = [JOINT_LIMIT[i], KP[i], KD[i], TORQUE_LIMIT[i]]
        supplied = [values["limit_rad"], values["kp"], values["kd"], values["torque_nm"]]
        if not np.allclose(supplied, expected, rtol=0, atol=1e-12):
            raise ValueError(f"Controller configuration mismatch for {name}")
        if not np.allclose(model.actuator_ctrlrange[model.actuator(f"motor_{name}").id],
                           [-TORQUE_LIMIT[i], TORQUE_LIMIT[i]]):
            raise ValueError(f"MJCF actuator range mismatch for {name}")
        actuator = model.actuator(f"motor_{name}").id
        if (not model.actuator_ctrllimited[actuator]
                or not model.actuator_forcelimited[actuator]
                or not np.allclose(model.actuator_forcerange[actuator], [-TORQUE_LIMIT[i], TORQUE_LIMIT[i]])
                or model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
                or model.actuator_trnid[actuator, 0] != model.joint(name).id
                or not np.allclose(model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0])):
            raise ValueError(f"MJCF actuator transmission or force range mismatch for {name}")
        if not np.allclose(model.jnt_range[model.joint(name).id], [-JOINT_LIMIT[i], JOINT_LIMIT[i]]):
            raise ValueError(f"MJCF joint range mismatch for {name}")
    physics = config["physics"]
    if (not np.isclose(model.opt.timestep, physics["timestep_s"])
            or not np.allclose(model.opt.gravity, physics["gravity_m_s2"])
            or physics["integrator"] != "implicitfast"
            or model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            or not np.isclose(physics["control_interval_s"], .01)):
        raise ValueError("Physics configuration mismatch")


def pd_torque(model: mujoco.MjModel, data: mujoco.MjData,
              target: np.ndarray, variant: str) -> np.ndarray:
    """Calculate bounded motor commands for physical joint targets."""
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Expected three finite targets")
    ids = [model.joint(name).id for name in JOINTS]
    position = data.qpos[model.jnt_qposadr[ids]]
    velocity = data.qvel[model.jnt_dofadr[ids]]
    command = KP * (np.clip(target, -JOINT_LIMIT, JOINT_LIMIT) - position) - KD * velocity
    bounded = np.clip(command, -TORQUE_LIMIT, TORQUE_LIMIT) * np.asarray(ACTIVE[variant])
    output = np.zeros(model.nu)
    for name, torque in zip(JOINTS, bounded, strict=True):
        output[model.actuator(f"motor_{name}").id] = torque
    return output
