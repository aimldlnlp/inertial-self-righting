"""Load the primitive model and configure internal joint locks."""

from pathlib import Path
import mujoco
import numpy as np

JOINTS = ("spine_pitch", "spine_yaw", "tail_pitch")
ACTIVE = {"M0": (False, False, False), "M1": (True, True, False),
          "M2": (False, False, True), "M3": (True, True, True)}


def load_model(path: Path, variant: str = "M3") -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a model and set equality locks for a named variant."""
    active = ACTIVE[variant]
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    for joint, enabled in zip(JOINTS, active, strict=True):
        lock = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"lock_{joint}")
        if lock < 0:
            raise ValueError(f"Missing lock for {joint}")
        data.eq_active[lock] = not enabled
    mujoco.mj_forward(model, data)
    return model, data


def mask_action(action: np.ndarray, variant: str) -> np.ndarray:
    """Zero commands for locked joints."""
    values = np.asarray(action, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected three finite actuator commands")
    return values * np.asarray(ACTIVE[variant], dtype=float)
