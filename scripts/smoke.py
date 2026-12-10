"""Run a minimal headless free-fall smoke test."""

import mujoco
import numpy as np


def run_smoke() -> tuple[float, float]:
    """Step a free sphere and return final simulation time and height."""
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size="0.1" mass="1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    initial_height = float(data.qpos[2])
    for _ in range(20):
        previous_time = data.time
        mujoco.mj_step(model, data)
        if data.time <= previous_time or not np.isfinite(data.qpos).all():
            raise RuntimeError("Invalid simulation state or time")
    height = float(data.qpos[2])
    if height >= initial_height:
        raise RuntimeError("Free body did not fall")
    return float(data.time), height


if __name__ == "__main__":
    print("time_s, height_m =", run_smoke())
