"""Headless stepping and independently checked angular momentum."""

from dataclasses import dataclass
import copy
import mujoco
import numpy as np
from felis0.control import pd_torque


@dataclass(frozen=True)
class ContactBracket:
    """Last clean state and first detected floor-contact state."""

    pre_time: float
    event_time: float
    pre_qpos: np.ndarray
    pre_qvel: np.ndarray
    floor_geoms: tuple[str, ...]
    pre_integration_state: np.ndarray


FEET = frozenset({"foot_fl", "foot_fr", "foot_rl", "foot_rr"})
CONTACT_CLEARANCE_MARGIN_M = 0.005


def classify_contact(possible_events: list[tuple[str, ...]]) -> str:
    """Classify all plausible event geom sets conservatively."""
    if not possible_events or any(not event for event in possible_events):
        return "AMBIGUOUS"
    classes = set()
    for event in possible_events:
        feet = bool(FEET.intersection(event))
        other = bool(set(event) - FEET)
        classes.add("MIXED" if feet and other else "FEET_ONLY" if feet else "NON_FEET")
    return classes.pop() if len(classes) == 1 else "AMBIGUOUS"


def refine_contact(model: mujoco.MjModel, bracket: ContactBracket, targets: np.ndarray,
                   variant: str, levels: int = 4) -> dict:
    """Replay from a full clean integration state with a fixed target and smaller dt."""
    if not 1 <= levels <= 4:
        raise ValueError("levels must be between 1 and 4")
    original_dt = bracket.event_time - bracket.pre_time
    outcomes = [bracket.floor_geoms]
    intervals = [(bracket.pre_time, bracket.event_time)]
    clearances = []
    for level in range(1, levels + 1):
        refined_model = copy.copy(model)
        refined_model.opt.timestep = original_dt / (2**level)
        data = mujoco.MjData(refined_model)
        mujoco.mj_setState(refined_model, data, bracket.pre_integration_state,
                           mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(refined_model, data)
        found = step_until_contact(refined_model, data, targets, variant, 2**level)
        if found is None:
            outcomes.append(())
            break
        outcomes.append(found.floor_geoms)
        intervals.append((found.pre_time, found.event_time))
        clearances.append(floor_clearances(refined_model, data))
    classification = classify_contact(outcomes)
    if classification == "MIXED":
        classification = "AMBIGUOUS"
    if classification in ("FEET_ONLY", "NON_FEET"):
        for clearance in clearances:
            other = (set(clearance) - FEET) if classification == "FEET_ONLY" else FEET
            if min(clearance[name] for name in other) <= CONTACT_CLEARANCE_MARGIN_M:
                classification = "AMBIGUOUS"
                break
    # Numerical classification is sampled, not a continuous-contact proof.
    return {"classification": classification, "possible_events": outcomes,
            "brackets": intervals, "event_clearances_m": clearances,
            "clearance_margin_m": CONTACT_CLEARANCE_MARGIN_M,
            "resolution_s": original_dt / (2**len(clearances))}


def independent_angular_momentum(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Angular momentum about robot CoM in world coordinates."""
    root = model.body("front_torso").id
    com = data.subtree_com[root].copy()
    result = np.zeros(3)
    for body in range(1, model.nbody):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
        omega = velocity[:3]
        com_velocity = velocity[3:] + np.cross(omega, data.xipos[body] - data.xpos[body])
        rotation = data.ximat[body].reshape(3, 3)
        inertia = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
        result += inertia @ omega + np.cross(data.xipos[body] - com, model.body_mass[body] * com_velocity)
    return result


def floor_clearances(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    """Return signed vertical clearance for each primitive over a horizontal plane."""
    floor = model.geom("floor").id
    floor_z = data.geom_xpos[floor, 2]
    result = {}
    for geom in range(model.ngeom):
        if geom == floor:
            continue
        size = model.geom_size[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        geom_type = model.geom_type[geom]
        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + size[1] * abs(rotation[2, 2])
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.dot(np.abs(rotation[2]), size)
        else:
            raise ValueError("Unsupported robot geom")
        result[model.geom(geom).name] = float(data.geom_xpos[geom, 2] - extent - floor_z)
    return result


def _check_self_contact(model: mujoco.MjModel, data: mujoco.MjData, floor: int) -> None:
    pairs = sorted({tuple(sorted((model.geom(c.geom1).name, model.geom(c.geom2).name)))
                    for c in data.contact if floor not in (c.geom1, c.geom2) and c.dist <= 0})
    if pairs:
        raise RuntimeError(f"Unexpected self-contact at {data.time:.9f} s: {pairs}")


def step_until_contact(model: mujoco.MjModel, data: mujoco.MjData,
                       targets: np.ndarray, variant: str,
                       substeps: int) -> ContactBracket | None:
    """Advance substeps and stop at the first detected geometric floor contact."""
    if substeps < 0:
        raise ValueError("substeps must be nonnegative")
    if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
        raise ValueError("External applied forces are not allowed")
    mujoco.mj_forward(model, data)
    for _ in range(substeps):
        if min(floor_clearances(model, data).values()) <= 0:
            raise ValueError("Step starts in floor contact")
        floor = model.geom("floor").id
        _check_self_contact(model, data, floor)
        if any(floor in (c.geom1, c.geom2) and c.efc_address >= 0 for c in data.contact):
            raise RuntimeError("Floor constraint active before geometric contact")
        pre_time, pre_qpos, pre_qvel = data.time, data.qpos.copy(), data.qvel.copy()
        state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        warnings = [w.number for w in data.warning]
        data.ctrl[:] = pd_torque(model, data, targets, variant)
        mujoco.mj_step(model, data)
        if (data.time <= pre_time or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()
                or any(w.number > old for w, old in zip(data.warning, warnings))):
            raise RuntimeError("Invalid simulation state or MuJoCo warning")
        mujoco.mj_forward(model, data)
        _check_self_contact(model, data, floor)
        clearance = floor_clearances(model, data)
        touched = tuple(sorted(name for name, distance in clearance.items() if distance <= 0))
        if touched:
            detected = {model.geom(c.geom2 if c.geom1 == floor else c.geom1).name
                        for c in data.contact if floor in (c.geom1, c.geom2) and c.dist <= 0}
            if set(touched) != detected:
                raise RuntimeError("Floor clearance and contact detection disagree")
            return ContactBracket(pre_time, data.time, pre_qpos, pre_qvel, touched, state)
    return None
