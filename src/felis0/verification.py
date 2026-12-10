"""Shared touchdown and fixed-candidate confirmation checks."""

import numpy as np


def stop_unproductive_search(evaluations: int, seed_score: float, best_score: float | None) -> bool:
    """Stop after 40 evaluations without a strict improvement over the frozen seed."""
    return evaluations >= 40 and (best_score is None or best_score >= seed_score)


def touchdown_success(*, drop, failure, contact_class, tilts, speeds, joints, drift, torque_ok):
    """Apply the frozen first-contact predicate to a synchronized clean state."""
    metrics = np.asarray([*tilts, *speeds, *joints, drift], dtype=float)
    if len(tilts) != 2 or len(speeds) != 2 or len(joints) != 3 or not np.isfinite(metrics).all():
        return False
    return bool(drop and failure is None and torque_ok and contact_class == "FEET_ONLY"
                and max(tilts) <= 25 and max(speeds) <= 2
                and max(abs(joints[0]), abs(joints[1])) <= np.deg2rad(30)
                and abs(joints[2]) <= np.deg2rad(45) and 0 <= drift < 0.01)

def confirmed_candidate(candidate: dict, confirmations: list[dict]) -> bool:
    """Require the same candidate to succeed at all three frozen timesteps."""
    if not candidate.get("success") or not confirmations:
        return False
    timesteps = {round(result.get("dt_s", -1), 7) for result in confirmations}
    identity = ("params", "height_m", "model_sha256", "config_sha256", "scenario",
                "initial_state_sha256", "source_sha256")
    if any(key not in candidate for key in identity):
        return False
    return ({0.002, 0.001, 0.0005} <= timesteps and all(
        result.get("success") and result.get("params") == candidate.get("params")
        and all(result.get(key) == candidate[key] for key in identity)
        for result in confirmations))
