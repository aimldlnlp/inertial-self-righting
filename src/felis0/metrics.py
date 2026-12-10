"""Progressive orientation metrics independent of touchdown classification."""

import numpy as np

MILESTONES_DEG = (90, 60, 45, 25, 10)
SENSITIVITY_DEG = (10, 15, 25, 30, 45, 60, 90)


def orientation_progress(times: np.ndarray, tilts: np.ndarray) -> dict:
    """Summarize synchronized clean samples, using no interpolation."""
    times, tilts = np.asarray(times), np.asarray(tilts)
    if (times.ndim != 1 or not times.size or tilts.shape != (times.size, 2)
            or not np.isfinite(times).all() or not np.isfinite(tilts).all()
            or np.any(np.diff(times) <= 0) or np.any((tilts < 0) | (tilts > 180))):
        raise ValueError("Expected ordered times and two finite torso tilts per sample")
    worst = tilts.max(axis=1)
    reached, held = {}, {}
    for threshold in MILESTONES_DEG:
        inside = np.flatnonzero(worst <= threshold)
        reached[str(threshold)] = float(times[inside[0]]) if inside.size else None
        outside = np.flatnonzero(worst > threshold)
        first_held = outside[-1] + 1 if outside.size else 0
        held[str(threshold)] = float(times[first_held]) if first_held < len(times) else None
    return {
        "terminal_tilts_deg": tilts[-1].tolist(),
        "worst_terminal_tilt_deg": float(worst[-1]),
        "best_sampled_worst_tilt_deg": float(worst.min()),
        "net_worst_tilt_reduction_deg": float(worst[0] - worst[-1]),
        "net_tilt_reduction_by_torso_deg": (tilts[0] - tilts[-1]).tolist(),
        "first_reached_s": reached,
        "held_through_last_sample_from_s": held,
    }
