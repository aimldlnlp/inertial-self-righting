"""Progress milestones do not mistake a brief crossing for a held target."""
import numpy as np
import pytest
from felis0.metrics import orientation_progress


def test_threshold_requires_both_torsos_and_tracks_transient_crossing():
    result = orientation_progress(np.arange(5.), np.array([
        [180, 180], [24, 26], [24, 25], [26, 24], [20, 24]
    ]))
    assert result["first_reached_s"]["25"] == 2.
    assert result["held_through_last_sample_from_s"]["25"] == 4.
    assert result["first_reached_s"]["10"] is None
    assert result["net_worst_tilt_reduction_deg"] == 156.


def test_rejects_unsynchronized_trace():
    with pytest.raises(ValueError):
        orientation_progress(np.array([0, 0]), np.zeros((2, 2)))
