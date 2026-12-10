"""Prevent mixing candidates during confirmation."""

import numpy as np
from felis0.verification import confirmed_candidate, touchdown_success, stop_unproductive_search


def test_search_stop_uses_frozen_seed_after_40():
    assert not stop_unproductive_search(39, 5.0, None)
    assert stop_unproductive_search(40, 5.0, None)
    assert stop_unproductive_search(40, 5.0, 5.0)
    assert not stop_unproductive_search(40, 5.0, 4.9)


def test_confirmation_requires_same_parameters_height_and_both_timesteps() -> None:
    candidate = {"params": [1, 2], "height_m": 6.0, "success": True,
                 "model_sha256": "model", "config_sha256": "config", "scenario": "drop",
                 "source_sha256": "source", "initial_state_sha256": "state"}
    checks = [dict(candidate, dt_s=.002), dict(candidate, dt_s=.001), dict(candidate, dt_s=.0005)]
    assert confirmed_candidate(candidate, checks)
    assert not confirmed_candidate(candidate, checks[:2])
    assert not confirmed_candidate(candidate, checks[:1])
    checks[1]["params"] = [1, 3]
    assert not confirmed_candidate(candidate, checks)
    checks[1]["params"] = candidate["params"]
    checks[1]["height_m"] = 3
    assert not confirmed_candidate(candidate, checks)
    checks[1]["height_m"] = 6.0
    checks[1]["model_sha256"] = "different"
    assert not confirmed_candidate(candidate, checks)
    checks[1]["model_sha256"] = "model"
    checks[1]["initial_state_sha256"] = "different"
    assert not confirmed_candidate(candidate, checks)
    checks[1]["initial_state_sha256"] = "state"
    checks[1]["source_sha256"] = "different"
    assert not confirmed_candidate(candidate, checks)


def test_touchdown_boundaries_and_ambiguous_contact():
    args = dict(drop=True, failure=None, contact_class="FEET_ONLY", tilts=[25, 25],
                speeds=[2, 2], joints=[np.deg2rad(30), 0, np.deg2rad(45)], drift=.009, torque_ok=True)
    assert touchdown_success(**args)
    for change in ({"tilts": [25.001, 0]}, {"speeds": [0, 2.001]},
                   {"joints": [0, 0, np.deg2rad(45.001)]}, {"drift": .01},
                   {"contact_class": "AMBIGUOUS"}, {"failure": "contact"}, {"torque_ok": False}):
        assert not touchdown_success(**(args | change))
