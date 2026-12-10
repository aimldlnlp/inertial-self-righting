import numpy as np
import pytest

from felis0.env import FelisRightingEnv


def test_initial_angular_velocity_is_reproducible_and_defines_momentum_reference():
    env = FelisRightingEnv()
    options = {'angular_velocity_local_rad_s': [0., .25, 0.]}
    obs1, info = env.reset(seed=2026, options=options)
    qpos, qvel, h0 = env.data.qpos.copy(), env.data.qvel.copy(), env.h0.copy()
    root_dof = int(env.model.joint('root_free').dofadr[0])
    np.testing.assert_allclose(qvel[root_dof+3:root_dof+6], [0., .25, 0.])
    assert np.linalg.norm(h0) > 0
    assert info['angular_velocity_local_rad_s'] == [0., .25, 0.]
    obs2, _ = env.reset(seed=2026, options=options)
    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(qpos, env.data.qpos)
    np.testing.assert_array_equal(qvel, env.data.qvel)
    np.testing.assert_array_equal(h0, env.h0)
    env.close()


@pytest.mark.parametrize('omega', [[0., 3., 0.], [0., float('nan'), 0.], [0., 1.]])
def test_invalid_initial_angular_velocity_is_rejected(omega):
    env = FelisRightingEnv()
    with pytest.raises(ValueError):
        env.reset(options={'angular_velocity_local_rad_s': omega})
    env.close()
