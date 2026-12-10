"""Residual reference control around the verified V3 maneuver."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from felis0.env import FelisRightingEnv
from felis0.v3 import reference

EXPERT = [1.0238375194082643, .3852001450475374, .26467477018643487,
          .975, .98, .14108613627265748, .004]
RESIDUAL_LIMIT = np.array([.03, .003, .003])
RESIDUAL_STEP = np.array([.001, .0001, .0001])
TRAIN = [(0., 0.), (.5, 0.), (-.5, 0.)]
VALIDATION = [(0., 0.), (1., 0.), (-1., 0.), (0., 1.), (0., -1.)]
HELD_OUT = [(0., 0.), (1.5, 0.), (-1.5, 0.), (0., 1.5), (0., -1.5)]


class ResidualEnv(gym.Wrapper):
    """Bounded residual reference around the verified expert trajectory."""

    def __init__(self, timestep=.002, random_scenarios=False):
        super().__init__(FelisRightingEnv(timestep=timestep))
        self.action_space = spaces.Box(-1., 1., (3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (40,), dtype=np.float32)
        self.random_scenarios = random_scenarios

    def _obs(self, obs):
        phase = min(self.env.data.time/EXPERT[0], 1.)
        return np.r_[obs, phase, self.residual/RESIDUAL_LIMIT,
                     self.previous_residual/RESIDUAL_LIMIT].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if options is None and self.random_scenarios:
            if seed is not None:
                self.env.np_random = np.random.default_rng(seed)
            rng = self.env.np_random
            roll, pitch = TRAIN[int(rng.integers(len(TRAIN)))]
            options = {'roll_offset_rad': np.deg2rad(roll), 'pitch_offset_rad': np.deg2rad(pitch)}
        obs, info = self.env.reset(seed=seed, options=options)
        self.residual = np.zeros(3)
        self.previous_residual = np.zeros(3)
        self.saturation_counts = np.zeros(5, dtype=int)
        self.residual_clips = 0
        self.target_clips = 0
        self.reward_totals = {}
        return self._obs(obs), info

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError('expected three finite residual actions')
        self.residual_clips += int(np.count_nonzero(abs(action) > 1))
        action = np.clip(action, -1., 1.)
        target = action*RESIDUAL_LIMIT
        requested = self.residual + np.clip(target-self.residual, -RESIDUAL_STEP, RESIDUAL_STEP)
        q, v, a = (x[0] for x in reference(EXPERT, np.array([self.env.data.time])))
        bounded = np.clip(q+requested, [-np.pi/3, 0., 0.], [np.pi/3, .211, .211])
        self.target_clips += int(np.count_nonzero(abs(bounded-(q+requested)) > 1e-12))
        applied = bounded-q
        delta_v = (applied-self.residual)/.01
        delta_a = (applied-2*self.residual+self.previous_residual)/.01**2
        self.previous_residual, self.residual = self.residual.copy(), applied.copy()
        action9 = np.r_[bounded[0]/(np.pi/3), 2*bounded[1:]/.211-1,
                        (v+delta_v)/[40., 8., 8.], (a+delta_a)/[3000., 500., 500.]]
        obs, reward, term, trunc, info = self.env.step(action9)
        self.saturation_counts += np.asarray(info.get('actuator_saturated_substeps', [0]*5))
        for key, value in info['reward_terms'].items():
            self.reward_totals[key] = self.reward_totals.get(key, 0.) + float(value)
        if term and info['terminated_reason'] in ('physics limit', 'self collision', 'simulation warning or invalid sample'):
            reward -= 5.
            info['reward_terms']['invalid_penalty'] = -5.
            self.reward_totals['invalid_penalty'] = self.reward_totals.get('invalid_penalty', 0.) - 5.
        info.update(residual_action=action.tolist(), residual_applied=applied.tolist(),
                    residual_clips=self.residual_clips, target_clips=self.target_clips,
                    actuator_saturation_counts=self.saturation_counts.tolist(),
                    episode_reward_terms=self.reward_totals.copy())
        return self._obs(obs), float(reward), term, trunc, info
