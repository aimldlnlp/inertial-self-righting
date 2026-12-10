"""Headless V3 Gymnasium environment for bounded aerial righting."""
from pathlib import Path
from importlib.resources import files

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from felis0.physics import classify_contact
from felis0.verification import touchdown_success
from felis0.v3 import Drop, STATE


class FelisRightingEnv(gym.Env):
    """V3 position, velocity and acceleration targets at 100 Hz."""

    metadata = {"render_modes": []}

    def __init__(self, model_path=None, height=6.0, timestep=.002, max_time=2.0):
        super().__init__()
        path = Path(model_path) if model_path else Path(str(files('felis0').joinpath('assets/felis0_v3_dynamic.xml')))
        self.model = mujoco.MjModel.from_xml_path(str(path))
        if timestep <= 0 or not np.isclose(round(.01/timestep)*timestep, .01):
            raise ValueError("timestep must divide 0.01 seconds")
        self.model.opt.timestep = timestep
        self.config = {"height_m": height, "control_dt_s": .01, "twist_limit_nm": 8.,
                       "ballast_force_n": 60., "ballast_screen_speed_m_s": 8.,
                       "ballast_mechanical_power_w": 240.}
        if not np.isfinite(height) or height <= 0 or max_time <= 0:
            raise ValueError("height and max_time must be positive")
        self.drop = Drop(self.model, self.config)
        self.data = mujoco.MjData(self.model)
        self.max_time = max_time
        self.action_space = spaces.Box(-1., 1., (9,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (33,), dtype=np.float32)
        self._done = True

    def _observe(self):
        local_down, rates = [], []
        for body in self.drop.bodies:
            rotation = self.data.xmat[body].reshape(3, 3)
            local_down.extend(rotation.T @ np.array([0., 0., -1.]))
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 1)
            rates.extend(velocity[:3]/10.)
        q = self.data.qpos[self.drop.q]
        v = self.data.qvel[self.drop.v]
        obs = np.r_[local_down, rates, q / [np.pi/3, .211, .211, .211, .211],
                    v / [10., 8., 8., 8., 8.], self.data.sensor('com').data[2]/6.,
                    self.data.qvel[self.model.joint('root_free').dofadr[0]+2]/12., self.previous_action]
        return obs.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options) - {"height_m", "roll_offset_rad", "pitch_offset_rad", "angular_velocity_local_rad_s"}:
            raise ValueError("unsupported scenario options")
        height = float(options.get("height_m", self.config['height_m']))
        if not np.isfinite(height) or height <= 0:
            raise ValueError("height_m must be positive")
        mujoco.mj_resetData(self.model, self.data)
        root = self.drop.root
        self.data.qpos[root+2] = height
        roll = float(options.get('roll_offset_rad', 0.))
        pitch = float(options.get('pitch_offset_rad', 0.))
        if not np.isfinite([roll, pitch]).all() or max(abs(roll), abs(pitch)) > np.deg2rad(10):
            raise ValueError('reset offsets must be finite and within 10 degrees')
        qr, qp, offset, orientation = (np.empty(4) for _ in range(4))
        mujoco.mju_axisAngle2Quat(qr, np.array([1., 0., 0.]), roll)
        mujoco.mju_axisAngle2Quat(qp, np.array([0., 1., 0.]), pitch)
        mujoco.mju_mulQuat(offset, qp, qr)
        mujoco.mju_mulQuat(orientation, offset, np.array([0., 1., 0., 0.]))
        self.data.qpos[root+3:root+7] = orientation
        omega = np.asarray(options.get('angular_velocity_local_rad_s', [0., 0., 0.]), dtype=float)
        if omega.shape != (3,) or not np.isfinite(omega).all() or np.linalg.norm(omega) > 2:
            raise ValueError('initial local angular velocity must be finite and at most 2 rad/s')
        root_dof = int(self.model.joint('root_free').dofadr[0])
        self.data.qvel[root_dof+3:root_dof+6] = omega
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[root+2] += height - self.data.sensor('com').data[2]
        mujoco.mj_forward(self.model, self.data)
        if self.drop.unclean(self.data) or self.drop.event(self.data)[0] != ():
            raise ValueError("initial state is in floor contact")
        self.h0 = self.data.sensor('angular_momentum').data.copy()
        self.drift = 0.
        self.energy = 0.
        self.previous_action = np.zeros(9, dtype=np.float32)
        self._done = False
        self._last_observation = self._observe()
        return self._observe(), {"height_m": height, "roll_offset_rad": roll, "pitch_offset_rad": pitch,
                                 "angular_velocity_local_rad_s": omega.tolist(), "scenario_id": "inverted", "variant": "v3"}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (9,) or not np.isfinite(action).all():
            raise ValueError("action must have nine finite values")
        clipping_count = int(np.count_nonzero(np.abs(action) > 1))
        action = np.clip(action, -1., 1.)
        target = np.array([action[0]*np.pi/3, (action[1]+1)*.211/2,
                           (action[1]+1)*.211/2, (action[2]+1)*.211/2,
                           (action[2]+1)*.211/2])
        expand = lambda x: x[[0, 1, 1, 2, 2]]
        velocity = expand(action[3:6] * [40., 8., 8.])
        acceleration = expand(action[6:9] * [3000., 500., 500.])
        result = self._step_goal((target, velocity, acceleration), action, feedforward=True)
        result[4]['action_clipped_dimensions'] = clipping_count
        return result

    def _step_goal(self, goal, action, *, feedforward=False):
        if self._done:
            raise RuntimeError("reset required before step")
        start_time = float(self.data.time)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            self._done = True
            terms = {'terminal': -3.}
            return self._last_observation.copy(), -3., True, False, {
                'is_success': False, 'terminated_reason': 'simulation warning or invalid sample',
                'elapsed_s': start_time, 'reward_terms': terms}
        old_score = float(np.mean(self.data.xmat[self.drop.bodies, 8]))
        old_action = self.previous_action.copy()
        drive = self.drop.feedforward(self.data, goal[2]) if feedforward else np.zeros(5)
        work = 0.
        event, failure, category, refinement = (), None, 'NONE', []
        violations, violating_state, saturation = [], None, np.zeros(5, dtype=int)
        snapshot = np.empty(mujoco.mj_stateSize(self.model, STATE))
        mujoco.mj_getState(self.model, self.data, snapshot, STATE)
        for _ in range(round(.01/self.model.opt.timestep)):
            if self.drop.unclean(self.data):
                failure = 'external force or early floor constraint'
                break
            t = float(self.data.time)
            q = self.data.qpos[self.drop.q].copy()
            v = self.data.qvel[self.drop.v].copy()
            h = self.data.sensor('angular_momentum').data.copy()
            self.drift = max(self.drift, float(np.linalg.norm(h-self.h0)))
            excess = np.maximum(self.drop.ranges[:, 0]-q, q-self.drop.ranges[:, 1])
            if self.drift >= .01:
                violations.append('momentum_drift')
            for i in np.flatnonzero(excess > [np.deg2rad(.5), .001, .001, .001, .001]):
                violations.append(f'joint_excursion:{self.model.joint(int(self.model.dof_jntid[self.drop.v[i]])).name}')
            for i in np.flatnonzero(abs(v[1:]) > 8):
                violations.append(f'ballast_speed:{i}')
            if violations:
                violating_state = {'time': t, 'qpos': self.data.qpos.copy().tolist(), 'qvel': self.data.qvel.copy().tolist(),
                                   'joint_excursion': excess.tolist(), 'drift': self.drift}
                failure = 'physics limit'
                break
            tilt = np.degrees(np.arccos(np.clip(self.data.xmat[self.drop.bodies, 8], -1, 1)))
            rates = []
            for body in self.drop.bodies:
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
                rates.append(float(np.linalg.norm(vel[:3])))
            mujoco.mj_getState(self.model, self.data, snapshot, STATE)
            self.drop.step(self.data, goal, drive)
            actual = self.data.actuator_force[self.drop.motors].copy()
            saturation += np.isclose(abs(actual), self.drop.caps, rtol=0, atol=1e-6)
            work += float(np.sum(abs(actual*v))*self.model.opt.timestep)
            failure = self.drop.step_failure(self.data, t)
            if failure:
                break
            event, _ = self.drop.event(self.data)
            if event is None:
                failure = 'floor geometry mismatch'
                break
            if event:
                category = classify_contact([event])
                posture = max(abs(q[1:])) <= .010
                potential_contact = 'FEET_ONLY' if category in ('FEET_ONLY', 'MIXED') else category
                nominal = touchdown_success(drop=True, failure=None, contact_class=potential_contact,
                    tilts=tilt, speeds=rates, joints=[q[0], 0., 0.], drift=self.drift, torque_ok=posture)
                if nominal:
                    category, refinement = self.drop.refine(snapshot, goal, drive, event)
                break
        self.energy += work
        terminated = bool(event or failure)
        success = bool(event and not failure and nominal and category == 'FEET_ONLY')
        truncated = bool(not terminated and self.data.time >= self.max_time-1e-9)
        elapsed = float(self.data.time-start_time)
        # For a contact event use the clean state captured immediately before it.
        if terminated and (event or failure):
            mujoco.mj_setState(self.model, self.data, snapshot, STATE)
            mujoco.mj_forward(self.model, self.data)
        score = float(np.mean(self.data.xmat[self.drop.bodies, 8]))
        self.previous_action = np.asarray(action, dtype=np.float32).copy()
        obs = self._observe()
        if not np.isfinite(obs).all():
            failure, terminated, truncated, success = 'simulation warning or invalid sample', True, False, False
            obs = self._last_observation.copy()
        else:
            self._last_observation = obs.copy()
        angular_rates = []
        for body in self.drop.bodies:
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            angular_rates.append(float(np.linalg.norm(velocity[:3])))
        tilts = np.degrees(np.arccos(np.clip(self.data.xmat[self.drop.bodies, 8], -1, 1)))
        terms = {'progress': score-old_score, 'rate': -.10*elapsed*float(np.mean((np.asarray(angular_rates)/10)**2)),
                 'energy': -.005*work,
                 'smooth': -.005*float(np.mean((action-old_action)**2)),
                 'time': -.02*elapsed, 'terminal': (5. if success else -3.) if terminated else 0.}
        self._done = terminated or truncated
        info = {'is_success': success, 'terminated_reason': failure or category,
                'elapsed_s': start_time+elapsed, 'preimpact_time_s': float(self.data.time),
                'first_contact_geoms': list(event or ()), 'tilts_deg': tilts.tolist(),
                'angular_rates_rad_s': angular_rates, 'joint_positions': self.data.qpos[self.drop.q].copy(),
                'H_world': self.data.sensor('angular_momentum').data.copy(),
                'contact_class': category, 'refinement': refinement, 'H_drift_norm': self.drift,
                'energy_abs_step_j': work, 'energy_abs_total_j': self.energy, 'reward_terms': terms,
                'physics_violations': violations, 'violating_state': violating_state,
                'actuator_saturated_substeps': saturation.tolist()}
        return obs, float(sum(terms.values())), terminated, truncated, info
