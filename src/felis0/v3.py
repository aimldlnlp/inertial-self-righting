"""Validated V3 control, contact classification and candidate evaluation."""
import hashlib
import mujoco
import numpy as np
from felis0.metrics import orientation_progress
from felis0.physics import FEET, classify_contact, floor_clearances
from felis0.verification import touchdown_success

SLIDERS = ("front_ballast_left", "front_ballast_right", "rear_ballast_left", "rear_ballast_right")
REACH = .211

def gap(model, data):
    return min(mujoco.mj_geomDistance(model, data, int(a), int(b), .5, None)
               for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True))

STATE = mujoco.mjtState.mjSTATE_INTEGRATION
NAMES = ("spine_roll", *SLIDERS)
BODIES = ("front_torso", "rear_torso")


def reference(params, times):
    """Sample overlapping cubic shape transitions and their derivatives."""
    total, switch_share, overlap, roll_scale, stroke_scale, skew, *offset = params
    roll = np.pi/3 * roll_scale
    reach = REACH * stroke_scale
    points = np.array([(0,0,0), (0,reach,0), (-roll,reach,0)] +
                      [p for _ in range(3) for p in
                       [(-roll,0,reach), (roll,0,reach), (roll,reach,0), (-roll,reach,0)]] +
                      [(0,reach,0), (0,0,0)])
    delta = np.diff(points, axis=0)
    switch = delta[:, 0] == 0
    travel = abs(delta[:, 0])
    weights = 1 + skew*np.linspace(-1, 1, len(delta))
    twist_weights = travel*weights
    lengths = np.where(switch, switch_share*weights/weights[switch].sum(),
                       (1-switch_share)*twist_weights/twist_weights.sum())
    starts = np.r_[0., np.cumsum(lengths[:-1]-overlap*np.minimum(lengths[:-1], lengths[1:]))]
    scale = total / (starts[-1]+lengths[-1])
    lengths *= scale
    starts *= scale
    phase = (np.asarray(times)[:,None] - starts)/lengths
    x = phase.clip(0,1)
    active = (phase >= 0) & (phase < 1)
    position, velocity, acceleration = (a @ delta for a in (
        x*x*(3-2*x), np.where(active, 6*x*(1-x)/lengths, 0),
        np.where(active, (6-12*x)/lengths**2, 0)))
    if offset:
        (lower_target,) = offset
        ramp_s = .040
        u = (np.asarray(times) / ramp_s).clip(0, 1)[:, None]
        shift = lower_target * u**3 * (10 - 15*u + 6*u*u)
        shift_v = lower_target * 30*u*u*(1-u)**2 / ramp_s
        shift_a = lower_target * 60*u*(1-u)*(1-2*u) / ramp_s**2
        slide = np.s_[:, 1:]
        scale = 1 - shift/reach
        gap_to_target = 1 - position[slide]/reach
        acceleration[slide] = (acceleration[slide]*scale + shift_a*gap_to_target
                               - 2*shift_v*velocity[slide]/reach)
        velocity[slide] = velocity[slide]*scale + shift_v*gap_to_target
        position[slide] += shift*gap_to_target
    return position, velocity, acceleration


def constrain(command, velocity, force, power, speed):
    """Clip each carriage to force, absolute power and motoring-speed bounds."""
    cap = np.minimum(force, power/np.maximum(abs(velocity), 1e-9))
    motoring = command*velocity > 0
    cap *= np.where(motoring, np.clip((speed-abs(velocity))/(speed*.25), 0, 1), 1)
    return command.clip(-cap, cap)


class Drop:
    def __init__(self, model, config):
        self.model, self.config = model, config
        self.root = int(model.joint("root_free").qposadr[0])
        self.q = np.array([model.joint(n).qposadr[0] for n in NAMES])
        self.v = np.array([model.joint(n).dofadr[0] for n in NAMES])
        self.ranges = np.array([model.joint(n).range for n in NAMES])
        self.base = np.setdiff1d(np.arange(model.nv), self.v)
        self.motors = [model.actuator(f"motor_{n}").id for n in NAMES]
        self.bodies = [model.body(n).id for n in BODIES]
        self.floor = model.geom("floor").id
        self.m = np.empty((model.nv, model.nv))
        self.caps = np.array([config["twist_limit_nm"]] + [config["ballast_force_n"]]*4)
        if not np.array_equal(model.actuator_forcerange[self.motors], np.c_[-self.caps, self.caps]):
            raise ValueError("Model actuator caps differ from frozen configuration")

    def step(self, data, goal, drive):
        mod = self.model
        qref, vref, _ = goal
        torque = drive + np.array([95, 2000, 2000, 2000, 2000])*(qref-data.qpos[self.q])
        torque += np.array([1.3, 22, 22, 22, 22])*(vref-data.qvel[self.v])
        torque[0] = torque[0].clip(-self.caps[0], self.caps[0])
        torque[1:] = constrain(torque[1:], data.qvel[self.v[1:]], self.caps[1:],
                               self.config["ballast_mechanical_power_w"],
                               self.config["ballast_screen_speed_m_s"])
        data.ctrl[self.motors] = torque
        mujoco.mj_step(mod, data)
        mujoco.mj_forward(mod, data)
        return torque

    def feedforward(self, data, acceleration):
        # Solve the unactuated equations first. The root receives zero command.
        mujoco.mj_fullM(self.model, data, self.m)
        offset = data.qfrc_bias - data.qfrc_passive
        a = np.zeros(self.model.nv)
        a[self.v] = acceleration
        a[self.base] = np.linalg.solve(self.m[np.ix_(self.base,self.base)],
                                      -offset[self.base]-self.m[np.ix_(self.base,self.v)]@acceleration)
        return (self.m@a+offset)[self.v]

    def event(self, data):
        clear = floor_clearances(self.model, data)
        touched = {name for name, d in clear.items() if d <= 0}
        detected = {self.model.geom(c.geom2 if c.geom1 == self.floor else c.geom1).name
                    for c in data.contact if self.floor in (c.geom1,c.geom2) and c.dist <= 0}
        if touched != detected:
            return None, clear
        return tuple(sorted(touched)), clear

    def unclean(self, data):
        return (np.any(data.qfrc_applied) or np.any(data.xfrc_applied) or
                any(self.floor in (c.geom1, c.geom2) and c.efc_address >= 0 for c in data.contact))

    def step_failure(self, data, previous_time):
        if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                or not np.isfinite(data.time) or data.time <= previous_time or any(w.number for w in data.warning)):
            return "simulation warning or invalid sample"
        if gap(self.model, data) <= 0:
            return "self collision"
        return None

    def refine(self, state, goal, drive, event):
        coarse_class = classify_contact([event])
        if coarse_class not in ('FEET_ONLY', 'MIXED'):
            return 'AMBIGUOUS', []
        dt = self.model.opt.timestep
        evidence = []
        try:
            for level in range(1,5):
                self.model.opt.timestep = dt/2**level
                data = mujoco.MjData(self.model)
                mujoco.mj_setState(self.model, data, state, STATE)
                mujoco.mj_forward(self.model, data)
                initial_clearances = floor_clearances(self.model, data)
                if (self.unclean(data) or not np.isfinite(data.qpos).all()
                        or not np.isfinite(data.qvel).all() or not np.isfinite(data.time)
                        or any(w.number for w in data.warning) or gap(self.model, data) <= 0
                        or not all(np.isfinite(value) and value > 0 for value in initial_clearances.values())):
                    evidence.append({'dt_s': self.model.opt.timestep, 'event_s': float(data.time),
                                     'failure': 'invalid or unclean initial bracket state'})
                    return 'AMBIGUOUS', evidence
                for _ in range(2**level):
                    if self.unclean(data):
                        evidence.append({"dt_s": self.model.opt.timestep, "event_s": float(data.time),
                                         "failure": "external force or early floor constraint"})
                        return "AMBIGUOUS", evidence
                    previous_time = float(data.time)
                    self.step(data, goal, drive)
                    failure = self.step_failure(data, previous_time)
                    if failure:
                        evidence.append({"dt_s": self.model.opt.timestep, "event_s": float(data.time),
                                         "failure": failure})
                        return "AMBIGUOUS", evidence
                    found, clear = self.event(data)
                    if found or found is None:
                        break
                evidence.append({"dt_s":self.model.opt.timestep,"event_s":float(data.time),
                                 "geoms":found,"clearance_m":clear})
                if (not found or classify_contact([found]) != 'FEET_ONLY'
                        or any(not np.isfinite(value) or value <= .005
                               for n,value in clear.items() if n not in FEET)):
                    return "AMBIGUOUS", evidence
        finally:
            self.model.opt.timestep = dt
        return 'FEET_ONLY', evidence

    def run(self, params, dt):
        m = self.model
        m.opt.timestep = dt
        data = mujoco.MjData(m)
        data.qpos[self.root+2] = self.config["height_m"]
        data.qpos[self.root+3:self.root+7] = [0,1,0,0]
        mujoco.mj_forward(m, data)
        data.qpos[self.root+2] += self.config["height_m"]-data.sensor("com").data[2]
        mujoco.mj_forward(m, data)
        state = np.empty(mujoco.mj_stateSize(m, STATE))
        mujoco.mj_getState(m,data,state,STATE)
        initial = hashlib.sha256(state.tobytes()).hexdigest()
        h0 = data.sensor("angular_momentum").data.copy()
        rows, failure, event = [], None, ()
        drift, clearance, excess = 0., float("inf"), np.zeros(5)
        force_peak, speed_peak, power_peak = np.zeros(5), np.zeros(5), np.zeros(5)
        positive, negative = 0., 0.
        control_dt = self.config["control_dt_s"]
        targets = np.stack(reference(params,np.arange(140)*control_dt), axis=1)[:,:,[0,1,1,2,2]]
        for goal in targets:
            drive = self.feedforward(data, goal[2])
            for _ in range(round(control_dt/dt)):
                if self.unclean(data):
                    failure = "external force or early floor constraint"
                    break
                t = float(data.time)
                q, v = data.qpos[self.q].copy(), data.qvel[self.v].copy()
                h = data.sensor("angular_momentum").data.copy()
                tilt = np.degrees(np.arccos(np.clip(data.xmat[self.bodies,8],-1,1)))
                rate = []
                for body in self.bodies:
                    vel = np.zeros(6)
                    mujoco.mj_objectVelocity(m,data,mujoco.mjtObj.mjOBJ_BODY,body,vel,0)
                    rate.append(float(np.linalg.norm(vel[:3])))
                drift = max(drift,float(np.linalg.norm(h-h0)))
                clearance = min(clearance,gap(m,data))
                excess = np.maximum(excess,np.maximum(self.ranges[:,0]-q,q-self.ranges[:,1]))
                speed_peak = np.maximum(speed_peak,abs(v))
                mujoco.mj_getState(m,data,state,STATE)
                self.step(data, goal, drive)
                actual = data.actuator_force[self.motors].copy()
                power = actual*v
                force_peak = np.maximum(force_peak,abs(actual))
                power_peak = np.maximum(power_peak,abs(power))
                positive += dt*np.maximum(0,power).sum()
                negative += dt*np.minimum(0,power).sum()
                rows.append([t,*tilt,*rate,*q,*v,*goal[0],*actual,*h,*goal[1],*goal[2],*drive])
                failure = self.step_failure(data, t)
                if failure:
                    break
                if clearance <= 0:
                    failure = "self collision"
                    break
                event, _ = self.event(data)
                if event is None:
                    failure = "floor geometry mismatch"
                    break
                if event:
                    break
            if failure or event:
                break
        trace = np.array(rows)
        result = orientation_progress(trace[:,0],trace[:,1:3])
        category = classify_contact([event]) if event else "NONE"
        posture = abs(q[0]) <= np.deg2rad(30) and max(abs(q[1:])) <= .010
        valid = (failure is None and drift < .01 and np.all(force_peak <= self.caps+1e-8)
                 and max(speed_peak[1:]) <= self.config["ballast_screen_speed_m_s"]
                 and max(power_peak[1:]) <= self.config["ballast_mechanical_power_w"] + 1e-8
                 and np.all(excess <= np.array([np.deg2rad(.5),.001,.001,.001,.001])))
        potential_contact = 'FEET_ONLY' if category in ('FEET_ONLY', 'MIXED') else category
        nominal = touchdown_success(drop=True, failure=failure, contact_class=potential_contact, tilts=tilt,
                                    speeds=rate, joints=[q[0],0.,0.], drift=drift, torque_ok=bool(valid and posture))
        refined = []
        if nominal:
            category, refined = self.refine(state,goal,drive,event)
        ready = bool(valid and posture and max(rate) <= 2 and category == "FEET_ONLY")
        result.update(params=list(params),dt_s=dt,initial_state_sha256=initial, failure=failure,
                      success=bool(nominal and category=="FEET_ONLY"),ready=ready,valid=bool(valid),
                      contact=list(event or ()),contact_class=category,refinement=refined,
                      floor_contact_time_s=float(data.time) if event else None,
                      preimpact_time_s=float(t),terminal_torso_rates_rad_s=rate,
                      terminal_positions=q.tolist(),terminal_joint_rates=v.tolist(),
                      peak_effort=force_peak.tolist(),peak_speed=speed_peak.tolist(),
                      peak_work_rate_w=power_peak.tolist(),positive_work_j=float(positive),
                      negative_work_j=float(negative),absolute_work_j=float(positive-negative),
                      momentum_drift=drift,minimum_pair_clearance_m=clearance,
                      maximum_limit_excursion=excess.tolist(),steps=len(trace))
        return result, trace

