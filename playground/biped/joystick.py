"""Walking task for our biped ('badboy'): follow a joystick command (vx, yaw rate) while imitating the gait table.

Ported from open_duck_mini_v2/joystick.py (Open_Duck_Playground b9be205) with the research report's recipe
(biped/sim/RESEARCH-walk-policy-2026-11-24.md) and its Duck bug fixes:
  * 73-dim actor observation: gyro 3, projected gravity 3, command 3, joint angles - default 10, joint speeds x0.05 10,
    last three actions 30, motor targets - default 10, phase sin/cos at 1x and 2x 4. No foot contacts (no switches).
  * per-joint action scales (an action of 1 spans what the gait table uses), soft joint limits, 5.2 rad/s rate limit;
  * gyro AND gravity are delayed 0-2 steps (the Duck delayed only gravity, which its actor never saw); actions 0-2;
  * joint-angle noise on all 10 joints by name (the Duck missed four); no accelerometer (the Duck's +1.3 offset bug);
  * per-episode joint calibration offsets: seen by the policy, removed from what the servo is sent;
  * velocity tracking in the heading frame (the torso rocks +-21 deg, so the IMU frame is the wrong one);
  * episodes start at a random phase of the commanded gait, in its pose and velocity (reference state init);
  * terminate on torso/thigh/shin floor contact or more than 45 deg tilt.
"""
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math

from mujoco_playground._src import mjx_env
from mujoco_playground._src.collision import geoms_colliding

from . import constants as C
from .reference import GaitTable


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=1000,
        action_repeat=1,
        action_scale=[0.25, 0.5, 0.5, 0.4, 0.4] * 2,      # yaw, roll, pitch, knee, ankle (rad per unit action)
        dof_vel_scale=0.05,
        soft_joint_pos_limit_factor=0.95,
        max_motor_velocity=5.2,
        rsi=True,
        noise_config=config_dict.create(
            level=1.0,
            action_max_delay=2,
            imu_max_delay=2,
            joint_offset=0.03,
            scales=config_dict.create(hip_pos=0.03, knee_pos=0.05, ankle_pos=0.08, joint_vel=2.5, gyro=0.1,
                                      gravity=0.05),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(tracking_lin_vel=2.5, tracking_ang_vel=6.0, alive=20.0, imitation=1.0,
                                      torques=-1.0e-3, action_rate=-0.5, action_acc=-0.45, stand_still=-0.2,
                                      torso_roll=0.0, head_sway=0.0),
            tracking_sigma=0.01,          # yaw rate
            tracking_sigma_lin=0.01,      # forward speed (round 2: 0.0025, so 30% too slow no longer scores 90%)
            vy_deadband=0.03,
            # round 3: score speed/yaw on a moving average over ~one stride (0.45 s), not every instant, so the
            # within-stride wobble of turning on the spot is not punished as 'wrong speed'; 0 = instantaneous
            vel_filter_tau=0.0,
        ),
        push_config=config_dict.create(enable=True, interval_range=[5.0, 10.0], magnitude_range=[0.1, 0.6]),
        lin_vel_x=[-0.12, 0.12],
        lin_vel_y=[0.0, 0.0],           # no sideways gaits: flat feet cannot change the stance width (gait_grid.py)
        ang_vel_yaw=[-1.0, 1.0],
        zero_cmd_prob=0.1,
        cmd_resample_steps=500,
        max_tilt_deg=45.0,
        gait_table="",                  # default: constants.GAIT_TABLE
    )


def _rot_z(yaw):
    c, s = jp.cos(yaw), jp.sin(yaw)
    return jp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Joystick(mjx_env.MjxEnv):
    def __init__(self, task: str = "flat_terrain_backlash", config: Optional[config_dict.ConfigDict] = None,
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config or default_config(), config_overrides)
        xml = C.task_to_xml(task)
        self._xml_path = str(xml)
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model)
        m = self._mj_model
        cfg = self._config
        assert [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)] == C.JOINTS
        jid = [m.joint(n).id for n in C.JOINTS]
        self._qadr = jp.array(m.jnt_qposadr[jid])
        self._vadr = jp.array(m.jnt_dofadr[jid])
        names = [m.joint(k).name for k in range(m.njnt)]
        self._has_bl = all(n + "_backlash" in names for n in C.JOINTS)
        self._bladr = jp.array([m.jnt_qposadr[m.joint(n + "_backlash").id] for n in C.JOINTS]) if self._has_bl else None
        self._init_q = jp.array(m.keyframe("home").qpos)
        self._default = jp.array(m.keyframe("home").qpos[m.jnt_qposadr[jid]])
        lo, hi = m.jnt_range[jid].T
        c, r = (lo + hi) / 2, hi - lo
        self._soft_lo = jp.array(c - 0.5 * r * cfg.soft_joint_pos_limit_factor)
        self._soft_hi = jp.array(c + 0.5 * r * cfg.soft_joint_pos_limit_factor)
        self._scale = jp.array(cfg.action_scale)
        sc = cfg.noise_config.scales
        self._qnoise = jp.array([sc.knee_pos if "knee" in n else sc.ankle_pos if "ankle" in n else sc.hip_pos
                                 for n in C.JOINTS])
        self._imu = m.site("imu").id
        self._torso = m.body(C.ROOT_BODY).id
        self._floor = m.geom("floor").id
        self._feet = [m.geom(n).id for n in C.FEET_GEOMS]
        self._bad = [m.geom(n).id for n in C.BAD_CONTACT_GEOMS]
        self._feet_sites = np.array([m.site(n).id for n in C.FEET_SITES])
        self.ref = GaitTable(cfg.gait_table or C.GAIT_TABLE)
        self._nu = m.nu
        gc = m.geom("torso_col").id
        self._head_top = jp.array(m.geom_pos[gc] + np.array([0.0, 0.0, m.geom_size[gc][2]]))   # torso frame

    # ------------------------------------------------------------------ helpers
    def _sensor(self, data, name):
        return mjx_env.get_sensor_data(self._mj_model, data, name)

    def _joint_angles(self, data):
        q = data.qpos[self._qadr]
        return q + data.qpos[self._bladr] if self._has_bl else q

    def _yaw(self, data):
        R = data.xmat[self._torso]
        return jp.arctan2(R[1, 0], R[0, 0])

    def _heading_linvel(self, data):
        return _rot_z(self._yaw(data)).T @ data.qvel[0:3]

    def _head(self, data):
        return data.xpos[self._torso] + data.xmat[self._torso] @ self._head_top

    def _contacts(self, data):
        return jp.array([geoms_colliding(data, g, self._floor) for g in self._feet])

    def sample_command(self, rng):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        cfg = self._config
        cmd = jp.array([jax.random.uniform(k1, minval=cfg.lin_vel_x[0], maxval=cfg.lin_vel_x[1]),
                        jax.random.uniform(k2, minval=cfg.lin_vel_y[0], maxval=cfg.lin_vel_y[1]),
                        jax.random.uniform(k3, minval=cfg.ang_vel_yaw[0], maxval=cfg.ang_vel_yaw[1])])
        return jp.where(jax.random.bernoulli(k4, cfg.zero_cmd_prob), jp.zeros(3), cmd)

    # ------------------------------------------------------------------ reset / step
    def reset(self, rng: jax.Array) -> mjx_env.State:
        cfg = self._config
        rng, k_cmd, k_ph, k_yaw, k_xy, k_q, k_push, k_off = jax.random.split(rng, 8)
        cmd = self.sample_command(k_cmd)
        phase = jax.random.uniform(k_ph)
        ref = self.ref.frame(cmd, phase)
        yaw = jax.random.uniform(k_yaw, minval=-jp.pi, maxval=jp.pi)
        qyaw = math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), yaw)
        qpos, qvel = self._init_q, jp.zeros(self.mjx_model.nv)
        qpos = qpos.at[0:2].set(jax.random.uniform(k_xy, (2,), minval=-0.05, maxval=0.05))
        if cfg.rsi:
            jq = ref["joint_pos"] + jax.random.uniform(k_q, (self._nu,), minval=-0.03, maxval=0.03)
            qpos = qpos.at[2].set(ref["base_z"] + 0.002).at[3:7].set(math.quat_mul(qyaw, ref["base_quat"]))
            qvel = qvel.at[0:3].set(_rot_z(yaw) @ ref["linvel_h"]).at[3:6].set(ref["angvel"])
            qvel = qvel.at[self._vadr].set(ref["joint_vel"])
        else:
            jq = self._default * jax.random.uniform(k_q, (self._nu,), minval=0.9, maxval=1.1)
            qpos = qpos.at[3:7].set(qyaw)
        qpos = qpos.at[self._qadr].set(jq)
        offset = jax.random.uniform(k_off, (self._nu,), minval=-1, maxval=1) * cfg.noise_config.joint_offset
        data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=jq - offset)
        push_interval = jax.random.uniform(k_push, minval=cfg.push_config.interval_range[0],
                                           maxval=cfg.push_config.interval_range[1])
        nd_a, nd_i = cfg.noise_config.action_max_delay + 1, cfg.noise_config.imu_max_delay + 1
        info = {
            "rng": rng, "step": 0, "command": cmd, "phase": phase, "ref_contacts": ref["contacts"],
            "ref": jp.concatenate([ref["joint_pos"], ref["joint_vel"], ref["linvel_h"], ref["angvel"], ref["contacts"]]),
            "last_act": jp.zeros(self._nu), "last_last_act": jp.zeros(self._nu), "last_last_last_act": jp.zeros(self._nu),
            "motor_targets": jq, "joint_offset": offset,
            "feet_air_time": jp.zeros(2), "last_contact": jp.zeros(2, dtype=bool),
            "push": jp.zeros(2), "push_step": 0, "push_interval_steps": jp.round(push_interval / self.dt).astype(jp.int32),
            "action_history": jp.zeros(nd_a * self._nu), "imu_history": jp.zeros(nd_i * 6),
            "head_prev": self._head(data), "head_vy": jp.zeros(()),
            "vel_ema": cmd * cfg.rsi,     # (vx, vy, wz) stride average; RSI starts mid-stride at the commanded speed
        }
        metrics = {f"reward/{k}": jp.zeros(()) for k in cfg.reward_config.scales.keys()}
        obs = self._get_obs(data, info, self._contacts(data))
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        cfg = self._config
        info = state.info
        info["rng"], k_delay, k_p1, k_p2, k_cmd = jax.random.split(info["rng"], 5)

        # phase and reference frame
        info["phase"] = (info["phase"] + self.dt / self.ref.period) % 1.0
        ref = self.ref.frame(info["command"], info["phase"])
        info["ref"] = jp.concatenate([ref["joint_pos"], ref["joint_vel"], ref["linvel_h"], ref["angvel"], ref["contacts"]])

        # action delay (0..max), then targets: default + scale * a, soft limits, rate limit
        hist = jp.roll(info["action_history"], self._nu).at[: self._nu].set(action)
        info["action_history"] = hist
        idx = jax.random.randint(k_delay, (), 0, cfg.noise_config.action_max_delay + 1)
        a = hist.reshape((-1, self._nu))[idx]
        targets = jp.clip(self._default + a * self._scale, self._soft_lo, self._soft_hi)
        prev = info["motor_targets"]
        step_max = cfg.max_motor_velocity * self.dt
        targets = jp.clip(targets, prev - step_max, prev + step_max)

        # pushes
        theta = jax.random.uniform(k_p1, maxval=2 * jp.pi)
        mag = jax.random.uniform(k_p2, minval=cfg.push_config.magnitude_range[0], maxval=cfg.push_config.magnitude_range[1])
        push = jp.array([jp.cos(theta), jp.sin(theta)]) * mag
        push *= (jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0) * cfg.push_config.enable
        data = state.data.replace(qvel=state.data.qvel.at[0:2].add(push))

        # the servo is sent the target in its own (mis-calibrated) frame
        data = mjx_env.step(self.mjx_model, data, targets - info["joint_offset"], self.n_substeps)
        info["motor_targets"] = targets

        contact = self._contacts(data)
        head = self._head(data)
        info["head_vy"] = (_rot_z(self._yaw(data)).T @ ((head - info["head_prev"]) / self.dt))[1]
        info["head_prev"] = head
        tau = cfg.reward_config.vel_filter_tau
        now = jp.concatenate([self._heading_linvel(data)[:2], self._sensor(data, "global_angvel")[2:3]])
        alpha = 1.0 - np.exp(-self.dt / tau) if tau > 0 else 1.0
        info["vel_ema"] = info["vel_ema"] + alpha * (now - info["vel_ema"])
        first_contact = (info["feet_air_time"] > 0.0) * contact
        info["feet_air_time"] += self.dt
        obs = self._get_obs(data, info, contact)
        done = self._get_termination(data)

        rewards = self._get_reward(data, action, info, contact)
        rewards = {k: v * cfg.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0)

        info["push"] = push
        info["step"] += 1
        info["push_step"] += 1
        info["last_last_last_act"] = info["last_last_act"]
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action
        resample = info["step"] > cfg.cmd_resample_steps
        info["command"] = jp.where(resample, self.sample_command(k_cmd), info["command"])
        info["step"] = jp.where(done | resample, 0, info["step"])
        info["feet_air_time"] *= ~contact
        info["last_contact"] = contact
        info["ref_contacts"] = ref["contacts"]
        del first_contact
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype))

    def _get_termination(self, data):
        up = data.xmat[self._torso][2, 2]
        tilted = up < jp.cos(jp.deg2rad(self._config.max_tilt_deg))
        bad = jp.array([geoms_colliding(data, g, self._floor) for g in self._bad]).any()
        return tilted | bad | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()

    # ------------------------------------------------------------------ observation
    def _get_obs(self, data, info, contact):
        cfg = self._config
        nl, sc = cfg.noise_config.level, cfg.noise_config.scales
        info["rng"], k1, k2, k3, k4, k5 = jax.random.split(info["rng"], 6)
        u = lambda k, shape: 2 * jax.random.uniform(k, shape) - 1
        gyro = self._sensor(data, "gyro")
        gravity = data.site_xmat[self._imu].T @ jp.array([0.0, 0.0, -1.0])
        imu = jp.concatenate([gyro + u(k1, (3,)) * nl * sc.gyro, gravity + u(k2, (3,)) * nl * sc.gravity])
        info["imu_history"] = jp.roll(info["imu_history"], 6).at[:6].set(imu)
        idx = jax.random.randint(k3, (), 0, cfg.noise_config.imu_max_delay + 1)
        imu_d = info["imu_history"].reshape((-1, 6))[idx]
        q_true = self._joint_angles(data)
        q_seen = q_true + info["joint_offset"] + u(k4, (self._nu,)) * nl * self._qnoise
        qd = data.qvel[self._vadr]
        qd_seen = qd + u(k5, (self._nu,)) * nl * sc.joint_vel
        ph = 2 * jp.pi * info["phase"]
        phase = jp.array([jp.sin(ph), jp.cos(ph), jp.sin(2 * ph), jp.cos(2 * ph)])
        state = jp.hstack([
            imu_d,                                            # gyro 3, gravity 3 (delayed, noisy)
            info["command"],                                  # 3
            q_seen - self._default,                           # 10
            qd_seen * cfg.dof_vel_scale,                      # 10
            info["last_act"], info["last_last_act"], info["last_last_last_act"],   # 30
            info["motor_targets"] - self._default,            # 10
            phase,                                            # 4
        ])
        feet_vel = jp.concatenate([self._sensor(data, f"{s}_foot_global_linvel") for s in "lr"])
        privileged = jp.hstack([
            state, gyro, gravity, self._heading_linvel(data), self._sensor(data, "global_angvel"),
            q_true - self._default, qd, data.qpos[2], data.actuator_force, contact, feet_vel, info["feet_air_time"],
            info["ref"], info["joint_offset"], info["vel_ema"],
        ])
        return {"state": state, "privileged_state": privileged}

    # ------------------------------------------------------------------ reward
    def _get_reward(self, data, action, info, contact):
        cfg = self._config.reward_config
        cmd = info["command"]
        lin = self._heading_linvel(data)
        avg = info["vel_ema"]                 # = instantaneous (vx, vy, wz) when vel_filter_tau is 0
        ang_local = data.qvel[3:6]
        moving = jp.linalg.norm(cmd) > 0.01
        q, qd = data.qpos[self._qadr], data.qvel[self._vadr]
        r = info["ref"]
        ref_q, ref_qd, ref_lin, ref_ang, ref_c = r[0:10], r[10:20], r[20:23], r[23:26], r[26:28]
        vy_err = jp.maximum(jp.abs(avg[1] - cmd[1]) - cfg.vy_deadband, 0.0)
        imitation = (jp.exp(-8.0 * jp.sum(jp.square(lin[:2] - ref_lin[:2]))) * 1.0
                     + jp.exp(-8.0 * jp.square(lin[2] - ref_lin[2])) * 1.0
                     + jp.exp(-2.0 * jp.sum(jp.square(ang_local[:2] - ref_ang[:2]))) * 0.5
                     + jp.exp(-2.0 * jp.square(ang_local[2] - ref_ang[2])) * 0.5
                     - 15.0 * jp.sum(jp.square(q - ref_q))
                     - 1e-3 * jp.sum(jp.square(qd - ref_qd))
                     + jp.sum(contact == (ref_c > 0.5)) * 1.0)
        return {
            "tracking_lin_vel": jp.exp(-(jp.square(avg[0] - cmd[0]) + jp.square(vy_err)) / cfg.tracking_sigma_lin),
            "tracking_ang_vel": jp.exp(-jp.square(avg[2] - cmd[2]) / cfg.tracking_sigma),
            "alive": jp.array(1.0),
            "imitation": jp.nan_to_num(imitation) * moving,
            "torques": jp.sum(jp.square(data.actuator_force)),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "action_acc": jp.sum(jp.square(action - 2 * info["last_act"] + info["last_last_act"])),
            "stand_still": (jp.sum(jp.abs(q - self._default)) + jp.sum(jp.abs(qd))) * (~moving),
            # head steadiness: squared torso roll (rad^2), i.e. the side-to-side rock; weight 0 = off
            "torso_roll": jp.square(jp.arctan2(data.xmat[self._torso][2, 1], data.xmat[self._torso][2, 2])),
            # round 4: sideways speed of the top of the head (heading frame, m/s)^2; catches body shift as well as tilt
            "head_sway": jp.square(info["head_vy"]),
        }

    # ------------------------------------------------------------------ accessors
    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mjx_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model
