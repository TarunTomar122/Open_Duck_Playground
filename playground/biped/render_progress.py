"""'How it learned' video: several training snapshots drive the same route side by side.

Route (same for every snapshot, no pushes, start standing): stand 1 s, forward 0.10 m/s 4 s, turn left 0.8 rad/s 3 s,
backward 0.08 m/s 3 s, stand 1 s. Each panel is labelled with how long it had trained. A snapshot that falls freezes
with "fell".

    JAX_PLATFORMS=cpu ../.venv/bin/python -m playground.biped.render_progress runs/walk150m_2080 [n_panels=6] [out.mp4]
"""
import json
import pickle
import sys
from pathlib import Path

import imageio.v2 as iio
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from PIL import Image, ImageDraw

from playground.biped import joystick

ROUTE = [(1.0, (0.0, 0.0, 0.0), "stand"), (4.0, (0.10, 0.0, 0.0), "walk forward"), (3.0, (0.0, 0.0, 0.8), "turn left"),
         (3.0, (-0.08, 0.0, 0.0), "walk backward"), (1.0, (0.0, 0.0, 0.0), "stand")]
PW, PH = 400, 300
# "big" mode (for posting): larger panels, bold coloured stage banners (one colour per panel, red -> green)
BIG = "big" in sys.argv
if BIG:
    PW, PH = 640, 480
BANNER = [(200, 60, 50), (225, 130, 30), (190, 160, 20), (40, 150, 70)]


def _font(size, bold=True):
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Helvetica.ttc",
              "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _pad_norm(norm, n_priv):
    """Older snapshots were trained with fewer critic-only inputs (round 3 added 3). The policy never reads them, so
    pad their normalizer stats (mean 0, std 1) to today's size so the same env can play old and new snapshots."""
    def pad(x, fill):
        x = np.asarray(x)
        return np.concatenate([x, np.full(n_priv - x.shape[0], fill, x.dtype)]) if x.shape[0] < n_priv else x
    return norm.replace(mean={**norm.mean, "privileged_state": pad(norm.mean["privileged_state"], 0.0)},
                        std={**norm.std, "privileged_state": pad(norm.std["privileged_state"], 1.0)},
                        summed_variance={**norm.summed_variance,
                                         "privileged_state": pad(norm.summed_variance["privileged_state"], 0.0)})


def schedule(dt):
    cmds, names = [], []
    for secs, c, name in ROUTE:
        n = int(round(secs / dt))
        cmds += [c] * n; names += [name] * n
    return jp.array(cmds), names


def main():
    run = Path(sys.argv[1])
    n_panels = int(next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("n_panels=")), 6))
    out = next((a for a in sys.argv[2:] if a.endswith(".mp4")), str(run / "learning_progress.mp4"))
    cfg = joystick.default_config()
    cfg.push_config.enable = False
    cfg.rsi = False
    env = joystick.Joystick(config=cfg)
    cmds, names = schedule(env.dt)
    nets = ppo_networks.make_ppo_networks(env.observation_size, env.action_size,
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=(512, 256, 128),
                                          value_hidden_layer_sizes=(512, 256, 128),
                                          policy_obs_key="state", value_obs_key="privileged_state")
    make_policy = ppo_networks.make_inference_fn(nets)

    @jax.jit
    def rollout(params, key):
        policy = make_policy(params, deterministic=True)
        return _rollout(policy, key)

    @jax.jit
    def rollout_random(params, key):        # how an untrained policy acts during training: sampling its wide noise
        return _rollout(make_policy(params, deterministic=False), key)

    def _rollout(policy, key):
        s = env.reset(key)
        s.info["command"] = cmds[0]

        def body(carry, cmd):
            s, fell, k = carry
            k, k1 = jax.random.split(k)
            s.info["command"] = cmd
            s.info["step"] = 0                       # stop the env from resampling its own command
            a, _ = policy(s.obs, k1)
            s2 = env.step(s, a)
            fell2 = fell | (s2.done > 0.5)
            s = jax.tree_util.tree_map(lambda x, y: jp.where(fell2, x, y), s, s2)   # freeze after a fall
            return (s, fell2, k), (s.data.qpos, fell2)

        _, (qs, fells) = jax.lax.scan(body, (s, jp.array(False), key), cmds)
        return qs, fells

    ckpts = sorted(run.glob("params_*.pkl"))
    prog = [json.loads(l) for l in open(run / "progress.jsonl")] if (run / "progress.jsonl").exists() else []
    wall = {r["step"]: r["wall_s"] for r in prog}
    steps_arg = next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("steps=")), None)
    ck_arg = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("ckpts=")), None)
    labels = next((a.split("=", 1)[1].split("|") for a in sys.argv[2:] if a.startswith("labels=")), None)
    if ck_arg:         # compare snapshots from different runs: ckpts=a.pkl,b.pkl labels="x|y"
        pick = [Path(c) for c in ck_arg.split(",")]
    elif steps_arg:      # e.g. steps=0,10813440,151388160  (0 = untrained: random policy weights)
        want = [int(x) for x in steps_arg.split(",")]
        pick = ["untrained" if w == 0 else next(c for c in ckpts if int(c.stem.split("_")[1]) == w) for w in want]
    else:
        pick = [ckpts[i] for i in sorted(set(np.linspace(0, len(ckpts) - 1, n_panels).round().astype(int)))]
    m = env.mj_model
    ren = mujoco.Renderer(m, PH, PW)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    d = mujoco.MjData(m)
    panels = []
    f_head, f_foot = _font(26), _font(20, bold=False)
    for ck in pick:
        if ck == "untrained":
            step, ref = 0, pickle.load(open(ckpts[0], "rb"))
            params = (ref[0], nets.policy_network.init(jax.random.PRNGKey(1)))
        else:
            step, params = int(ck.stem.split("_")[1]), pickle.load(open(ck, "rb"))
        params = (_pad_norm(params[0], env.observation_size["privileged_state"][0]), params[1])
        qs, fells = (rollout_random if step == 0 else rollout)((params[0], params[1]), jax.random.PRNGKey(0))
        qs, fells = np.asarray(qs), np.asarray(fells)
        t_min = min((w for s_, w in wall.items() if s_ >= step), default=None)
        if labels:
            label = labels[pick.index(ck)]
        elif False:
            pass
        else:
          label = ("untrained (random brain, acting randomly)" if step == 0 else
                 f"{step / 1e6:5.1f}M steps" + (f" ({t_min / 60:.0f} min of training)" if t_min is not None else ""))
        frames = []
        for i in (range(0, len(qs), 1) if "novideo" not in sys.argv else []):
            d.qpos[:] = qs[i]; mujoco.mj_forward(m, d)
            cam = mujoco.MjvCamera(); cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.11]
            cam.distance, cam.azimuth, cam.elevation = 0.75, 150, -15
            ren.update_scene(d, cam, opt)
            im = Image.fromarray(ren.render()); dr = ImageDraw.Draw(im)
            if BIG:
                dr.rectangle([0, 0, PW, 44], fill=BANNER[pick.index(ck) % len(BANNER)])
                dr.text((12, 8), label, fill=(255, 255, 255), font=f_head)
                dr.text((12, PH - 30), names[i] + ("   FELL" if fells[i] else ""), fill=(200, 30, 30) if fells[i] else (60, 60, 60), font=f_foot)
                dr.rectangle([0, 0, PW - 1, PH - 1], outline=(255, 255, 255), width=3)
            else:
                dr.rectangle([0, 0, PW, 20], fill=(250, 250, 248)); dr.text((6, 4), label, fill=(20, 20, 20))
                dr.text((6, PH - 16), names[i] + ("   FELL" if fells[i] else ""), fill=(200, 30, 30) if fells[i] else (40, 40, 40))
            frames.append(np.array(im))
        dist = np.hypot(*(qs[-1][:2] - qs[0][:2]))
        # what it actually did on each leg of the route (heading-frame speed, yaw rate)
        yaw = np.unwrap([np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)) for q in qs])
        segs, i0 = [], 0
        for secs, c, nm in ROUTE:
            n = int(round(secs / env.dt)); a, b = i0 + n // 4, i0 + n - 1; i0 += n
            if c == (0.0, 0.0, 0.0):
                continue
            th = yaw[a:b].mean(); dxy = qs[b, :2] - qs[a, :2]; T = (b - a) * env.dt
            vx = (np.cos(th) * dxy[0] + np.sin(th) * dxy[1]) / T
            segs.append(f"{nm}: vx {vx:+.3f}/{c[0]:+.2f} wz {(yaw[b] - yaw[a]) / T:+.2f}/{c[2]:+.2f}")
        tilt = max(np.degrees(np.arccos(np.clip(1 - 2 * (q[4] ** 2 + q[5] ** 2), -1, 1))) for q in qs)
        # rocking while walking forward: torso roll amplitude (half peak-to-peak) and head side-to-side sway
        n0 = int(round(ROUTE[0][0] / env.dt)); n1 = n0 + int(round(ROUTE[1][0] / env.dt))
        seg = qs[n0 + (n1 - n0) // 4:n1]
        roll = np.degrees([np.arctan2(2 * (q[3] * q[4] + q[5] * q[6]), 1 - 2 * (q[4] ** 2 + q[5] ** 2)) for q in seg])
        gc = m.geom("torso_col").id
        top = m.geom_pos[gc] + np.array([0, 0, m.geom_size[gc][2]])          # top of the head, torso frame
        head = []
        for q in seg:
            d.qpos[:] = q; mujoco.mj_kinematics(m, d)
            th = np.arctan2(d.xmat[env._torso][3], d.xmat[env._torso][0])
            p = d.xpos[env._torso] + d.xmat[env._torso].reshape(3, 3) @ top
            head.append(-np.sin(th) * p[0] + np.cos(th) * p[1])               # sideways, in the heading frame
        segs.append(f"rock +-{np.ptp(roll) / 2:.1f} deg, head sway {1000 * np.ptp(np.array(head) - np.linspace(head[0], head[-1], len(head))):.0f} mm")
        print(f"{label.strip()}: fell {'yes at %.1fs' % (np.argmax(fells) * env.dt) if fells.any() else 'no'} | "
              + " | ".join(segs) + f" | max tilt {tilt:.0f} deg", flush=True)
        panels.append(frames)
    if "novideo" in sys.argv:
        return
    cols = 3 if len(panels) > 4 else 2
    rows = int(np.ceil(len(panels) / cols))
    blank = np.full((PH, PW, 3), 255, np.uint8)
    video = []
    for i in range(len(panels[0])):
        tiles = [p[i] for p in panels] + [blank] * (rows * cols - len(panels))
        video.append(np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]))
    iio.mimsave(out, video, fps=int(round(1 / env.dt)), macro_block_size=1)
    idx = np.linspace(0, len(video) - 1, 6).astype(int)
    Image.fromarray(np.vstack([np.hstack([video[k][::3, ::3] for k in idx[:3]]), np.hstack([video[k][::3, ::3] for k in idx[3:]])])).save(out.replace(".mp4", "_sheet.png"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
