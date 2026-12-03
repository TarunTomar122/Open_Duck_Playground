"""Train the biped walking policy with Brax PPO (MJX). Run from the Open_Duck_Playground folder.

    # Mac smoke test (CPU, ~10-15 min): 128 envs, 1M steps; checks shapes, NaNs, terminations, episode length
    JAX_PLATFORMS=cpu ../.venv/bin/python -m playground.biped.runner --smoke --output_dir runs/smoke
    # cluster (GPU): research report settings, 150M first look / 300M candidate
    python -m playground.biped.runner --num_timesteps 150000000 --output_dir runs/walk150m

PPO settings are the Duck's (= mujoco_playground's BerkeleyHumanoid config): 8192 envs, unroll 20, batch 256,
32 minibatches, 4 epochs, lr 3e-4, gamma 0.97, entropy 0.005, clip 0.2, grad norm 1.0, normalized observations,
(512, 256, 128) actor and privileged critic.
"""
import argparse
import functools
import json
import os
import pickle
import time
from pathlib import Path

import jax
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from mujoco_playground import wrapper

from playground.biped import joystick, randomize


def ppo_config(smoke: bool, num_timesteps: int):
    cfg = dict(num_timesteps=num_timesteps, num_evals=15, reward_scaling=1.0, episode_length=1000,
               normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32,
               num_updates_per_batch=4, discounting=0.97, learning_rate=3e-4, entropy_cost=0.005, num_envs=8192,
               batch_size=256, max_grad_norm=1.0, clipping_epsilon=0.2, num_resets_per_eval=1)
    if smoke:   # same algorithm, sized for a laptop CPU: 128 envs, ~100 updates in 1M steps
        cfg.update(num_timesteps=num_timesteps or 1_000_000, num_envs=128, batch_size=64, num_minibatches=8,
                   num_evals=6, num_eval_envs=16)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="runs/walk")
    p.add_argument("--num_timesteps", type=int, default=0)
    p.add_argument("--task", default="flat_terrain_backlash")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_envs", type=int, default=0, help="override (4096 on an 11 GB 2080 Ti)")
    p.add_argument("--gait_table", default="", help="gait table .npz (default sim/gait_grid.npz)")
    p.add_argument("--set", nargs="*", default=[], help="env config overrides, e.g. reward_config.scales.torso_roll=-5")
    args = p.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.makedirs(".tmp/jax_cache", exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", ".tmp/jax_cache")
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    env_cfg = joystick.default_config()
    if args.gait_table:
        env_cfg.gait_table = str(Path(args.gait_table).resolve())
    for kv in args.set:
        k, v = kv.split("=")
        node = env_cfg
        *path, leaf = k.split(".")
        for part in path:
            node = node[part]
        node[leaf] = type(node[leaf])(float(v)) if isinstance(node[leaf], (int, float)) else v
    env = joystick.Joystick(task=args.task, config=env_cfg)
    eval_env = joystick.Joystick(task=args.task, config=env_cfg)
    cfg = ppo_config(args.smoke, args.num_timesteps or (1_000_000 if args.smoke else 150_000_000))
    if args.num_envs:
        cfg["num_envs"] = args.num_envs
    obs_size = {k: v for k, v in env.observation_size.items()}
    print(f"devices {jax.devices()} | obs {obs_size} | actions {env.action_size} | ppo {cfg}", flush=True)
    (out / "config.json").write_text(json.dumps({"ppo": cfg, "env": env._config.to_dict(), "obs": str(obs_size)}, indent=1))

    log = open(out / "progress.jsonl", "a")
    t0 = time.time()

    def progress(step, metrics):
        row = {"step": int(step), "wall_s": round(time.time() - t0, 1)}
        row.update({k: float(v) for k, v in metrics.items() if np.ndim(v) == 0})
        log.write(json.dumps(row) + "\n"); log.flush()
        bad = [k for k, v in row.items() if isinstance(v, float) and not np.isfinite(v)]
        print(f"step {step:>10,d}  {row['wall_s']:7.1f}s  eval reward {row.get('eval/episode_reward', float('nan')):8.2f}"
              f"  eval ep len {row.get('eval/avg_episode_length', float('nan')):6.1f}"
              f"  {'NaN/inf in ' + ','.join(bad) if bad else ''}", flush=True)

    def save(step, make_policy, params):
        with open(out / f"params_{int(step):012d}.pkl", "wb") as f:
            pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)

    net = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(512, 256, 128),
                            value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state",
                            value_obs_key="privileged_state")
    make_inference_fn, params, metrics = ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=randomize.make_randomizer(env.mj_model), network_factory=net,
        progress_fn=progress, policy_params_fn=save, seed=args.seed, **cfg)
    save(cfg["num_timesteps"], None, params)
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
