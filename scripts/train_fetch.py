"""Train SAC + HER on a Gymnasium-Robotics Fetch task (state-based) and plot the success rate.

Usage:
    python scripts/train_fetch.py --env FetchReach-v4 --steps 20000
Outputs go to runs/<env>_<algo>_seed<seed>/ (model, eval log, success-rate plot).
"""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

gym.register_envs(gymnasium_robotics)


class SaveStats(BaseCallback):
    """Called by EvalCallback on a new best model: save the matching VecNormalize statistics."""

    def __init__(self, venv, path):
        super().__init__()
        self.venv, self.path = venv, path

    def _on_step(self):
        self.venv.save(self.path)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="FetchReach-v4")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tag", default="", help="suffix for the output folder, e.g. _lr3e-4")
    p.add_argument("--norm", action="store_true", help="normalise the inputs with running mean/std (VecNormalize)")
    args = p.parse_args()

    out = Path("runs") / f"{args.env}_sac_her_seed{args.seed}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    if args.norm:
        env = VecNormalize(DummyVecEnv([lambda: Monitor(gym.make(args.env))]), norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env = VecNormalize(DummyVecEnv([lambda: Monitor(gym.make(args.env))]), norm_obs=True, norm_reward=False,
                                clip_obs=10.0, training=False)
    else:
        env = Monitor(gym.make(args.env))
        eval_env = Monitor(gym.make(args.env))

    model = SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_rate=args.lr,
        buffer_size=1_000_000,
        batch_size=256,
        gamma=0.95,
        tau=0.05,
        learning_starts=1_000,
        policy_kwargs=dict(net_arch=[256, 256, 256]),
        seed=args.seed,
        verbose=0,
    )

    eval_cb = EvalCallback(
        eval_env,
        eval_freq=args.eval_every,
        n_eval_episodes=args.eval_episodes,
        log_path=str(out),
        best_model_save_path=str(out),
        deterministic=True,
        verbose=1,
        callback_on_new_best=SaveStats(env, str(out / "vecnormalize_best.pkl")) if args.norm else None,
    )

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=eval_cb, progress_bar=False)
    minutes = (time.time() - t0) / 60
    model.save(out / "final_model")
    if args.norm:
        env.save(str(out / "vecnormalize_final.pkl"))

    data = np.load(out / "evaluations.npz")
    steps = data["timesteps"]
    success = data["successes"].mean(axis=1)
    summary = {
        "env": args.env,
        "algo": "SAC+HER",
        "normalised_inputs": args.norm,
        "lr": args.lr,
        "seed": args.seed,
        "total_steps": args.steps,
        "train_minutes": round(minutes, 1),
        "final_success_rate": float(success[-1]),
        "first_step_with_100pct": int(steps[np.argmax(success >= 1.0)]) if (success >= 1.0).any() else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(steps, success * 100, marker="o", ms=3)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"success rate (%), {args.eval_episodes} eval episodes")
    ax.set_title(f"{args.env}: SAC + HER (seed {args.seed})")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "success_rate.png", dpi=150)


if __name__ == "__main__":
    main()
