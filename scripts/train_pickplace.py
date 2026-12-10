"""Train TQC/SAC + HER on FetchPickAndPlace-v4 (state-based), with observation normalisation.

Settings follow the rl-baselines3-zoo entry for FetchPickAndPlace (TQC, HER n_sampled_goal=4 'future',
gamma 0.95, tau 0.05, lr 1e-3, 3x512 net, normalised inputs); the batch size is smaller than the zoo's 2048 to fit a CPU/MPS budget.

Usage:
    python scripts/train_pickplace.py --steps 300000 --seed 0 --device cpu
Outputs go to runs/pickplace/<algo>_seed<seed><tag>/ (best_model.zip, vecnormalize_best.pkl, evaluations.npz, log).
"""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from sb3_contrib import TQC
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

gym.register_envs(gymnasium_robotics)
ENV = "FetchPickAndPlace-v4"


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
    p.add_argument("--algo", default="tqc", choices=["tqc", "sac"])
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--net", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--tag", default="")
    a = p.parse_args()

    out = Path("runs/pickplace") / f"{a.algo}_seed{a.seed}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    env = VecNormalize(DummyVecEnv([lambda: Monitor(gym.make(ENV))]), norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env = VecNormalize(DummyVecEnv([lambda: Monitor(gym.make(ENV))]), norm_obs=True, norm_reward=False,
                            clip_obs=10.0, training=False)
    eval_env.seed(12345)  # fixed held-out start states for every evaluation

    Algo = TQC if a.algo == "tqc" else SAC
    model = Algo(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_rate=a.lr, buffer_size=1_000_000, batch_size=a.batch, gamma=0.95, tau=0.05,
        learning_starts=1_000,
        policy_kwargs=dict(net_arch=[a.net] * 3, **(dict(n_critics=2) if a.algo == "tqc" else {})),
        seed=a.seed, device=a.device, verbose=0,
    )
    eval_cb = EvalCallback(
        eval_env, eval_freq=a.eval_every, n_eval_episodes=a.eval_episodes, log_path=str(out),
        best_model_save_path=str(out), deterministic=True, verbose=1,
        callback_on_new_best=SaveStats(env, str(out / "vecnormalize_best.pkl")))

    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=eval_cb, progress_bar=False)
    minutes = (time.time() - t0) / 60
    model.save(out / "final_model")
    env.save(str(out / "vecnormalize_final.pkl"))
    d = np.load(out / "evaluations.npz")
    succ = d["successes"].mean(axis=1)
    summary = dict(env=ENV, algo=f"{a.algo.upper()}+HER", seed=a.seed, total_steps=a.steps, train_minutes=round(minutes, 1),
                   eval_episodes=a.eval_episodes, best_success=float(succ.max()),
                   best_step=int(d["timesteps"][succ.argmax()]), final_success=float(succ[-1]),
                   steps_per_second=round(a.steps / (minutes * 60), 1), args=vars(a))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
