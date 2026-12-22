"""Raw vs normalised inputs on FetchReach-v4: training stability and SHAP, side by side.

Run from the repo root after training (scripts/train_fetch.py with and without --norm):
    /Users/maryamtavasoli/mujoco311-env/bin/python src/xai/shap_reach_compare.py

For a run trained with normalised inputs, the explained function is raw state -> fixed normalisation (the saved
VecNormalize statistics of the best checkpoint) -> actor. SHAP values are in action units, and for expected
gradients a per-input shift and scale does not change them, so the values equal those of the actor on the
normalised inputs (apart from the clip at 10, which the states here never reach). This keeps every check of
shap_reach.py (moving the target by 5 cm, etc.) in metres for both kinds of run.

Writes runs/shap_reach_compare/ (summary.json, results.md, training_curves.png).
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import gymnasium as gym
from stable_baselines3 import SAC

sys.path.insert(0, str(Path(__file__).parent))
from shap_reach import ENV, KEYS, ACTIONS, Actor, flat, sanity  # noqa: E402

OUT = Path("runs/shap_reach_compare")
RUNS = [("raw", "lr 1e-3", ""), ("raw", "lr 3e-4", "_lr3e-4"), ("normalised", "lr 1e-3", "_norm"), ("normalised", "lr 3e-4", "_norm_lr3e-4")]
SEEDS = [0, 1, 2]


class NormActor(torch.nn.Module):
    def __init__(self, actor, mean, std, clip):
        super().__init__()
        self.actor, self.clip = actor, clip
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.actor(torch.clamp((x - self.mean) / self.std, -self.clip, self.clip))


def load(run_dir):
    env = gym.make(ENV)
    model = SAC.load(run_dir / "best_model.zip", env=env, device="cpu", custom_objects={"buffer_size": 1000})
    net, norm = Actor(model.actor).eval(), None
    stats = run_dir / "vecnormalize_best.pkl"
    if stats.exists():
        vn = pickle.loads(stats.read_bytes())
        mean = np.concatenate([vn.obs_rms[k].mean.ravel() for k in KEYS])
        std = np.sqrt(np.concatenate([vn.obs_rms[k].var.ravel() for k in KEYS]) + vn.epsilon)
        norm = (mean, std, vn.clip_obs)
        net = NormActor(net, *norm).eval()
    return model, env, net, norm


def rollouts(model, env, norm, n_episodes, seed):
    X, A, ep, t, succ = [], [], [], [], []
    for i in range(n_episodes):
        o, _ = env.reset(seed=seed + i)
        for k in range(50):
            x = flat(o)
            if norm is None:
                inp = o
            else:
                z = np.clip((x - norm[0]) / norm[1], -norm[2], norm[2]).astype(np.float32)
                inp = {"achieved_goal": z[0:3], "desired_goal": z[3:6], "observation": z[6:16]}
            a, _ = model.predict(inp, deterministic=True)
            X.append(x); A.append(a[:3]); ep.append(i); t.append(k)
            o, _, _, _, info = env.step(a)
        succ.append(bool(info["is_success"]))
    return np.array(X), np.array(A), np.array(ep), np.array(t), np.array(succ)


def explain(run_dir):
    torch.manual_seed(0); np.random.seed(0)
    model, env, net, norm = load(run_dir)
    X, A, ep, t, succ = rollouts(model, env, norm, 100, 1000)
    Xb_all, *_ = rollouts(model, env, norm, 20, 5000)
    rng = np.random.RandomState(0)
    bg = Xb_all[rng.choice(len(Xb_all), 200, replace=False)]
    with torch.no_grad():
        f = net(torch.tensor(X)).numpy()
    assert np.abs(f - A).max() < 1e-4, np.abs(f - A).max()
    clipped = 0 if norm is None else int((np.abs((X - norm[0]) / norm[1]) > norm[2]).sum())
    sv = np.array(shap.GradientExplainer(net, torch.tensor(bg)).shap_values(torch.tensor(X), nsamples=200, rseed=0))
    if sv.shape[0] != len(X):
        sv = np.transpose(sv, (1, 2, 0))
    with torch.no_grad():
        base = net(torch.tensor(bg)).numpy().mean(0)
    add_err = np.abs(sv.sum(1) + base - f)
    idx = rng.choice(len(X), 30, replace=False)
    fn = lambda z: net(torch.tensor(z, dtype=torch.float32)).detach().numpy()
    ksv = np.array(shap.KernelExplainer(fn, bg[:100]).shap_values(X[idx], nsamples=2000, silent=True))
    if ksv.shape[0] != len(idx):
        ksv = np.transpose(ksv, (1, 2, 0))
    kcorr = [float(np.corrcoef(ksv[:, :, j].ravel(), sv[idx][:, :, j].ravel())[0, 1]) for j in range(3)]
    return dict(X=X, A=A, ep=ep, t=t, succ=succ, sv=sv, base=base, add_err=add_err, kcorr=kcorr, net=net, clipped=clipped)


def training(run_dir):
    d = np.load(run_dir / "evaluations.npz")
    steps, s = d["timesteps"], d["successes"].mean(axis=1)
    first = int(steps[np.argmax(s >= 1.0)]) if (s >= 1.0).any() else None
    after = s[np.argmax(s >= 1.0):] if first else s
    return dict(steps=steps.tolist(), success=s.tolist(), first_100=first, min_after_first_100=float(after.min()),
                evals_below_80_after_first_100=int((after < 0.8).sum()) if first else None, final=float(s[-1]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, rows = {}, []
    for kind, lr, tag in RUNS:
        for seed in SEEDS:
            run_dir = Path("runs") / f"{ENV}_sac_her_seed{seed}{tag}"
            if not (run_dir / "best_model.zip").exists():
                print("missing", run_dir); continue
            tr = training(run_dir)
            r = explain(run_dir); sa = sanity(r)
            sv = r["sv"]
            copies = [float(np.abs(sv[:, i, i]).mean()) for i in range(3)], [float(np.abs(sv[:, 6 + i, i]).mean()) for i in range(3)]
            key = f"{kind} {lr} seed{seed}"
            summary[key] = dict(training=tr, success_100_new_episodes=float(r["succ"].mean()),
                                additivity_mean_abs_error=float(r["add_err"].mean()), kernel_vs_gradient_corr=r["kcorr"],
                                inputs_beyond_clip=r["clipped"], max_abs_shap=float(np.abs(sv).max()),
                                gripper_copy_split_achieved_goal_vs_grip_pos=copies, sanity=sa)
            rows.append((kind, lr, seed, tr, r, sa, copies))
            print(key, "done", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
    pct = lambda v: " / ".join(f"{100 * x:.0f}" for x in v)
    md = ["# FetchReach: raw vs normalised inputs (SAC + HER, 20,000 steps)", "",
          "Values per action are dx / dy / dz. Own-axis share = part of the total |SHAP| carried by the target and the two gripper copies on the same axis.", "",
          "| inputs | lr | seed | first 100 % | lowest success after it | evals < 80 % after it | success on 100 new | own-axis share % | velocity+fingers % | additivity error | Kernel vs Gradient corr | target +5 cm -> own action | max abs SHAP | gripper copies split (dx) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kind, lr, seed, tr, r, sa, copies in rows:
        J = np.array(sa["mean_action_change_for_goal_plus_5cm__rows_action_cols_goal_axis"])
        md.append(f"| {kind} | {lr} | {seed} | {tr['first_100']} | {100 * tr['min_after_first_100']:.0f} % | {tr['evals_below_80_after_first_100']} | "
                  f"{100 * r['succ'].mean():.0f} % | {pct(sa['share_own_axis_position'])} | {f2([100 * x for x in sa['share_velocity_and_fingers']])} | "
                  f"{r['add_err'].mean():.3f} | {f2(r['kcorr'])} | {f2(np.diag(J))} | {np.abs(r['sv']).max():.2f} | {copies[0][0]:.2f} vs {copies[1][0]:.2f} |")
    (OUT / "results.md").write_text("\n".join(md) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    for ai, (kind, lr, tag) in enumerate(RUNS):
        ax = axes[ai // 2][ai % 2]
        for seed in SEEDS:
            k = f"{kind} {lr} seed{seed}"
            if k in summary:
                tr = summary[k]["training"]; ax.plot(tr["steps"], 100 * np.array(tr["success"]), marker="o", ms=2, label=f"seed {seed}")
        ax.set_title(f"{kind} inputs, {lr}"); ax.set_ylim(-5, 105); ax.grid(alpha=.3)
    for ax in axes[1]: ax.set_xlabel("environment steps")
    for ax in axes[:, 0]: ax.set_ylabel("success (%), 20 eval episodes")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("FetchReach, SAC + HER: raw vs normalised inputs, two learning rates"); fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150)


if __name__ == "__main__":
    main()
