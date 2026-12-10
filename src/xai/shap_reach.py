"""SHAP explanation of the trained FetchReach-v4 SAC+HER actor.

Run from the repo root:
    /Users/maryamtavasoli/mujoco311-env/bin/python src/xai/shap_reach.py

What it does
  1. loads best_model.zip of each seed (seed 0 is the main one, the others are a consistency check),
  2. collects states from deterministic rollouts (explain set: 100 episodes, background set: 200 states
     from different episodes),
  3. computes SHAP values of the deterministic actor output tanh(mu(x)) for the 3 movement dims,
     with shap.GradientExplainer (expected gradients), and checks them against KernelExplainer,
  4. writes figures and raw numbers to runs/shap_reach/.
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from stable_baselines3 import SAC

gym.register_envs(gymnasium_robotics)
ENV = "FetchReach-v4"
OUT = Path("runs/shap_reach")

# SB3 concatenates the dict keys in the order of observation_space.spaces (alphabetical for gym.spaces.Dict):
# achieved_goal (3), desired_goal (3), observation (10). No normalisation is applied to Box inputs.
KEYS = ["achieved_goal", "desired_goal", "observation"]
FEATURES = (
    ["achieved_goal_x", "achieved_goal_y", "achieved_goal_z"]
    + ["desired_goal_x", "desired_goal_y", "desired_goal_z"]
    + ["grip_pos_x", "grip_pos_y", "grip_pos_z", "finger_r_pos", "finger_l_pos"]
    + ["grip_vel_x", "grip_vel_y", "grip_vel_z", "finger_r_vel", "finger_l_vel"]
)
ACTIONS = ["dx", "dy", "dz"]  # 4th action dim (gripper) is ignored by the env in Reach (block_gripper=True)


def load(seed):
    env = gym.make(ENV)
    path = f"runs/{ENV}_sac_her_seed{seed}/best_model.zip"
    model = SAC.load(path, env=env, device="cpu", custom_objects={"buffer_size": 1000})
    assert list(model.observation_space.spaces.keys()) == KEYS
    return model, env


def flat(o):
    return np.concatenate([o[k].ravel() for k in KEYS]).astype(np.float32)


class Actor(torch.nn.Module):
    """x (16) -> deterministic action dims dx, dy, dz = tanh(mu(latent_pi(x)))[:3]. Same as model.predict."""

    def __init__(self, actor):
        super().__init__()
        self.net, self.mu = actor.latent_pi, actor.mu

    def forward(self, x):
        return torch.tanh(self.mu(self.net(x)))[:, :3]


def rollouts(model, env, n_episodes, seed):
    X, A, ep, t, succ = [], [], [], [], []
    for i in range(n_episodes):
        o, _ = env.reset(seed=seed + i)
        for k in range(50):
            a, _ = model.predict(o, deterministic=True)
            X.append(flat(o)); A.append(a[:3]); ep.append(i); t.append(k)
            o, r, term, trunc, info = env.step(a)
        succ.append(bool(info["is_success"]))
    return np.array(X), np.array(A), np.array(ep), np.array(t), np.array(succ)


def explain(seed, n_explain_ep=100, n_bg=200):
    torch.manual_seed(0); np.random.seed(0)
    model, env = load(seed)
    net = Actor(model.actor).eval()
    X, A, ep, t, succ = rollouts(model, env, n_explain_ep, seed=1000)
    Xb_all, *_ = rollouts(model, env, 20, seed=5000)  # separate episodes for the background
    rng = np.random.RandomState(0)
    bg = Xb_all[rng.choice(len(Xb_all), n_bg, replace=False)]

    # model.predict must equal our wrapper
    with torch.no_grad():
        f = net(torch.tensor(X)).numpy()
    assert np.abs(f - A).max() < 1e-4, np.abs(f - A).max()

    ex = shap.GradientExplainer(net, torch.tensor(bg))
    sv = np.array(ex.shap_values(torch.tensor(X), nsamples=200, rseed=0))  # (n, 16, 3) or (3, n, 16)
    if sv.shape[0] != len(X):
        sv = np.transpose(sv, (1, 2, 0))
    with torch.no_grad():
        base = net(torch.tensor(bg)).numpy().mean(0)
    add_err = np.abs(sv.sum(1) + base - f)  # additivity check

    # cross-check with KernelExplainer on a small subset (model-agnostic, 16 features)
    idx = rng.choice(len(X), 30, replace=False)
    fn = lambda z: net(torch.tensor(z, dtype=torch.float32)).detach().numpy()
    kex = shap.KernelExplainer(fn, bg[:100])
    ksv = np.array(kex.shap_values(X[idx], nsamples=2000, silent=True))
    if ksv.shape[0] != len(idx):
        ksv = np.transpose(ksv, (1, 2, 0))
    kcorr = [float(np.corrcoef(ksv[:, :, j].ravel(), sv[idx][:, :, j].ravel())[0, 1]) for j in range(3)]
    return dict(model=model, env=env, net=net, X=X, A=A, ep=ep, t=t, succ=succ, bg=bg, sv=sv, base=base,
                add_err=add_err, kcorr=kcorr, idx=idx, ksv=ksv)


def sanity(r):
    X, A, sv, net = r["X"], r["A"], r["sv"], r["net"]
    ag, dg, pos, vel = X[:, 0:3], X[:, 3:6], X[:, 6:9], X[:, 11:14]
    diff = dg - ag
    res = {}
    # 1. does the action point from gripper to goal?
    res["corr_action_vs_goal_minus_gripper"] = [float(np.corrcoef(A[:, i], diff[:, i])[0, 1]) for i in range(3)]
    # 2. share of mean|SHAP| carried by own-axis position features (desired_goal_i, achieved_goal_i, grip_pos_i)
    mabs = np.abs(sv).mean(0)  # (16, 3)
    own, cross_pos, other = [], [], []
    for i in range(3):
        o_idx = [i, 3 + i, 6 + i]
        c_idx = [j for a in range(3) if a != i for j in (a, 3 + a, 6 + a)]
        rest = [j for j in range(16) if j not in o_idx + c_idx]
        tot = mabs[:, i].sum()
        own.append(float(mabs[o_idx, i].sum() / tot)); cross_pos.append(float(mabs[c_idx, i].sum() / tot))
        other.append(float(mabs[rest, i].sum() / tot))
    res["share_own_axis_position"] = own
    res["share_other_axes_position"] = cross_pos
    res["share_velocity_and_fingers"] = other
    # 3. sign and size of the credit. grip_pos_i (observation) and achieved_goal_i are the same number,
    #    so the network sees the gripper position twice; their SHAP values are added up to one "gripper_i" value.
    grip_sv = sv[:, 0:3, :] + sv[:, 6:9, :]
    goal_sv = sv[:, 3:6, :]
    res["corr_shap_goal_i_vs_goal_i__expect_positive"] = [float(np.corrcoef(goal_sv[:, i, i], dg[:, i])[0, 1]) for i in range(3)]
    res["corr_shap_gripper_i_vs_gripper_i__expect_negative"] = [float(np.corrcoef(grip_sv[:, i, i], ag[:, i])[0, 1]) for i in range(3)]
    res["mean_abs_shap_goal_i"] = [float(np.abs(goal_sv[:, i, i]).mean()) for i in range(3)]
    res["mean_abs_shap_gripper_i_summed_ag_plus_pos"] = [float(np.abs(grip_sv[:, i, i]).mean()) for i in range(3)]
    own_sum = goal_sv[:, np.arange(3), np.arange(3)] + grip_sv[:, np.arange(3), np.arange(3)]
    res["corr_own_axis_shap_sum_vs_action_minus_baseline"] = [float(np.corrcoef(own_sum[:, i], A[:, i] - r["base"][i])[0, 1]) for i in range(3)]
    res["mean_abs_shap_all_features_summed_goal_vs_gripper_other_axes"] = [
        float(np.abs(np.delete(goal_sv[:, :, i], i, axis=1)).sum(1).mean() + np.abs(np.delete(grip_sv[:, :, i], i, axis=1)).sum(1).mean()) for i in range(3)]
    # 3b. the first 5 steps of an episode are the moving phase; afterwards the gripper sits on the goal and the
    #     action is ~0, so goal and gripper credit cancel. Report both phases.
    early = r["t"] < 5
    res["moving_phase_steps_0_to_4"] = dict(
        mean_abs_action=[float(np.abs(A[early, i]).mean()) for i in range(3)],
        mean_abs_action_steps_5_to_49=[float(np.abs(A[~early, i]).mean()) for i in range(3)],
        mean_abs_shap_goal_i=[float(np.abs(goal_sv[early, i, i]).mean()) for i in range(3)],
        mean_abs_shap_gripper_i=[float(np.abs(grip_sv[early, i, i]).mean()) for i in range(3)],
        share_own_axis_position_of_total=[float(np.abs(sv[early][:, [i, 3 + i, 6 + i], i]).sum(1).mean() / np.abs(sv[early][:, :, i]).sum(1).mean()) for i in range(3)],
    )
    # 4. intervention check (independent of SHAP): move the goal by +5 cm on axis j, mean change of action i
    J = np.zeros((3, 3))
    for j in range(3):
        Xp = X.copy(); Xp[:, 3 + j] += 0.05
        with torch.no_grad():
            J[:, j] = (net(torch.tensor(Xp)) - net(torch.tensor(X))).mean(0).numpy()
    res["mean_action_change_for_goal_plus_5cm__rows_action_cols_goal_axis"] = J.round(3).tolist()
    # 5. same for moving the gripper (achieved_goal AND grip_pos together, as a real move would)
    G = np.zeros((3, 3))
    for j in range(3):
        Xp = X.copy(); Xp[:, j] += 0.05; Xp[:, 6 + j] += 0.05
        with torch.no_grad():
            G[:, j] = (net(torch.tensor(Xp)) - net(torch.tensor(X))).mean(0).numpy()
    res["mean_action_change_for_gripper_plus_5cm__rows_action_cols_axis"] = G.round(3).tolist()
    return res


def fig_global(r, seed, path):
    mabs = np.abs(r["sv"]).mean(0)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8), sharex=False)
    for i, ax in enumerate(axs):
        order = np.argsort(mabs[:, i])
        ax.barh(np.array(FEATURES)[order], mabs[order, i], color="#3b6fb6")
        ax.set_title(f"{ACTIONS[i]}"); ax.set_xlabel("mean |SHAP| (action units)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"FetchReach-v4, SAC+HER seed {seed} (best checkpoint): global feature importance", y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_episode(r, seed, path, ep_id=None):
    ep = r["ep"]
    if ep_id is None:
        ep_id = 0
    m = ep == ep_id
    sv, A, t, X = r["sv"][m], r["A"][m], r["t"][m], r["X"][m]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for i in range(3):
        ax = axs[0, i]
        parts = {f"desired_goal_{'xyz'[i]}": sv[:, 3 + i, i], f"achieved_goal_{'xyz'[i]}": sv[:, i, i],
                 f"grip_pos_{'xyz'[i]}": sv[:, 6 + i, i], f"grip_vel_{'xyz'[i]}": sv[:, 11 + i, i]}
        used = {3 + i, i, 6 + i, 11 + i}
        parts["all other features"] = sv[:, [j for j in range(16) if j not in used], i].sum(1)
        for k, v in parts.items():
            ax.plot(t, v, label=k, lw=1.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"SHAP for {ACTIONS[i]}"); ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("SHAP value"); 
        ax.legend(fontsize=7)
        ax2 = axs[1, i]
        ax2.plot(t, A[:, i], label=f"action {ACTIONS[i]}", color="k")
        ax2.plot(t, (X[:, 3 + i] - X[:, i]) * 10, label="(goal - gripper) x 10 m", color="tab:red", ls="--")
        ax2.axhline(0, color="k", lw=0.5); ax2.set_xlabel("step in episode"); ax2.grid(alpha=0.3); ax2.legend(fontsize=7)
    fig.suptitle(f"One episode (seed {seed}, episode {ep_id}): SHAP per step (top) and what the policy did (bottom)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--main-seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for s in args.seeds:
        r = explain(s)
        sa = sanity(r)
        mabs = np.abs(r["sv"]).mean(0)
        summary[f"seed{s}"] = dict(
            success_on_100_explain_episodes=float(r["succ"].mean()),
            additivity_max_abs_error=float(r["add_err"].max()),
            additivity_mean_abs_error=float(r["add_err"].mean()),
            kernel_vs_gradient_corr_per_action=r["kcorr"],
            mean_abs_shap={ACTIONS[i]: dict(zip(FEATURES, mabs[:, i].round(4).tolist())) for i in range(3)},
            baseline_action=r["base"].round(4).tolist(),
            sanity=sa,
        )
        np.savez_compressed(OUT / f"shap_values_seed{s}.npz", shap=r["sv"], X=r["X"], actions=r["A"],
                            episode=r["ep"], step=r["t"], features=np.array(FEATURES), base=r["base"])
        fig_global(r, s, OUT / f"global_importance_seed{s}.png")
        fig_episode(r, s, OUT / f"episode_shap_seed{s}.png")
        print(f"seed {s}: mean add err {r['add_err'].mean():.4f}; success {r['succ'].mean():.2f}, additivity err {r['add_err'].max():.4f}, kernel corr {np.round(r['kcorr'], 3)}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
