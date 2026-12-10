"""SHAP explanation of the trained FetchPickAndPlace-v4 TQC+HER actor (same approach as shap_reach.py).

Run from the repo root (after scripts/train_pickplace.py):
    /Users/maryamtavasoli/mujoco311-env/bin/python src/xai/shap_pickplace.py --run runs/pickplace/tqc_seed0

Input layout (31 numbers). SB3 concatenates the dict keys in the order of observation_space.spaces
(alphabetical for gym.spaces.Dict): achieved_goal (3) = object position, desired_goal (3), observation (25).
The 25 values of "observation" follow gymnasium_robotics fetch_env._get_obs:
    grip_pos 3, object_pos 3, object_rel_pos 3 (object minus gripper), gripper_state 2 (finger joint positions),
    object_rot 3 (euler), object_velp 3 (object linear velocity relative to the gripper), object_velr 3 (object angular
    velocity), grip_velp 3 (gripper linear velocity), gripper_vel 2 (finger velocities).
The policy was trained on inputs normalised with VecNormalize (running mean/std, clip 10). The wrapper below applies
that normalisation, so SHAP values are for RAW inputs (metres, radians, ...) and in action units.
Action: dx, dy, dz of the gripper and the gripper command (-1 close, +1 open); tanh(mu) is the deterministic action.
"""
import argparse
import json
import pickle
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from sb3_contrib import TQC
from stable_baselines3 import SAC

gym.register_envs(gymnasium_robotics)
ENV = "FetchPickAndPlace-v4"
KEYS = ["achieved_goal", "desired_goal", "observation"]
XYZ = "xyz"
FEATURES = (
    [f"achieved_goal_(object)_{c}" for c in XYZ]
    + [f"desired_goal_{c}" for c in XYZ]
    + [f"grip_pos_{c}" for c in XYZ]
    + [f"obs_object_pos_{c}" for c in XYZ]
    + [f"object_rel_pos_{c}" for c in XYZ]
    + ["finger_r_pos", "finger_l_pos"]
    + [f"object_rot_{c}" for c in XYZ]
    + [f"object_vel_rel_gripper_{c}" for c in XYZ]
    + [f"object_ang_vel_{c}" for c in XYZ]
    + [f"grip_vel_{c}" for c in XYZ]
    + ["finger_r_vel", "finger_l_vel"]
)
assert len(FEATURES) == 31
ACTIONS = ["dx", "dy", "dz", "gripper"]
# groups for the summary (achieved_goal and obs object_pos are the same numbers, so they sit in one group)
GROUPS = {
    "gripper position": [6, 7, 8],
    "object position (2 copies)": [0, 1, 2, 9, 10, 11],
    "object minus gripper": [12, 13, 14],
    "target (desired goal)": [3, 4, 5],
    "finger positions": [15, 16],
    "object rotation": [17, 18, 19],
    "object velocities": [20, 21, 22, 23, 24, 25],
    "gripper velocity": [26, 27, 28],
    "finger velocities": [29, 30],
}


def load(run, env_obj):
    run = Path(run)
    summ = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    cls = SAC if summ.get("algo", "TQC+HER").startswith("SAC") else TQC
    model = cls.load(run / "best_model.zip", env=env_obj, device="cpu", custom_objects={"buffer_size": 1000})
    assert list(model.observation_space.spaces.keys()) == KEYS
    with open(run / "vecnormalize_best.pkl", "rb") as f:
        vn = pickle.load(f)
    return model, vn


def stats(vn):
    mean = np.concatenate([vn.obs_rms[k].mean.ravel() for k in KEYS]).astype(np.float32)
    var = np.concatenate([vn.obs_rms[k].var.ravel() for k in KEYS]).astype(np.float32)
    return mean, var, float(vn.epsilon), float(vn.clip_obs)


class Actor(torch.nn.Module):
    """raw x (31) -> normalise -> deterministic action tanh(mu(latent_pi(.))) (4 dims). Same as model.predict."""

    def __init__(self, actor, mean, var, eps, clip):
        super().__init__()
        self.net, self.mu = actor.latent_pi, actor.mu
        self.register_buffer("mean", torch.tensor(mean)); self.register_buffer("std", torch.tensor(np.sqrt(var + eps)))
        self.clip = clip

    def forward(self, x):
        z = torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)
        return torch.tanh(self.mu(self.net(z)))


def flat(o):
    return np.concatenate([o[k].ravel() for k in KEYS]).astype(np.float32)


def rollouts(model, vn, env, n_episodes, seed):
    X, A, ep, t, succ = [], [], [], [], []
    for i in range(n_episodes):
        o, _ = env.reset(seed=seed + i)
        for k in range(50):
            on = vn.normalize_obs({kk: v[None] for kk, v in o.items()})
            a, _ = model.predict(on, deterministic=True)
            X.append(flat(o)); A.append(a[0]); ep.append(i); t.append(k)
            o, r, term, trunc, info = env.step(a[0])
        succ.append(bool(info["is_success"]))
    return np.array(X), np.array(A), np.array(ep), np.array(t), np.array(succ)


def explain(run, n_explain_ep=100, n_bg=200, nsamples=1000):
    torch.manual_seed(0); np.random.seed(0)
    env = gym.make(ENV)
    model, vn = load(run, env)
    net = Actor(model.actor, *stats(vn)).eval()
    X, A, ep, t, succ = rollouts(model, vn, env, n_explain_ep, seed=1000)
    Xb_all, *_ = rollouts(model, vn, env, 20, seed=5000)
    rng = np.random.RandomState(0)
    bg = Xb_all[rng.choice(len(Xb_all), n_bg, replace=False)]
    with torch.no_grad():
        f = net(torch.tensor(X)).numpy()
    assert np.abs(f - A).max() < 1e-3, np.abs(f - A).max()
    ex = shap.GradientExplainer(net, torch.tensor(bg))
    sv = np.array(ex.shap_values(torch.tensor(X), nsamples=nsamples, rseed=0))
    if sv.shape[0] != len(X):
        sv = np.transpose(sv, (1, 2, 0))  # (n, 31, 4)
    with torch.no_grad():
        base = net(torch.tensor(bg)).numpy().mean(0)
    add_err = np.abs(sv.sum(1) + base - f)
    idx = rng.choice(len(X), 30, replace=False)
    fn = lambda z: net(torch.tensor(z, dtype=torch.float32)).detach().numpy()
    ksv = np.array(shap.KernelExplainer(fn, bg[:100]).shap_values(X[idx], nsamples=2000, silent=True))
    if ksv.shape[0] != len(idx):
        ksv = np.transpose(ksv, (1, 2, 0))
    kcorr = [float(np.corrcoef(ksv[:, :, j].ravel(), sv[idx][:, :, j].ravel())[0, 1]) for j in range(4)]
    return dict(net=net, X=X, A=A, ep=ep, t=t, succ=succ, bg=bg, sv=sv, base=base, add_err=add_err, kcorr=kcorr)


PHASES = ["reach", "grasp", "carry", "place"]


def phase_labels(X, ep):
    """Rule-based phase per state, from the raw inputs only (priority order):
    place = object within 5 cm of the target (the success radius); carry = object moved more than 2 cm from where it
    started in this episode; grasp = gripper within 3 cm of the object (object still at its start); reach = the rest.
    Episodes whose object starts within 5 cm of the target are 'place' from step 0 (rare)."""
    lab = np.zeros(len(X), dtype=int)
    for e in np.unique(ep):
        m = np.where(ep == e)[0]
        obj, goal, rel = X[m, 0:3], X[m, 3:6], X[m, 12:15]
        moved = np.linalg.norm(obj - obj[0], axis=1) > 0.02
        near = np.linalg.norm(rel, axis=1) < 0.03
        placed = np.linalg.norm(obj - goal, axis=1) < 0.05
        l = np.zeros(len(m), dtype=int)
        l[near] = 1
        l[moved] = 2
        l[placed] = 3
        lab[m] = l
    return lab


def sanity(r):
    X, A, sv, net = r["X"], r["A"], r["sv"], r["net"]
    res = {}
    mabs = np.abs(sv).mean(0)  # (31, 4)
    res["group_share_of_mean_abs_shap__rows_groups_cols_actions"] = {
        g: [float(mabs[idx, j].sum() / mabs[:, j].sum()) for j in range(4)] for g, idx in GROUPS.items()}
    # phases: object lifted (z > 2 cm above its start height) vs on the table
    z0 = np.array([X[r["ep"] == e][0, 2] for e in np.unique(r["ep"])])
    lifted = X[:, 2] > z0[r["ep"]] + 0.02
    res["fraction_of_steps_with_object_lifted"] = float(lifted.mean())
    for name, m in (("on_table", ~lifted), ("lifted", lifted)):
        if m.sum() > 0:
            res[f"group_share_{name}"] = {g: [float(np.abs(sv[m][:, idx, j]).sum(1).mean() / np.abs(sv[m][:, :, j]).sum(1).mean())
                                              for j in range(4)] for g, idx in GROUPS.items()}
            res[f"mean_action_{name}"] = A[m].mean(0).round(3).tolist()
    lab = phase_labels(X, r["ep"])
    res["phase_fraction_of_steps"] = {n: float((lab == i).mean()) for i, n in enumerate(PHASES)}
    for i, n in enumerate(PHASES):
        m = lab == i
        if m.sum() > 0:
            res[f"phase_{n}"] = dict(
                mean_action=A[m].mean(0).round(3).tolist(), mean_abs_action=np.abs(A[m]).mean(0).round(3).tolist(),
                group_share={g: [float(np.abs(sv[m][:, idx, j]).sum(1).mean() / np.abs(sv[m][:, :, j]).sum(1).mean())
                                 for j in range(4)] for g, idx in GROUPS.items()})
    # intervention checks (independent of SHAP): +5 cm on the goal / object (both copies + relative) / gripper (pos + rel)
    def effect(edit):
        Xp = X.copy(); edit(Xp)
        with torch.no_grad():
            return (net(torch.tensor(Xp)) - net(torch.tensor(X))).mean(0).numpy().round(3).tolist()
    def goal(j): return lambda Xp: Xp.__setitem__((slice(None), 3 + j), Xp[:, 3 + j] + 0.05)
    def obj(j):
        def f(Xp):
            Xp[:, j] += 0.05; Xp[:, 9 + j] += 0.05; Xp[:, 12 + j] += 0.05
        return f
    def grip(j):
        def f(Xp):
            Xp[:, 6 + j] += 0.05; Xp[:, 12 + j] -= 0.05
        return f
    res["mean_action_change_goal_plus_5cm__per_axis_xyz__over_dx_dy_dz_gripper"] = [effect(goal(j)) for j in range(3)]
    res["mean_action_change_object_plus_5cm__per_axis_xyz"] = [effect(obj(j)) for j in range(3)]
    res["mean_action_change_gripper_plus_5cm__per_axis_xyz"] = [effect(grip(j)) for j in range(3)]
    res["corr_gripper_command_vs_finger_opening"] = float(np.corrcoef(A[:, 3], X[:, 15] + X[:, 16])[0, 1])
    res["corr_dz_vs_object_minus_gripper_z"] = float(np.corrcoef(A[:, 2], X[:, 14])[0, 1])
    res["corr_dx_vs_object_minus_gripper_x"] = float(np.corrcoef(A[:, 0], X[:, 12])[0, 1])
    res["corr_dy_vs_object_minus_gripper_y"] = float(np.corrcoef(A[:, 1], X[:, 13])[0, 1])
    return res


def fig_global(r, path, title):
    mabs = np.abs(r["sv"]).mean(0)
    fig, axs = plt.subplots(1, 4, figsize=(18, 7))
    for i, ax in enumerate(axs):
        order = np.argsort(mabs[:, i])[-12:]
        ax.barh(np.array(FEATURES)[order], mabs[order, i], color="#3b6fb6")
        ax.set_title(f"{ACTIONS[i]} (top 12)"); ax.set_xlabel("mean |SHAP| (action units)"); ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(title, y=1.0); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_groups(r, path, title):
    mabs = np.abs(r["sv"]).mean(0)
    names = list(GROUPS)
    vals = np.array([[mabs[GROUPS[g], j].sum() for j in range(4)] for g in names])
    fig, ax = plt.subplots(figsize=(9, 4.5)); w = 0.2
    for j in range(4):
        ax.bar(np.arange(len(names)) + (j - 1.5) * w, vals[:, j], w, label=ACTIONS[j])
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("sum of mean |SHAP| in group"); ax.legend(); ax.grid(axis="y", alpha=0.3); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_episode(r, path, ep_id, title):
    m = r["ep"] == ep_id
    sv, A, t, X = r["sv"][m], r["A"][m], r["t"][m], r["X"][m]
    fig, axs = plt.subplots(2, 4, figsize=(18, 6.5), sharex=True)
    lab = phase_labels(r["X"], r["ep"])[m]
    cols = ["#dddddd", "#ffe0a0", "#bcd8f5", "#c5e8c0"]
    for i in range(4):
        for row in range(2):
            for k in range(len(t)):
                axs[row, i].axvspan(t[k] - 0.5, t[k] + 0.5, color=cols[lab[k]], alpha=0.5, lw=0)
    for i in range(4):
        ax = axs[0, i]
        for g, idx in GROUPS.items():
            v = sv[:, idx, i].sum(1)
            if np.abs(v).max() > 0.05:
                ax.plot(t, v, label=g, lw=1.5)
        ax.axhline(0, color="k", lw=0.5); ax.set_title(f"SHAP for {ACTIONS[i]} (groups)"); ax.grid(alpha=0.3); ax.legend(fontsize=6)
        axs[1, i].plot(t, A[:, i], color="k", label=f"action {ACTIONS[i]}")
        if i < 3:
            axs[1, i].plot(t, X[:, 12 + i] * 10, color="tab:red", ls="--", label="(object - gripper) x 10 m")
        else:
            axs[1, i].plot(t, (X[:, 15] + X[:, 16]) * 10, color="tab:red", ls="--", label="finger opening x 10 m")
        axs[1, i].axhline(0, color="k", lw=0.5); axs[1, i].set_xlabel("step"); axs[1, i].grid(alpha=0.3); axs[1, i].legend(fontsize=7)
    fig.text(0.01, 0.005, "background: grey = reach, orange = grasp, blue = carry, green = place", fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_phases(r, path, title):
    lab = phase_labels(r["X"], r["ep"]); sv = r["sv"]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    names = list(GROUPS)
    for j, ax in enumerate(axs):
        w = 0.2
        for i, ph in enumerate(PHASES):
            m = lab == i
            if m.sum() == 0:
                continue
            v = [np.abs(sv[m][:, GROUPS[g], j]).sum(1).mean() for g in names]
            ax.bar(np.arange(len(names)) + (i - 1.5) * w, v, w, label=f"{ph} (n={m.sum()})")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_title(f"{ACTIONS[j]}"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
    axs[0].set_ylabel("mean |SHAP| per state, summed over group")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_success(run, path, title):
    d = np.load(Path(run) / "evaluations.npz")
    s = d["successes"].mean(axis=1) * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(d["timesteps"], s, marker="o", ms=3)
    ax.set_xlabel("environment steps"); ax.set_ylabel("success rate (%), 50 fixed eval episodes")
    ax.set_ylim(-5, 105); ax.grid(alpha=0.3); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return d["timesteps"], s


def pick_episode(r):
    """Successful episode with the most steps before the object is within 5 cm of the target (longest reach/grasp/carry)."""
    lab = phase_labels(r["X"], r["ep"])
    best, best_n = 0, -1
    for e in np.unique(r["ep"]):
        n = int(((lab != 3) & (r["ep"] == e)).sum())
        if r["succ"][e] and n > best_n:
            best, best_n = int(e), n
    return best


def replot(out, name):
    """Re-draw the episode figure and the phase figure from the saved shap_values npz (no recomputation)."""
    d = np.load(Path(out) / f"shap_values_{name}.npz")
    r = dict(sv=d["shap"], X=d["X"], A=d["actions"], ep=d["episode"], t=d["step"])
    r["succ"] = np.array([bool(np.linalg.norm(r["X"][r["ep"] == e][-1, 0:3] - r["X"][r["ep"] == e][-1, 3:6]) < 0.05)
                          for e in np.unique(r["ep"])])
    ep_id = pick_episode(r)
    t = f"FetchPickAndPlace-v4, TQC+HER {name} (best checkpoint)"
    fig_episode(r, Path(out) / f"episode_shap_{name}.png", ep_id, f"{t}: episode {ep_id}")
    print("episode", ep_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pickplace/tqc_seed0")
    ap.add_argument("--out", default="runs/pickplace/shap")
    ap.add_argument("--replot", action="store_true", help="only redraw the episode figure from saved SHAP values")
    ap.add_argument("--nsamples", type=int, default=1000, help="expected-gradients samples per state")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = Path(a.run).name
    if a.replot:
        return replot(out, name)
    r = explain(a.run, nsamples=a.nsamples)
    sa = sanity(r)
    mabs = np.abs(r["sv"]).mean(0)
    summary = dict(
        run=a.run, success_on_100_explain_episodes=float(r["succ"].mean()),
        additivity_max_abs_error=float(r["add_err"].max()), additivity_mean_abs_error=float(r["add_err"].mean()),
        kernel_vs_gradient_corr_per_action=r["kcorr"],
        mean_abs_shap={ACTIONS[i]: dict(zip(FEATURES, mabs[:, i].round(4).tolist())) for i in range(4)},
        baseline_action=r["base"].round(4).tolist(), sanity=sa)
    (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / f"shap_values_{name}.npz", shap=r["sv"], X=r["X"], actions=r["A"], episode=r["ep"],
                        step=r["t"], features=np.array(FEATURES), base=r["base"])
    t = f"FetchPickAndPlace-v4, TQC+HER {name} (best checkpoint)"
    fig_global(r, out / f"global_importance_{name}.png", t + ": top inputs per action")
    fig_groups(r, out / f"group_importance_{name}.png", t + ": input groups")
    ep_id = pick_episode(r)
    fig_episode(r, out / f"episode_shap_{name}.png", ep_id, f"{t}: episode {ep_id}")
    fig_phases(r, out / f"phase_importance_{name}.png", t + ": SHAP by phase")
    ts, s = fig_success(a.run, out / f"success_{name}.png", f"FetchPickAndPlace-v4, TQC+HER ({name})")
    print(f"{name}: success {r['succ'].mean():.2f}, additivity err max {r['add_err'].max():.4f}, kernel corr {np.round(r['kcorr'], 3)}")


if __name__ == "__main__":
    main()
