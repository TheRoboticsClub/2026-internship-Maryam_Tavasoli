"""Test a trained FetchPickAndPlace policy under changed physics, without retraining.

Ranges follow day 23 of Daniel Guillen's thesis blog where they make sense here (cube mass x0.7-1.5, friction 0.4-1.2).
Two differences from his setup:
- MuJoCo takes the larger friction of the two touching geoms, and the Fetch fingertips have friction 1.0. Lowering only the
  cube's friction would change nothing, so cube and fingertips are changed together.
- The Fetch arm is moved by a mocap weld, not by joint motors, so armature, joint friction and motor gains are not tested.
The delay is in control steps (1 step = 40 ms).

Usage: python src/eval_physics.py --episodes 200
"""
import argparse, json
from pathlib import Path
import gymnasium as gym, gymnasium_robotics, mujoco, numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

gym.register_envs(gymnasium_robotics)
ENV = "FetchPickAndPlace-v4"
CONDS = [("normal", {}), ("normal (constants recomputed)", dict(mass=1.0)),
         ("cube mass x0.5", dict(mass=.5)), ("cube mass x0.7", dict(mass=.7)), ("cube mass x1.5", dict(mass=1.5)), ("cube mass x2", dict(mass=2.)), ("cube mass x3", dict(mass=3.)),
         ("friction 0.2", dict(fric=.2)), ("friction 0.4", dict(fric=.4)), ("friction 0.7", dict(fric=.7)), ("friction 1.2", dict(fric=1.2)),
         ("delay 1 step (40 ms)", dict(delay=1)), ("delay 2 steps (80 ms)", dict(delay=2)),
         ("random mix (mass x0.7-1.5, friction 0.4-1.2)", dict(mix=True)), ("random mix + 1 step delay", dict(mix=True, delay=1))]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", default="runs/pickplace/tqc_seed0"); p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=1000); p.add_argument("--out", default="runs/pickplace/physics"); a = p.parse_args()
    vn = VecNormalize.load(f"{a.run}/vecnormalize_best.pkl", DummyVecEnv([lambda: gym.make(ENV)])); vn.training = False
    model = TQC.load(f"{a.run}/best_model.zip", device="cpu", custom_objects=dict(replay_buffer_class=None, replay_buffer_kwargs={}), env=None)
    env = gym.make(ENV); m = env.unwrapped.model
    name = lambda t, n: mujoco.mj_name2id(m, t, n)
    cube = name(mujoco.mjtObj.mjOBJ_BODY, "object0"); fingers = [name(mujoco.mjtObj.mjOBJ_BODY, f"robot0:{s}_gripper_finger_link") for s in "lr"]
    cg = [i for i in range(m.ngeom) if m.geom_bodyid[i] == cube]; fg = [i for i in range(m.ngeom) if m.geom_bodyid[i] in fingers]
    M0, I0, F0 = m.body_mass[cube].copy(), m.body_inertia[cube].copy(), m.geom_friction.copy()

    def physics(mass=None, fric=None):
        m.body_mass[cube], m.body_inertia[cube] = M0 * (mass or 1), I0 * (mass or 1)
        m.geom_friction[:] = F0
        if fric is not None: m.geom_friction[cg + fg, 0] = fric
        if mass is not None: mujoco.mj_setConst(m, mujoco.MjData(m))

    res = []
    for label, c in CONDS:
        rng = np.random.default_rng(0); ok = moved = flips = 0; final = []
        for e in range(a.episodes):
            physics(rng.uniform(.7, 1.5), rng.uniform(.4, 1.2)) if c.get("mix") else physics(c.get("mass"), c.get("fric"))
            o, _ = env.reset(seed=a.seed + e); start = o["achieved_goal"].copy(); q = [np.zeros(4, np.float32)] * c.get("delay", 0); mx = 0.; late = []
            for t in range(50):
                n = vn.normalize_obs({k: v[None] for k, v in o.items()}); act = model.predict(n, deterministic=True)[0][0]
                q.append(act); o, _, _, _, info = env.step(q.pop(0)); mx = max(mx, np.linalg.norm(o["achieved_goal"] - start))
                if np.linalg.norm(o["achieved_goal"] - o["desired_goal"]) < .05: late.append(act[:3])
            ok += info["is_success"]; moved += mx > .02; final.append(float(np.linalg.norm(o["achieved_goal"] - o["desired_goal"])))
            if len(late) > 5:
                L = np.array(late); s = (L[1:] * L[:-1] < 0) & (np.abs(L[1:]) > .3) & (np.abs(L[:-1]) > .3); flips += s.any(axis=1).sum() >= 5
        k = int(ok); z = 1.96; N = a.episodes; ph = k / N; d = 1 + z * z / N; mid = (ph + z * z / 2 / N) / d; h = z * np.sqrt(ph * (1 - ph) / N + z * z / 4 / N / N) / d
        r = dict(condition=label, success=round(100 * ph, 1), ci95=[round(100 * (mid - h), 1), round(100 * (mid + h), 1)], cube_never_moved=int(N - moved), moved_but_missed=int(moved - k) if moved >= k else 0,
                 episodes_with_flipping=int(flips), median_final_cm=round(100 * float(np.median(final)), 1)); res.append(r); print(r, flush=True)
    physics(); Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / "results_tqc_seed0.json").write_text(json.dumps(dict(episodes=a.episodes, seed=a.seed, results=res), indent=1))


if __name__ == "__main__":
    main()
