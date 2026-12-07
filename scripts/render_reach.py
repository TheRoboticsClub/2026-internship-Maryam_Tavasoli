"""Render a trained FetchReach policy next to an untrained one, on the same targets.

Run scripts/train_fetch.py first (it saves the model in runs/). Frames are written to runs/frames/ as PNG files,
then the success rate of both policies is measured on 100 new targets.
"""
import pathlib, numpy as np, gymnasium as gym, gymnasium_robotics
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import SAC, HerReplayBuffer
gym.register_envs(gymnasium_robotics)
REPO = pathlib.Path(__file__).resolve().parent.parent
FRAMES = REPO / "runs/frames"
FRAMES.mkdir(parents=True, exist_ok=True)
SEED_RUN, EPISODES, W = 2, 5, 480
mk = lambda: gym.make("FetchReach-v4", render_mode="rgb_array", width=W, height=W)
trained = SAC.load(REPO / f"runs/FetchReach-v4_sac_her_seed{SEED_RUN}/final_model", env=mk())
untrained = SAC("MultiInputPolicy", mk(), replay_buffer_class=HerReplayBuffer, policy_kwargs=dict(net_arch=[256, 256, 256]), seed=0)
f = lambda s: ImageFont.load_default(size=s)
def episode(model, env, seed):
    obs, _ = env.reset(seed=seed); out = []; ok = False
    for _ in range(50):
        a, _ = model.predict(obs, deterministic=True); obs, r, te, tr, info = env.step(a); ok = bool(info["is_success"])
        d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])); out.append((env.render(), d, ok))
    return out, ok
ea, eb, n = mk(), mk(), 0
for e in range(EPISODES):
    A, oka = episode(untrained, ea, 1000 + e); B, okb = episode(trained, eb, 1000 + e); print("target", e + 1, "untrained", oka, "trained", okb)
    for k in list(range(50)) + [49] * 12:
        im = Image.new("RGB", (2 * W + 20, W + 90), (24, 24, 28)); d = ImageDraw.Draw(im)
        for x, (fr, dist, ok), name in ((0, A[k], "Before training"), (W + 20, B[k], "After 20,000 steps (3.7 min)")):
            im.paste(Image.fromarray(fr), (x, 46)); d.text((x + 12, 10), name, font=f(24), fill="white")
            d.text((x + 12, W + 54), f"distance to the red target: {100 * dist:4.1f} cm   " + ("REACHED" if ok else "not there"), font=f(20), fill=(120, 230, 140) if ok else (240, 150, 120))
        d.text((2 * W - 70, 12), f"target {e + 1}/{EPISODES}", font=f(18), fill=(190, 190, 200)); im.save(FRAMES / f"{n:04d}.png"); n += 1
test = gym.make("FetchReach-v4")
for name, m in (("untrained", untrained), ("trained", trained)):
    s = 0
    for i in range(100):
        o, _ = test.reset(seed=5000 + i)
        for _ in range(50): a, _ = m.predict(o, deterministic=True); o, *_, info = test.step(a)
        s += bool(info["is_success"])
    print(name, "success on 100 new targets:", s, "%")
print("frames", n)
