"""Plot the success-rate curves of seed 0 with learning rate 1e-3 (week 2) and 3e-4 (week 3).
Run from the repo root: python src/xai/plot_drop_experiment.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = {"learning rate 1e-3 (week 2)": "runs/FetchReach-v4_sac_her_seed0",
        "learning rate 3e-4 (week 3)": "runs/FetchReach-v4_sac_her_seed0_lr3e-4"}
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for label, d in runs.items():
    z = np.load(f"{d}/evaluations.npz")
    ax.plot(z["timesteps"], z["successes"].mean(1) * 100, marker="o", ms=3, label=label)
ax.set_xlabel("environment steps"); ax.set_ylabel("success rate (%), 20 eval episodes")
ax.set_title("FetchReach-v4, SAC + HER, seed 0"); ax.set_ylim(-5, 105); ax.grid(alpha=0.3); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("runs/shap_reach/lr_comparison_seed0.png", dpi=150)
