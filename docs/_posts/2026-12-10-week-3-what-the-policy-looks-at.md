---
layout: post
title: "Week 3: what the policy looks at (reach and pick-and-place)"
date: 2026-12-10
categories: internship reinforcement-learning explainability
excerpt: "SHAP values for the FetchReach policy: which of its 16 inputs decide each movement, and what looked odd."
---

Last week's policy reaches every target, but I could not say what it uses to decide. This week I wrote down exactly what goes in and out of the network and then explained it with SHAP values. The plan from the meeting was to start here, on the reaching task that already works, and move to pick-and-place later.

## What goes in and what comes out

I read this from the Gymnasium-Robotics and Stable-Baselines3 code. The actor gets 16 numbers in a fixed order, with no normalisation:

| Inputs | Meaning |
|---|---|
| 0 to 2 | `achieved_goal`: gripper position (x, y, z) |
| 3 to 5 | `desired_goal`: target position (x, y, z) |
| 6 to 8 | `grip_pos`: gripper position again, from the observation vector |
| 9, 10 | positions of the two gripper fingers |
| 11 to 13 | gripper velocity (x, y, z) |
| 14, 15 | velocities of the two fingers |

The network has three layers of 256 units and gives 4 numbers between -1 and 1. The first three, dx, dy and dz, are the movement of the gripper. The environment multiplies them by 0.05, so one step moves at most 5 cm. The fourth number opens and closes the gripper and does nothing in this task. The gripper position appears twice in the inputs, which turned out to matter for the explanation.

## How I computed SHAP

A SHAP value says how much one input moved the output away from an average output. I used the gradient explainer from the `shap` library on the best saved checkpoint of each seed (step 16,000 for seed 0). The background was 200 states from separate episodes, and I explained 5,000 states from 100 new episodes, all with fixed seeds. I checked it two ways: the SHAP values add up to the network output with a mean error of about 0.02, and a second explainer (KernelExplainer) gave correlated values (0.91 to 0.96) on 30 states.

## What I found

![Mean absolute SHAP value per input for dx, dy and dz, seed 0]({{ site.baseurl }}/assets/img/2026-12-16_shap_global_seed0.png)

- The finger values and the velocities hardly matter. Together they carry 0.1 to 0.2 % of the total in every seed.
- Each movement mostly depends on the target and the gripper position on its own axis: 78 % for dx, 70 % for dy and 84 % for dz in seed 0. The other positions make up the rest.
- The signs fit a "target minus gripper" rule. A higher target value pushes the movement up (correlation +0.98 to +0.99) and a higher gripper value pushes it down (-0.99).
- I checked this without SHAP too. Moving the target 5 cm along one axis changed the matching movement by +0.94, +0.96 and +1.00 on average (seed 0), and moving the gripper by 5 cm changed it by -0.92, -0.94 and -0.90.

![SHAP values over one episode for dx, dy and dz, with the action below]({{ site.baseurl }}/assets/img/2026-12-16_shap_episode_seed0.png)

## Things that look odd

- The policy is not a clean per-axis rule. In seed 0, moving the target 5 cm in y changes dx by -0.28 on average. The other seeds show smaller cross effects, up to 0.24.
- The SHAP values are larger than the action itself (up to 2.8, while the action stays between -1 and 1). SHAP replaces the target and the gripper position separately with values from other states, so it also tests combinations that never happen, and the large positive target part and the large negative gripper part cancel. After about five steps the gripper sits on the target and the action is close to zero, but the plot still shows +0.5 and -0.5 for those two inputs. The bar plot therefore mostly shows how different a target is from an average target.
- The two copies of the gripper position share their credit unevenly (for dx, 1.70 and 1.07), although they are the same number. I only trust their sum.
- In seed 0 the dz output stays slightly above zero after the first steps (0.06 on average). I did not look into it.

## The drops, one more run

I trained seed 0 again with a learning rate of 0.0003 instead of 0.001 and nothing else changed. It reached 100 % at step 7,000 and stayed there until step 20,000, with no drop. The week 2 run with 0.001 dipped at step 7,000 and at step 19,000.

![Success rate of seed 0 with two learning rates]({{ site.baseurl }}/assets/img/2026-12-16_lr_comparison_seed0.png)

This is one run, so it only hints that the lower rate helps. I need more seeds.

## Next steps

- Explain the policy with "target minus gripper" as the input, or use a background where the gripper is already on the target, so the cancelling pairs go away.
- Repeat the learning-rate test with more seeds.
- For pick-and-place (below): find out why the policy sometimes flips between two actions while holding the object, and train more seeds.

To repeat the analysis:

```bash
python src/xai/shap_reach.py
```

## First try at pick-and-place

I trained TQC with hindsight replay on `FetchPickAndPlace-v4` for 600,000 steps, which took 352 minutes. The network sees 31 numbers, normalised with running statistics, and I ran SHAP on the raw values. Success on 50 evaluation episodes was 6 % at 10,000 steps, 50 % at 200,000, 90 % at 300,000 and 100 % at 330,000, which is the checkpoint I kept. After that it stayed between 90 and 100 %, and the last run gave 96 %. A fresh test of the kept checkpoint on 100 new episodes gave 98 %. This is one seed. The second one stopped early.

![Success rate during training of the pick-and-place policy]({{ site.baseurl }}/assets/img/2026-12-16_pickplace_success.png)

SHAP says the movement along each axis depends mostly on the target and the object position on that axis (about 42 % and 36 % of the total). The gripper position counts for 6 to 10 %, and velocities and finger values for very little. The gripper command is spread over many inputs, and the object position relative to the gripper matters most for it, especially while grasping.

![SHAP values over one successful pick-and-place episode]({{ site.baseurl }}/assets/img/2026-12-16_pickplace_shap_episode.png)

The explainer agrees less with the second method here (0.46 to 0.79) than for reaching, and 80 % of the steps are spent holding the object at the target, so the averages mostly describe that part. In some episodes the policy flips between two actions while holding. I have not looked into why.

To repeat it:

```bash
python scripts/train_pickplace.py --algo tqc --steps 600000 --seed 0 --device mps
python src/xai/shap_pickplace.py --run runs/pickplace/tqc_seed0
```
