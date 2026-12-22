---
layout: post
title: "Week 4: the same policy with different physics"
date: 2026-12-22
categories: internship reinforcement-learning robustness
excerpt: "I ran the pick-and-place policy with a lighter or heavier cube, less friction and delayed actions, without retraining it, and trained reach with normalised inputs."
---

In the meeting of 16 December we agreed on the next steps: normalise the inputs and outputs and see if the explanations change, train with randomised physics as Daniel did, try a small vision-based task, and collect the state of the art for a paper on pick-and-place, deep RL and explainability. Before training anything new, I wanted to know how the policy I already have copes when the physics changes. This post is about that test, and about training reach with normalised inputs.

## What is already normalised

I checked the code first, because part of this was already done.

- Outputs: in both tasks the actor ends with tanh, so the four actions are always between -1 and 1.
- Pick-and-place inputs: they were normalised during training with a running mean and standard deviation (`VecNormalize`, clipped at 10). In week 3 I computed SHAP on the raw values, not on the normalised ones the network sees.
- Reach inputs: not normalised at all.

So the open part was reach. I trained it again with normalised inputs, and the results are in the last section.

## The test

I took the pick-and-place policy from week 3 (TQC with hindsight replay, seed 0, the best checkpoint) and ran it 200 times for each setting, with no retraining. Every setting used the same 200 start positions. I took the ranges from [day 23 of Daniel Guillén's blog](https://roboticslaburjc.github.io/2026-tfg-daniel-guillen/2026/12/13/dia-23.html), where he trained his UR5e with random physics: cube mass from half to three times the normal value, friction from 0.2 to 1.2, and the action applied one or two control steps late. I also ran a random mix of mass (x0.7 to x1.5) and friction (0.4 to 1.2), with and without a delay.

My setup differs from his in two ways. MuJoCo uses the larger friction of the two surfaces in contact, and the Fetch fingertips have friction 1.0, so changing only the cube would do nothing. I changed the cube and the fingertips together. And the Fetch arm is moved by a mocap weld, not by joint motors, so his changes to motor inertia, joint friction and gains have nothing to act on here. One control step in this environment is 40 ms, while his delays were 0 to 15 ms, which makes my delay tests harder than his.

## Results

![Success of the same trained policy under different physics, 200 tries per setting]({{ site.baseurl }}/assets/img/2026-12-22_physics_tqc_seed0.png)

| Setting | Success | 95 % interval |
|---|---|---|
| normal | 98.5 % | 95.7 to 99.5 |
| cube mass x0.5 | 98.5 % | 95.7 to 99.5 |
| cube mass x1.5 | 99.0 % | 96.4 to 99.7 |
| cube mass x3 | 98.0 % | 95.0 to 99.2 |
| friction 0.7 | 95.5 % | 91.7 to 97.6 |
| friction 0.4 | 89.0 % | 83.9 to 92.6 |
| friction 0.2 | 81.0 % | 75.0 to 85.8 |
| action 40 ms late | 60.0 % | 53.1 to 66.5 |
| action 80 ms late | 14.0 % | 9.9 to 19.5 |
| random mass and friction | 97.0 % | 93.6 to 98.6 |
| random mass and friction, 40 ms late | 70.0 % | 63.3 to 75.9 |

The weight of the cube doesn't matter. From half to three times the mass, success stays between 98 and 99 %.

Low friction hurts a bit: 89 % at 0.4 and 81 % at 0.2. In those failures the arm did move the cube but didn't get it to the target (13 and 29 tries). I guess the cube slips in the fingers, but I haven't watched these episodes yet.

The delay hurts the most. With the action 40 ms late the policy succeeds in 60 % of the tries, and with 80 ms only in 14 %. At 80 ms the cube ends a median 75 cm away from the target, while normally it ends 1.4 cm away. Random mass and friction together still give 97 %, and adding the 40 ms delay to them brings it down to 70 %.

The flipping from week 3, where the policy switches between two opposite movements while it holds the cube at the target, shows up in 35 of the 200 normal tries by my rule (cube within 5 cm of the target, and at least 5 steps where a movement changes sign with both values above 0.3). Mass and friction don't change it much (31 to 38 tries). With the 40 ms delay it goes up to 49.

So for training with random physics, mass is the least useful thing to randomise here. Friction matters, and the delay matters most.

This is one trained policy (seed 0). In 10 of the 200 start positions the cube is already within 5 cm of the target, so those tries can succeed with little movement.

## Reach with normalised inputs

I added an option to the reach training script that normalises the inputs the same way as in pick-and-place (running mean and standard deviation, clipped at 10). Then I trained 3 seeds with each of two learning rates, 0.001 and 0.0003, and I also ran the raw version with 0.0003 for seeds 1 and 2, which were missing. That makes 12 runs of 20,000 steps, each tested on 20 episodes every 1,000 steps.

![Success during training for raw and normalised inputs, two learning rates, 3 seeds each]({{ site.baseurl }}/assets/img/2026-12-22_reach_raw_vs_normalised.png)

| Inputs | Learning rate | First 100 % (steps, seeds 0 / 1 / 2) | Runs that dropped below 80 % after that |
|---|---|---|---|
| raw | 0.001 | 6,000 / 6,000 / 9,000 | 2 of 3 |
| raw | 0.0003 | 7,000 / 9,000 / 7,000 | 0 of 3 |
| normalised | 0.001 | 2,000 / 2,000 / 2,000 | 0 of 3 |
| normalised | 0.0003 | 4,000 / 3,000 / 3,000 | 0 of 3 |

With normalised inputs the arm learns about three times faster, and none of the six runs dropped. The lower learning rate also removed the drops in the raw runs, but those still needed 7,000 to 9,000 steps. All 12 policies reach 100 % on 100 new episodes.

Then I explained all 12 policies with the same SHAP setup as in week 3. SHAP values are in units of the action, and for the gradient explainer a shift and a scale of an input don't change them. So I explained each normalised policy as "raw state, then the saved normalisation, then the network". The values are the same as on the normalised inputs (no state here reached the clip), and the 5 cm checks stay in metres.

- The story doesn't change. The target and the gripper on the same axis carry 70 to 94 % of each movement with raw inputs and 80 to 90 % with normalised inputs.
- Velocities and fingers still hardly matter: at most 0.25 % with raw inputs and at most 0.85 % with normalised ones.
- The checks are as good as before. The SHAP values add up to the output with a mean error of 0.018 to 0.029, and the second explainer agrees with a correlation of 0.90 to 0.98, for both kinds of input.
- One small difference: moving the target by 5 cm changes the matching movement by 0.92 to 1.00 in the raw policies and by 0.75 to 0.96 in the normalised ones. Some normalised policies mix the axes a bit more.
- The two copies of the gripper position still share their credit unevenly (for dx in normalised seed 0, 0.95 and 0.75). Normalising doesn't fix that, so I still only trust their sum.

So normalising makes training faster and steadier, and the explanation tells the same story. To repeat it:

```bash
python scripts/train_fetch.py --seed 0 --norm --tag _norm
python src/xai/shap_reach_compare.py
```

## Next steps

- Train pick-and-place with random friction and delay. With a delay the policy can't see the action it has already sent, so I want to give it its last one or two actions as extra inputs. I'll also try Daniel's penalty for sudden action changes, to see if it reduces the flipping.
- Look at the failed tries and the flipping step by step.
- Vision: Daniel explained how he built his network that reads the cube's rotation from 32x32 depth images (his day 18), thanks Daniel! He trained it separately, before the policy, on images saved in simulation together with the true rotation, taken from a fully trained and a half-trained policy so it also sees unusual approaches. He predicts sin and cos of 4 times the angle, because the cube looks the same every 90 degrees, and he splits train and test by robot, because images taken one after another are almost identical. He also suggests adding camera noise from the start. After training, the network is frozen and its output is one more input of the policy, while the critic gets the true value. I'll follow the same plan for the cube in Fetch: a camera image, a small CNN that finds the cube, and the policy I already have.
- State of the art: a table of papers on pick-and-place with deep RL and explainability, and what is still missing.

To repeat the test:

```bash
python src/eval_physics.py --episodes 200
```
