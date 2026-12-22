---
layout: post
title: "Week 4: the same policy with different physics"
date: 2026-12-22
categories: internship reinforcement-learning robustness
excerpt: "I ran the pick-and-place policy with a lighter or heavier cube, less friction and delayed actions, without retraining it."
---

In the meeting of 16 December we agreed on the next steps: normalise the inputs and outputs and see if the explanations change, train with randomised physics as Daniel did, try a small vision-based task, and collect the state of the art for a paper on pick-and-place, deep RL and explainability. Before training anything new, I wanted to know how the policy I already have copes when the physics changes. This post is about that test.

## What is already normalised

I checked the code first, because part of this was already done.

- Outputs: in both tasks the actor ends with tanh, so the four actions are always between -1 and 1.
- Pick-and-place inputs: they were normalised during training with a running mean and standard deviation (`VecNormalize`, clipped at 10). In week 3 I computed SHAP on the raw values, not on the normalised ones the network sees.
- Reach inputs: not normalised at all.

So the open part is to train reach with normalised inputs and to report SHAP in normalised units for both tasks.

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

## Next steps

- Train pick-and-place with random friction and delay. With a delay the policy can't see the action it has already sent, so I want to give it its last one or two actions as extra inputs. I'll also try Daniel's penalty for sudden action changes, to see if it reduces the flipping.
- Train reach with normalised inputs (3 seeds, two learning rates) and report SHAP in normalised units for both tasks.
- Look at the failed tries and the flipping step by step.
- Vision: ask Daniel about his small network that reads the cube's rotation from 32x32 depth images (his day 18), and start with a camera image, a small CNN that finds the cube, and the policy I already have.
- State of the art: a table of papers on pick-and-place with deep RL and explainability, and what is still missing.

To repeat the test:

```bash
python src/eval_physics.py --episodes 200
```
