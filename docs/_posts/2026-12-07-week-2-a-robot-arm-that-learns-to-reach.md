---
layout: post
title: "Week 2: a robot arm that learns to reach"
date: 2026-12-07
categories: internship reinforcement-learning
excerpt: "My first trained policy: FetchReach with SAC and HER, three runs on my laptop, and two strange drops that I want to understand."
---

This post is about the first policy I trained. Before the arm can pick something up, it has to do something easier: move its gripper to a point in space. That is the `FetchReach-v4` task from [Gymnasium-Robotics](https://robotics.farama.org/). It has the same robot and the same kind of goals as the pick-and-place task that comes next.

## How it learns

The arm gets very little help. The reward is 0 when the gripper is within 5 cm of the target and -1 everywhere else. At the beginning almost every attempt fails, so there is not much to learn from.

Hindsight Experience Replay ([HER](https://arxiv.org/abs/1707.01495)) solves this with a trick I like. After an attempt, it takes a point that the gripper did reach and pretends that this was the goal from the start. A failed attempt then still teaches the arm how to get somewhere. I used HER together with the SAC algorithm, both from Stable-Baselines3.

## Results

I trained three times with different random seeds, 20,000 steps each. One run takes between 2 and 4 minutes on the CPU of my laptop (M3 Pro). Every 1,000 steps I tested the policy on 20 episodes.

![Success rate of SAC + HER on FetchReach-v4 for three seeds]({{ site.baseurl }}/assets/img/2026-12-01_fetchreach_sac_her.png)

| Seed | First test with 100 % success | Last test (step 20,000) |
|---|---|---|
| 0 | step 6,000 | 100 % |
| 1 | step 6,000 | 100 % |
| 2 | step 9,000 | 100 % |

The video shows the arm before and after training (seed 2), on the same five targets. The red ball is the target.

<video controls muted playsinline width="100%">
  <source src="{{ site.baseurl }}/assets/video/2026-12-07_fetch_reach_before_after.mp4" type="video/mp4">
</video>

I also tested both policies on 100 new targets. The untrained one reached none of them and the trained one reached all 100.

## The strange drops

Two of the three runs got suddenly worse after they had learned the task. Seed 0 fell from 100 % to 0 % at step 19,000 and was back at 100 % in the next test. Seed 1 fell to 15 % at step 13,000 and also recovered.

I don't know the reason yet. My first suspect is the learning rate, which is quite high (0.001). I would also like to look at the policy during such a drop, because it could be a good small case for the explainability part: what is different inside a policy that worked 1,000 steps earlier? For that I have to save the policy more often. At the moment the script only keeps the best and the last one.

## Next steps

- Save checkpoints during training and repeat the runs with a lower learning rate, to see if the drops go away.
- Train the same setup on `FetchPickAndPlace-v4`, which is much harder, and measure how long it takes on the laptop.
- Try a first explanation method on the reaching policy: which of the inputs matter for each movement?

The training script is in the repository. To repeat a run:

```bash
python scripts/train_fetch.py --env FetchReach-v4 --steps 20000 --seed 0
```
