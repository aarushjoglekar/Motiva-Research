# 🎹 Motiva

A simulated robotic hand that learns to play piano with dynamics.

✨ **📖 Full write-up: https://aarushjoglekar.github.io/motiva/** ✨

## Project structure

This project was built in two phases:

1. **Rebuilding RoboPianist from scratch ([Motiva](https://github.com/aarushjoglekar/Motiva)).** I first reimplemented the RoboPianist environment myself in MuJoCo, with DroQ reinforcement learning in PyTorch, to understand how the simulation, train loop, and evaluation work, and to gain practice designing big experiment pipelines. I also prototyped my ideas for dynamics, and created more dynamically challenging songs to stress test these ideas.

2. **Formal experiments on the official baseline (this repo).** I then brought my ideas into the original RoboPianist codebase (JAX), so the results could be compared directly against the official baseline. This repo adds the dynamics reward, dynamics-aware observations, a custom velocity controller, and dynamics evaluation on top of [RoboPianist](https://github.com/google-research/robopianist) and [robopianist-rl](https://github.com/kevinzakka/robopianist-rl).

## Setup Instructions

1. Follow the setup guide in the [RoboPianist](https://github.com/google-research/robopianist) README
2. Run main.py, adjust the VELOCITY_REWARD and VELOCITY_CONTROL settings

## Introduction

RoboPianist, a research project from UC Berkeley, uses Deep Reinforcement Learning (RL) to teach robotic hands to play the piano to replicate human-like hand dexterity. The model is rewarded for pressing the right notes at the right times, but not for how fast the keys are struck (which determines how loud the notes sound and in piano playing is known as dynamics). Fine control of force and velocity is important for robotic manipulation and prosthetics, so my research question was: **can a Deep RL model learn to play piano notes not only at the right time, but with the right velocity for dynamics?**

To answer this, I extended RoboPianist with a dynamics reward and dynamics-aware observations, then also added a custom velocity controller. The dynamics reward cut velocity error by 73% (MAE 24.1 to 6.4), while the velocity controller reduced it by 65% (MAE 24.1 to 8.5), a smaller gain. Neither hurt note accuracy.

## Methodology

Two approaches to teaching dynamics were compared with each other and against the baseline (which has no incentive for dynamics). The first approach keeps RoboPianist's position control and adds dynamics to the reward and the observation. The second approach keeps those same reward and observation changes and also changes the control algorithm, replacing target joint positions with commanded joint velocities.

Both approaches keep RoboPianist's original training setup where the agent is trained with DroQ, a Soft Actor-Critic (SAC) variant for deep reinforcement learning, implemented in JAX. Hyperparameters, number of training steps, and songs remain constant.

- **Approach 1 – Reward Dynamics:** teach the model dynamics directly by rewarding it for striking each key at the right velocity.
- **Approach 2 – Velocity Controller + Dynamics Reward:** change how the agent moves the hands by switching from target joint positions to commanded joint velocities, so the agent directly commands how fast each joint should move.

Details on both approaches, the reward function, and the controller equations are in the [write-up](https://aarushjoglekar.github.io/motiva/).

## Results

All three models were evaluated on the TwinkleTwinkleRousseau song across two seeds. Note accuracy is measured with F1, and dynamics accuracy is measured with mean absolute error (MAE).

| | F1 | MAE | Bias |
|---|---|---|---|
| Ground truth | 1.00 | 0.0 | 0.0 |
| RoboPianist baseline | 0.98 | 24.1 | −6.0 |
| Dynamics reward (approach 1) | 0.99 | 6.4 | 1.9 |
| Velocity control (approach 2) | 0.98 | 8.5 | −4.1 |

Dynamics reward (approach 1) cut windowed MAE by 73% while F1 stayed essentially unchanged. Velocity control (approach 2) cut it by 65%, a smaller gain than approach 1. F1 stays high, but the hands move less smoothly in the video.

### Videos

Each video's sound is based on the actual strike velocity, so louder strikes sound louder. The plots below each video compare every note's strike velocity with the score's target: dots on the dashed line are exact.

<table>
  <tr>
    <th width="33%">RoboPianist baseline</th>
    <th width="33%">Rewarding dynamics (approach 1)</th>
    <th width="33%">Velocity control (approach 2)</th>
  </tr>
  <tr>
    <td align="center">F1 0.98 · MAE 24.1</td>
    <td align="center">F1 0.99 · MAE 6.4</td>
    <td align="center">F1 0.98 · MAE 8.5</td>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/ce8d0f4a-ee88-4b3e-810a-74e778fd4931" controls width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/6ea36a84-4fa1-4336-b27d-b6da7538a287" controls width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/2d818613-0d00-4576-85e8-a4173fd6ee7d" controls width="100%"></video></td>
  </tr>
  <tr>
    <td><img src="runs/TwinkleTwinkleRousseau/position_control-no_velocity_reward/velocity_scatter.png" alt="RoboPianist baseline: achieved vs. target strike velocity" width="100%"></td>
    <td><img src="runs/TwinkleTwinkleRousseau/position_control-velocity_reward/velocity_scatter.png" alt="Approach 1: achieved vs. target strike velocity" width="100%"></td>
    <td><img src="runs/TwinkleTwinkleRousseau/velocity_control-velocity_reward/velocity_scatter.png" alt="Approach 2: achieved vs. target strike velocity" width="100%"></td>
  </tr>
</table>

## Future work

- **Song Variety:** Train and evaluate on more songs, especially those with greater dynamic contrast 1) throughout the song and 2) between hands/fingers at the same time.
- **Hybrid Control:** Try a hybrid control system allowing the model to control for each joint when to control position or velocity.

## References

- K. Zakka et al., RoboPianist: Dexterous Piano Playing with Deep Reinforcement Learning, 2023.
- E. Todorov, T. Erez, and Y. Tassa, MuJoCo: A physics engine for model-based control, IROS 2012.
- T. Hiraoka et al., Dropout Q-Functions for Doubly Efficient Reinforcement Learning, 2021.
- T. Haarnoja et al., Soft Actor-Critic, 2018.
