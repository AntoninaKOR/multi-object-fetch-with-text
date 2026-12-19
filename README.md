# Multi-object Fetch

Visual RL environments for multi-object reasoning and manipulation with a Fetch robot. 
The following table shows examples of the different environments (Reach, Push, and Pick) as well as the relational
reasoning tasks (Red, Reddest, Odd, OddGroups).

|           |                             Red                             |                            Reddest                             |                           Odd                            |                           OddGroups                            |
|:----------|:-----------------------------------------------------------:|:--------------------------------------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------------:|
| **Reach** | <img style="width: 128px;" src="docs/images/ReachRed.png">  | <img style="width: 128px;" src="docs/images/ReachReddest.png"> | <img style="width: 128px;" src="docs/images/ReachOdd.png"> | <img style="width: 128px;" src="docs/images/ReachOddGroups.png"> |
| **Push**  |  <img style="width: 128px;" src="docs/images/PushRed.png">  |  <img style="width: 128px;" src="docs/images/PushReddest.png">   | <img style="width: 128px;" src="docs/images/PushOdd.png">  | <img style="width: 128px;" src="docs/images/PushOddGroups.png">  |
| **Pick**  |  <img style="width: 128px;" src="docs/images/PickRed.png">  |  <img style="width: 128px;" src="docs/images/PickReddest.png">   | <img style="width: 128px;" src="docs/images/PickOdd.png">  | <img style="width: 128px;" src="docs/images/PickOddGroups.png">  |

## Installation
The environments run on the official MuJoCo Python bindings (`mujoco` 4.1) and on
[fbc](https://github.com/ugadiarov-la-phystech-edu/fbc), the MuJoCo 4.1 port of
[fetch-block-construction](https://github.com/maltemosbach/fetch-block-construction), which keeps mujoco-py's
`env.sim` interface. No MuJoCo binaries, licence key or `LD_LIBRARY_PATH` settings are needed. Clone fbc next to
this repository (or clone it elsewhere and set `FBC_DIR` to its checkout):
```
git clone https://github.com/ugadiarov-la-phystech-edu/fbc.git ../fbc
```

The easiest way to install is to use the provided `create_conda_env.sh` script. This creates a conda environment called `mof` (Python 3.11) with all the necessary dependencies and installs both packages.
```
FBC_DIR=../fbc ./create_conda_env.sh
conda activate mof
```
Without conda, install both packages into a Python 3.11 environment:
```
pip install -e ../fbc
pip install -e .
```

On Linux without a display, rendering uses EGL (set `MUJOCO_GL` to choose another backend). Each environment
writes its MJCF next to a copy of fbc's assets in
`~/.cache/multi_object_fetch/<fingerprint>/`; a new version of those assets gets a new copy.

### Behaviour compared with mujoco-py 2.1
MuJoCo 4.1 simulates the environments a little differently from 2.1. fbc's compat layer
runs each simulation in one of three physics modes, chosen with the environment variable
`FBC_PHYSICS=native|standard|exact` (set it before starting Python, so that subprocesses inherit it):

- `native` (default): plain MuJoCo 4.1, 1.5-2x faster than mujoco-py 2.1. Reach and Pick tasks still succeed as in
  2.1, but trajectories drift from 2.1's, and scripted pushes end differently.
- `standard`: MuJoCo 2.1's weld, contact margins and convex collider restored, but MuJoCo 4.1's box-box contacts.
  2.1's box-box collider reported half the depth of face-to-face contacts, and since the environments create
  their blocks inside each other, construction with several blocks differs noticeably from 2.1. About 3x
  slower than `native`.
- `exact`: also 2.1's box-box contacts; the closest to mujoco-py 2.1, for example to evaluate policies trained
  with it. 8-10x slower than `native` for Push and Pick.

The measured differences per mode are listed in [tests/PARITY.md](tests/PARITY.md).
`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` still selects `exact`, with a deprecation warning.

One deliberate change: Push and Pick blocks start at rest after a reset. The state each reset restores is
taken after the blocks, created inside each other, were pushed apart for 10 steps, and the original
environments kept its block velocities (up to 1.4 m/s with four distractors), so blocks jumped by several
millimetres in the first step. Pass `zero_object_velocities=False` to `gym.make` to keep them as 2.1 did.

### Tests
`tests/` compares the environments with golden data recorded under mujoco-py 2.1. The tests need `pytest` and
`pytest-timeout` (`pip install -e ".[test]"`):
```
python -m pytest tests                                         # MuJoCo 4.1, native physics
FBC_PHYSICS=exact python -m pytest tests                       # MuJoCo 4.1, exact (or standard) physics
python tests/parity_report.py --keys                           # deviation per probe
```

## Getting Started
To verify that the installation was successful, environments can be run with a random or user-controlled policy.
`examples/run.py` shows the camera image in a window and reads the keyboard, so it needs a display, also with the
random policy. An example command to control the robot on a pick-and-place task is:
```
python examples/run.py --policy user --task Odd --num_distractors 2 --environment Pick
```

The following arguments are used to configure the environments and can be tested in `examples/run.py`:
- `policy`: whether to control the robot with the keyboard (`user`) or run a random policy (`random`).
- `environment`: `Reach`, `Push` or `Pick`.
- `task`: `Red`, `Reddest`, `Odd` or `OddGroups`.
- `num_distractors`: the number of distractor targets or blocks, 0 to 4 (at least 2 for `Odd` and 4 for `OddGroups`).
- `reward_type`: `Sparse` or `Dense`.

## Environments
```python
import gym
import multi_object_fetch  # registers the environments

env = gym.make("PushRed_2Distractors_Dense-v1")
obs = env.reset()
obs, reward, done, info = env.step(env.action_space.sample())
image = env.render(mode="rgb_array", size=(64, 64))
```

Environment IDs have the form `{Environment}{Task}_{N}Distractors_{Reward}-v1`, with the values listed above.

- `Reach` (50 steps): move the gripper to the target sphere.
- `Push` (100 steps): push the target block to the goal on the table; the gripper stays closed.
- `Pick` (100 steps): move the target block to the goal, which floats up to 0.3 m above the table in half of
  the episodes.

The task decides which object is the target, by its colour:

- `Red`: the target is red; the distractors have other colours.
- `Reddest`: every object has a different colour; the target is the one closest to red (CIEDE2000).
- `Odd`: the distractors share one colour; the target has another.
- `OddGroups`: the distractors form two groups of one colour each; the target has a third.

An episode succeeds (`info["success"]`) when the gripper (Reach) or the target block (Push, Pick) is within 5 cm
of the target. The `Sparse` reward is -1 until then and 0 after. The `Dense` reward is `exp(-20 d)` for Reach,
with `d` the distance from the gripper to the target, and `0.9 exp(-20 d_goal) + 0.1 exp(-10 d_gripper)` for
Push and Pick, with the distances from the target block to the goal and to the gripper.

`env.render(mode="rgb_array", size=(width, height))` returns the front camera's image (512×512 by default);
`mode="seg"` returns a segmentation mask instead.

## Datasets
`datasets/generate.py` records episodes of a random policy, for example:
```
python datasets/generate.py --environment Push --task Red --dataset_dir ./dataset
```
It generates the train, validation and test splits (by default 20000, 2000 and 2000 episodes, divided equally
among 0 to 4 distractors, or 2 to 4 for `Odd` and 4 for `OddGroups`). Each episode is a folder with an image after the
reset and after each action (`0.png`, `1.png`, ...; 64×64 by default), `actions.npy` and `rewards.npy`; each action
is repeated for two steps by default (`--action_repeat`). An existing `--dataset_dir` is deleted first.

## Credits
This repository is an extension of the environments in [fetch-block-construction](https://github.com/richardrl/fetch-block-construction).