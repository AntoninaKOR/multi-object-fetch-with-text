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
The environments run on the official MuJoCo Python bindings (`mujoco` 4.1) and on the MuJoCo 4.1 port of
[fetch-block-construction](https://github.com/richardrl/fetch-block-construction), which keeps mujoco-py's
`env.sim` interface. No MuJoCo binaries, licence key or `LD_LIBRARY_PATH` settings are needed. The port of
fetch-block-construction is not on GitHub; check it out next to this repository (or set `FBC_DIR` to its checkout).

The easiest way to install is to use the provided `create_conda_env.sh` script. This creates a conda environment called `mof` with all the necessary dependencies and installs both packages.
```
FBC_DIR=../fetch-block-construction ./create_conda_env.sh
conda activate mof
```

On Linux without a display, rendering uses EGL (set `MUJOCO_GL` to choose another backend). Each environment
writes its MJCF next to a copy of fetch-block-construction's assets in
`~/.cache/multi_object_fetch/<fingerprint>/`; a new version of those assets gets a new copy.

### Behaviour compared with mujoco-py 2.1
The environments behave as they did on mujoco-py 2.1 / MuJoCo 2.1, within the measured differences listed in
[tests/PARITY.md](tests/PARITY.md). MuJoCo 2.1's box-box collider reported half the depth of face-to-face
contacts, so its blocks sat deeper in the table and in each other. By default this is not reproduced, and since
the environments create their blocks inside each other, construction with several blocks then differs noticeably
from 2.1. Set `FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` to reproduce 2.1's contacts, for example to evaluate
policies trained with mujoco-py 2.1, at a cost of 2.5-4x slower Push and Pick steps.

One deliberate change: Push and Pick blocks start at rest after a reset. The state each reset restores is
taken after the blocks, created inside each other, were pushed apart for 10 steps, and the original
environments kept its block velocities (up to 1.4 m/s with four distractors), so blocks jumped by several
millimetres in the first step. Pass `zero_object_velocities=False` to `gym.make` to keep them as 2.1 did.

### Tests
`tests/` compares the environments with golden data recorded under mujoco-py 2.1:
```
python -m pytest tests                                         # MuJoCo 4.1, box-box emulation off
FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1 python -m pytest tests     # MuJoCo 4.1, emulation on
python tests/parity_report.py --keys                           # deviation per probe
```

## Getting Started
To verify that the installation was successful, environments can be run with a random or user-controlled policy. An example command to control the robot on a pick-and-place task is:
``` 
python examples/run.py --policy user --task Odd --num_distractors 2 --environment Pick
```


The following arguments are used to configure the environments and can be tested in `examples/run.py`:
- `policy`: Whether to control the agent via the keyboard or run a random policy be in `random`, `user`.
- `environment`: Selects the environment to run and can be in `Reach`, `Push`, and `Pick`.
- `task`: Selects which task to run and can be in `Red`, `Reddest`, `Odd`, and `OddGroups`.
- `num_distractors`: Number of distractor targets/blocks to use in the environment.

## Credits
This repository is an extension of the environments in [fetch-block-construction](https://github.com/richardrl/fetch-block-construction).