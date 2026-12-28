# Multi-object Fetch

Visual RL environments for multi-object reasoning and manipulation with a Fetch robot. 
The following table shows examples of the different environments (Reach, Push, and Pick) as well as the relational
reasoning tasks (Red, Reddest, Odd, OddGroups). Multicolor samples a random target color each episode and names it in
the instruction; MulticolorShape (Reach and Push) names a color and a shape; Stack puts one block on another.

|           |                             Red                             |                            Reddest                             |                           Odd                            |                           OddGroups                            |
|:----------|:-----------------------------------------------------------:|:--------------------------------------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------------:|
| **Reach** | <img style="width: 128px;" src="docs/images/ReachRed.png">  | <img style="width: 128px;" src="docs/images/ReachReddest.png"> | <img style="width: 128px;" src="docs/images/ReachOdd.png"> | <img style="width: 128px;" src="docs/images/ReachOddGroups.png"> |
| **Push**  |  <img style="width: 128px;" src="docs/images/PushRed.png">  |  <img style="width: 128px;" src="docs/images/PushReddest.png">   | <img style="width: 128px;" src="docs/images/PushOdd.png">  | <img style="width: 128px;" src="docs/images/PushOddGroups.png">  |
| **Pick**  |  <img style="width: 128px;" src="docs/images/PickRed.png">  |  <img style="width: 128px;" src="docs/images/PickReddest.png">   | <img style="width: 128px;" src="docs/images/PickOdd.png">  | <img style="width: 128px;" src="docs/images/PickOddGroups.png">  |

## Installation
The environments run on the official MuJoCo Python bindings (`mujoco` 4.1) and on
[fbc](https://github.com/ugadiarov-la-phystech-edu/fbc), the MuJoCo 4.1 port of
[fetch-block-construction](https://github.com/maltemosbach/fetch-block-construction), which keeps mujoco-py's
`env.sim` interface. No MuJoCo binaries, licence key or `LD_LIBRARY_PATH` settings are needed.

The easiest way to install is to use the provided `create_conda_env.sh` script. This creates a conda environment called `mof` (Python 3.11) with all the necessary dependencies, fbc from GitHub (branch `master`) included, and installs this package.
```
./create_conda_env.sh
conda activate mof
```
To work on fbc as well, clone it and set `FBC_DIR` to its checkout; fbc is then installed from there in
editable mode instead:
```
git clone https://github.com/ugadiarov-la-phystech-edu/fbc.git ../fbc
FBC_DIR=../fbc ./create_conda_env.sh
```
Without conda, install both packages into a Python 3.11 environment:
```
pip install git+https://github.com/ugadiarov-la-phystech-edu/fbc.git@master
pip install -e .
```

Each environment writes its MJCF next to a copy of fbc's assets in
`~/.cache/multi_object_fetch/<fingerprint>/`; a new version of those assets gets a new copy.

### Rendering without a display
On Linux without a display, rendering uses EGL, on the GPU. `MUJOCO_GL=osmesa` renders on the CPU instead, with
OSMesa, which the conda environment installs (`mesalib` below 25.1: later Mesa releases have no OSMesa). Set the
variable before MuJoCo is imported, e.g. before starting Python, so that subprocesses inherit it.

Use OSMesa where EGL does not work. On some GPU servers EGL renders correctly in one process but returns black
frames, hangs or crashes as soon as a second process uses the GPU, which rules out environments in parallel worker
processes next to a GPU learner. OSMesa is about 3 times slower per environment (11 ms against 4 ms for a 64×64
frame and two simulator steps), but independent of the GPU. With many environments in parallel, set
`LP_NUM_THREADS=1`: otherwise OSMesa starts a rendering thread per visible CPU in every process.

Without conda, OSMesa comes from the system (on Ubuntu, `apt install libosmesa6`).

### Behaviour compared with mujoco-py 2.1
MuJoCo 4.1 simulates the environments a little differently from 2.1. fbc's compat layer
runs each simulation in one of three physics modes, chosen with the environment variable
`FBC_PHYSICS=native|standard|exact` (set it before starting Python, so that subprocesses inherit it):

- `native` (default): plain MuJoCo 4.1, 1.5-2x faster than mujoco-py 2.1. Reach and Pick tasks still succeed as in
  2.1, but trajectories drift from 2.1's, and scripted pushes and stacks end differently.
- `standard`: MuJoCo 2.1's weld, contact margins and convex collider restored, but MuJoCo 4.1's box-box contacts.
  2.1's box-box collider reported half the depth of face-to-face contacts, and since the environments create
  their blocks inside each other, construction with several blocks differs noticeably from 2.1. About 3x
  slower than `native`.
- `exact`: also 2.1's box-box contacts; the closest to mujoco-py 2.1, for example to evaluate policies trained
  with it. 8-10x slower than `native` for Push and Pick.

The measured differences per mode are listed in [tests/PARITY.md](tests/PARITY.md).
`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` still selects `exact`, with a deprecation warning.

One deliberate change: Push, Pick and Stack blocks start at rest after a reset. The state each reset restores is
taken after the blocks, created inside each other, were pushed apart for 10 steps, and the original
environments kept its block velocities (up to 1.4 m/s with four distractors), so blocks jumped by several
millimetres in the first step. Pass `zero_object_velocities=False` to `gym.make` to keep them as 2.1 did.

### Tests
`tests/` compares the environments with golden data recorded under mujoco-py 2.1. The tests need `pytest` and
`pytest-timeout` (`pip install -e ".[test]"`):
```
python -m pytest tests                                         # MuJoCo 4.1, native physics
FBC_PHYSICS=exact python -m pytest tests                       # MuJoCo 4.1, exact (or standard) physics
MUJOCO_GL=osmesa python -m pytest tests                        # rendering on the CPU, without a GPU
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
- `environment`: `Reach`, `Push`, `Pick` or `Stack`.
- `task`: `Red`, `Reddest`, `Odd`, `OddGroups`, `Multicolor` or `MulticolorShape` (Reach and Push); for `Stack`,
  `Onto1`, `Onto1Fixed`, `Onto2` or `Onto2Fixed`.
- `num_distractors`: the number of distractor targets or blocks, 0 to 4 (at least 2 for `Odd` and 4 for `OddGroups`).
- `reward_type`: `Sparse` or `Dense`; for `Stack` also `Staged`, `ManiSkill`, `Shaped` or `LiftRamp`.
- `no_language`: do not stream the instruction (see below).
- `repeat_task_every`: stream the instruction again this many steps after the previous stream ended (20).
- `no_viz`: do not draw the instruction on the frame.

By default `examples/run.py` wraps the env in `LanguageWrapper`, which streams one T5 token per step in parallel
with the actions (`token`, `token_embed` in the observation) and draws the instruction on the frame.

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
- `Stack` (100 steps): put one block on another, see below.

`Multicolor` and `MulticolorShape` episodes are twice as long (100 steps for Reach, 200 for Push and Pick).

The task decides which object is the target, by its colour:

- `Red`: the target is red; the distractors have other colours.
- `Reddest`: every object has a different colour; the target is the one closest to red (CIEDE2000).
- `Odd`: the distractors share one colour; the target has another.
- `OddGroups`: the distractors form two groups of one colour each; the target has a third.
- `Multicolor`: each episode picks a random target colour, and the instruction names it (e.g.
  `pick up the turquoise object`).
- `MulticolorShape` (Reach and Push): the instruction names a colour and a shape, see below.

An episode succeeds (`info["success"]`) when the gripper (Reach) or the target block (Push, Pick) is within 5 cm
of the target. The `Sparse` reward is -1 until then and 0 after. The `Dense` reward is `exp(-20 d)` for Reach,
with `d` the distance from the gripper to the target, and `0.9 exp(-20 d_goal) + 0.1 exp(-10 d_gripper)` for
Push and Pick, with the distances from the target block to the goal and to the gripper.

`env.render(mode="rgb_array", size=(width, height))` returns the front camera's image (512×512 by default);
`mode="seg"` returns a segmentation mask instead. `env.instruction` is the episode's instruction, and `info` reports
per-step metrics besides `success`: distances, whether the target is grasped (from the finger contacts), lifted,
held or placed, its speed, and for Stack the state of the tower. A block counts as grasped if both fingers touch it
and their gap equals its width; a MulticolorShape object if both fingers press on it from opposite sides.
`info["grasped_geometric"]` applies the gap rule to every object and is often false for a held sphere, star, moon or
triangle.

### Stack
Put one block on another (e.g. `put the red block on the blue block`); both colors are random each episode and the
distractors are extra loose blocks. There is no target location: the goal is the top of the base block, wherever it
is. In `Onto1` the base is a single block on the table; in `Onto2` it is the top block of a two-block tower that
stands ready at the start of the episode (the instruction names the top block). In `Onto1Fixed` / `Onto2Fixed` the
base (the whole tower) is welded in place; otherwise every block is free and can be pushed or knocked over (the
episode goes on). A tower starts at least 12 cm (xy) from the gripper's start, which is at the height of the tower's
second block.

Success: the block rests on the base (its center within the half-diagonal of the base's top face horizontally, one
block height above it), the tower still stands (each block on top of the one below in the same sense), and the
block is released and still; holding it there does not count. The episode ends early, failed, if the block or a
tower block falls off the table (a distractor falling off does not end it).

- `Dense`: 1 on success and otherwise `0.8 exp(-20 d) + 0.1 exp(-10 g)` (d: block to the top of the base, g:
  gripper to block).
- `Sparse`: -1 until success.
- `Staged`: a stepped dense reward where every stage raises a floor: reach the block 0–0.2, grasped 0.4, lifted to
  the stacking height 0.5, aligned over the base up to +0.2, lowered onto it up to +0.1, on the base 0.8 while held
  and 0.9 once released, placed 1.
- `ManiSkill`: ManiSkill StackCube-v1's normalized dense reward, `compute_dense_reward / 8`: reach
  `2(1 - tanh(5g))`, grasped `4 + (1 - tanh(5d))`, on the base `6 + (ungrasp + static) / 2` (finger opening
  fraction, `1 - tanh(10 v + w)`), placed 8; grasp, on-base and success use this env's definitions.
- `Shaped`: a dense reward that pays for every bit of progress and makes letting go on the base worth more than
  holding: reach the block `0.15(1 - tanh(5g))`; grasped `0.25 + 0.1 l + 0.15 l² n + 0.1 l c w`, at most 0.6;
  released on the base 0.9; placed 1. Here
  - l is the block's height above its resting height on the table, as a fraction of the stacking height;
  - n is `1 - xy / 0.42 m`, nearness to the base's centre;
  - c is `1 - xy / (0.9 * half block size)`, centring over the part of the top face where a released block stays
    (l, n and c are clipped to [0, 1]);
  - w is `1 - tanh(10 h)`, h the height above the stacked position, clipped at 0.

  Released on the base means touching it over that part of the top face, with the tower standing. A released block
  that is still falling onto it (at most 1 cm below the stacked position and at least 0.8 of the stacking height up)
  keeps the grasped value.
- `LiftRamp`: Shaped's stages, but grasping the block on the table pays little and clearing the table pays most, so
  a grasped block is worth lifting: reach `0.1(1 - tanh(5g))`; grasped `0.15 + 0.25 r + 0.1 l² n + 0.1 l c w`, at
  most 0.6; released and placed as in Shaped. l, n, c and w are as in Shaped; r is the clearance of the block's
  lowest point above the table over 3 cm, clipped to [0, 1], so a block tipped onto an edge on the table earns none.

```
python examples/run.py --policy user --task Onto1Fixed --num_distractors 2 --environment Stack
```

### MulticolorShape
Targets and distractors are spheres, cubes, the Language Table block shapes moon, star and pentagon, or circle,
triangle and heart prisms in the same style, and the instruction names color and shape (e.g. `reach the red star`). With at least one
distractor, one of them has the target's color and another shape; with at least two, another has the target's shape
and another color; every (color, shape) pair appears at most once. `target_shape` in `info` indexes `MULTISHAPE_NAMES`.

In Reach the mesh shapes are visual only, like the sites: 8 cm across (the sphere's diameter), never touched by the
gripper. They face the frontview camera, so the outline stays readable, with a random twist per episode for variety
(up to 30 degrees in the outline's plane and 20 degrees out of it; `ReachEnv.MESH_MAX_ROLL` / `MESH_MAX_TILT`). Cubes
are twisted too: any turn about the vertical and up to 20 degrees of tilt (`CUBE_MAX_YAW` / `CUBE_MAX_TILT`). The mesh
shapes are STL files in `multi_object_fetch/assets/meshes`, converted from Language Table's OBJ blocks with
`scripts/convert_language_table_meshes.py` (the environments were written for MuJoCo 2.1, which cannot read OBJ). The
circle, triangle and heart are made by `scripts/make_prism_meshes.py`, with the pentagon's thickness and chamfered
edges, centered on the shape's own center (for the triangle and heart, that of their smallest enclosing circle) rather
than its bounding box.
```
python examples/run.py --policy random --task MulticolorShape --num_distractors 4 --environment Reach
```

In Push the blocks are physical: each lies flat on the table with a random turn about the vertical (cubes up to 45
degrees) and has the density of the 2 kg block. Push has no spheres (`ManipulateEnv.EXCLUDED_SHAPES`): a
pushed sphere bounces off the gripper and rolls on (its contacts have no rolling friction), about 20 cm after a
full-speed push against about 1 cm for the flat shapes, often off the table. The other 7 shapes keep their
`MULTISHAPE_NAMES` indices and held-out pairs; every color still appears in Push training with at least 5 of them. MuJoCo collides a mesh as its convex hull, so the mesh
shapes collide as convex prisms of their outlines, generated into `multi_object_fetch/assets/meshes/pieces` with
`scripts/make_convex_pieces.py` (moon: 4 pieces; star: one wedge per arm; heart: 2 halves split at the notch; the others: 1; the thin triangles at the
star's notch bottoms count for its mass only, in `pieces/fill`). The pieces have stiff contacts (`STIFF_CONTACT`);
cubes keep MuJoCo's defaults. These blocks always start at rest, also with `zero_object_velocities=False`.
Pick does not support the shapes.
```
python examples/run.py --policy random --task MulticolorShape --num_distractors 4 --environment Push
```

Difficulty levels fix how confusable the distractors are: in `MulticolorShapeC{c}S{s}` exactly `c` distractors have
the target's color (and another shape), exactly `s` its shape (and another color), and the rest share neither, e.g.
`PushMulticolorShapeC2S1_4Distractors_Dense-v1`. Every `c + s <= N` is registered for N = 0 to 4 distractors, also with
`_Train` and `_Val` (see below); in code, pass `same_color=c, same_shape=s`. In every MulticolorShape episode `info`
gives the counts as `same_color_distractors` and `same_shape_distractors` (-1 in other tasks).

Held-out color-shape pairs, to test generalization to unseen combinations: `_Train` IDs (e.g.
`ReachMulticolorShape_4Distractors_Dense_Train-v1`) never show a held-out pair, on the target or any distractor;
`_Val` IDs always instruct a held-out pair (distractors may use any pair). IDs without a suffix use every pair. The
default held-out pairs (`MULTICOLORSHAPE_HELDOUT`) are 4 colors per shape; with 8 shapes every color is held out for
exactly 2 and still appears in training with 6, and both guaranteed distractors (same color, same shape) exist in every split:

| shape | held-out colors |
|:--|:--|
| sphere | green, dark slate gray, saddle brown, midnight blue |
| cube | dark green, dark khaki, turquoise, red |
| moon | orange, yellow, violet red, blue |
| star | spring green, thistle, magenta, dodger blue |
| pentagon | green, dark slate gray, saddle brown, midnight blue |
| circle | dark green, dark khaki, turquoise, red |
| triangle | orange, yellow, violet red, blue |
| heart | spring green, thistle, magenta, dodger blue |

Other pairs can be held out with `gym.make(..., split='train' or 'val', heldout_pairs=[('red', 'star'), ...])`.
The `_Train` / `_Val` IDs have a fourth `_`-separated part, so they go through `gym.make`; dynalang's `mof_` task
names (`{Env}{Task}_{n}Distractors_{Reward}-v1`) do not parse them.

### 24-color palette and held-out colors
`Multicolor` and `MulticolorShape` can use a second palette, to test whether a model composes known words into unseen
color names: 7 color terms, each dark, plain and light (21 colors), plus 3 colors named by new words
(`color_vocab='24color'`, names `COLORS24_NAMES`, RGB `ColorsMixin.COLORS24`). The shades are built in OKLCH with a
lightness shift, hue and chroma jittered per color, so "dark" and "light" are a consistent direction but no exact RGB
offset. Rendered (CPU), every pair is at least CIEDE2000 10 apart and no face is darker than L* 18.
`info["target_color"]` indexes `env.color_names`.

| term | dark | (none) | light |
|:--|:--|:--|:--|
| red | **dark red** | **red** | **light red** |
| orange | **dark orange** | **orange** | light orange |
| yellow | dark yellow | yellow | **light yellow** |
| green | **dark green** | **green** | **light green** |
| turquoise | **dark turquoise** | turquoise | light turquoise |
| blue | **dark blue** | **blue** | **light blue** |
| purple | dark purple | **purple** | **light purple** |
| new words | pink, gray, tan | | |

**Bold**: the 15 training colors (`COLORS24_TRAIN`): three terms with all three shades, a (dark, plain) pair, a
(plain, light) pair, one dark and one light only. The other 6 (`COLORS24_VAL`) are unseen combinations of words seen
in training; the new words (`COLORS24_HARD`) are a harder test.

| task name | target color | other objects' colors |
|:--|:--|:--|
| `Multicolor24ColorTrain`, `MulticolorShape24ColorTrain` | a training color | training colors |
| `...24ColorVal` | a val color | any of the 21 |
| `...24ColorHard` | pink, gray or tan | any of the 24 |

The split is in the task name, so the IDs keep three parts for dynalang, e.g.
`ReachMulticolor24ColorVal_4Distractors_Dense-v1`; levels go after `24Color`:
`PushMulticolorShape24ColorC1S1Train_4Distractors_Dense-v1`. In code: `gym.make(..., color_vocab='24color',
color_split='train' | 'val' | 'hard')`; the palette always has a split, which replaces the held-out pairs (`split`).
Stack and the other tasks use the classic colors.

### Which object the gripper is at
In every Reach task `info` tells which object the gripper is at, so that a failure can be put down to the wrong color,
the wrong shape or no choice at all. Objects are numbered from the target (0) through the distractors (1, ...).

- `nearest_object`, `nearest_dist`: the object nearest to the gripper and its distance.
- `selected_object`: the same object if it is within the success distance (5 cm), else -1.
- `nearest_kind`, `selected_kind`: its relation to the target, as an index into `multi_object_fetch.env.OBJECT_KINDS`:
  `target`, `same_color` (other shape), `same_shape` (other color) or `other`; -1 if nothing is selected. Outside
  MulticolorShape every distractor is `other`.
- `num_objects_visited`: how many different objects were selected so far in the episode, including those the gripper
  only passes and those it already starts at (objects are placed without regard to the gripper), so a value above 1
  alone does not show a search.
- `object_colors`, `object_shapes`: every object's color and shape index, target first (empty outside MulticolorShape).

### Language
Task instructions are a closed set listed in `multi_object_fetch/language/sentences.txt`. Token ids and T5-small
embeddings are precomputed into `multi_object_fetch/language/embeds.pkl`, so the environment does not need a
language model at runtime. `multi_object_fetch.language.LanguageWrapper` streams the instruction one token per step.

A cached `embeds.pkl` is included in the repo (and in the installed package). Rebuild it after editing
`sentences.txt`:
```
pip install torch transformers
python scripts/embed_offline.py \
  --infile multi_object_fetch/language/sentences.txt \
  --outfile multi_object_fetch/language/embeds.pkl \
  --model t5
```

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
The moon, star and pentagon meshes are from [Language Table](https://github.com/google-research/language-table) (Apache 2.0).