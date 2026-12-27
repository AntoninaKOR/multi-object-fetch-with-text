# MuJoCo 4.1 port: parity with mujoco-py 2.1

The goldens in `tests/golden/` were recorded with the original code, the `dev` branch (commit
`189886a`, with the text tasks; plus `621e22a`, which lets numpy 1 read its `embeds.pkl`), on
mujoco-py 2.1.2.14 / MuJoCo 2.1.0, and the reference reproduces all of them (images within two
intensity levels on at most 0.1% of pixels: the GPU rasteriser is not bit-exact between runs).
`pure_registration` and the probes of the Shaped and LiftRamp rewards (`rewards_*`,
`info_stack_*_shaped`, `info_stack_*_liftramp`) were recorded with the `stack-shaped-reward`
branch (`5dc5738`, `dev` plus those two rewards, and `621e22a`) on victrix, where the other
physics goldens are reproduced within 1e-15. The port (branch `dev_mujoco4`, `mujoco` 4.1.0,
and fbc, the MuJoCo 4.1 port of fetch-block-construction) is compared with the tolerances in
`mof_testlib/tolerances.py`. Each category's default is the target set before porting, and the
overrides there are the residuals measured below (about 2x, rounded up).

Run `python tests/parity_report.py --keys` under either interpreter for the live numbers.

## What the port changes

- `mujoco_py` is replaced by `fbc.envs.robotics.mujoco_compat`,
  which keeps mujoco-py's `sim` interface, `TextureModder` (skybox noise) included.
  Each simulation owns its rendering context, so the offscreen-buffer binding added in
  `e1c7408` for alternating renders is no longer needed (`render_alternating` checks it).
- The generated MJCF had `<-- Add additional cameras -->`, which MuJoCo 2.1's parser
  accepted and 4.1's rejects; it is now a comment.
- MulticolorShape twists its cubes and mesh shapes by writing `site_quat` at reset. MuJoCo
  4.1's compiler marks sites that share their body's orientation (`site_sameframe`), and
  then ignores `site_quat`; MuJoCo 2.1 had no such shortcut. The env clears the mark for its
  target and distractor sites, so the twists show as in 2.1.
- `setup.py` installs the language data (`embeds.pkl`, `sentences.txt`) and the meshes, so
  the text tasks also work from a non-editable install.
- Push, Pick and Stack (`ManipulateEnv`) take `zero_object_velocities`, on by default: a reset
  starts the blocks at rest instead of with the velocities of the stored state (the
  overlapping blocks pushed apart for 10 steps: up to 1.4 m/s with four distractors, a
  jump of up to 7.5 mm in the first step on 2.1). The suite builds every Push and Pick env
  with it off (`scenarios.PARITY_KWARGS`), as 2.1 behaved; `test_port.py` covers the default.
- A step that raises `MujocoException` ends the episode at the last good step: the env goes back
  to that step's simulation state (or the reset's), with the controls and mocap target from
  before the failed action and MuJoCo's reset, and returns a copy of its observation. `dev`
  went back to the state stored at construction, so the last observation, and a frame rendered
  after it (as `datasets/generate.py` saves), showed the blocks and arm where the env was
  built. On the port, `api_unstable_step` leaves the observation and state it records out of
  the comparison with 2.1 (`test_port.py` checks them).
- MulticolorShape has two more shapes (circle and triangle), difficulty levels
  (`MulticolorShapeC{c}S{s}`) and Push tasks, and `info` has 10 more keys
  (`tolerances.PORT_INFO_KEYS`), see "Tasks 2.1 does not have" below.
- The asset cache is keyed by a fingerprint of fbc's assets
  (`~/.cache/multi_object_fetch/<fingerprint>/`), so the 2.1 and 4.1 assets, which
  differ, no longer overwrite each other, and an updated fbc gets a
  fresh copy.

Everything that makes the physics behave like 2.1 lives in fbc (see
its `tests/PARITY.md`): its compat layer restores 2.1's weld rows and contact margins,
and collides convex pairs as 2.1 did in `standard` and `exact` physics (`FBC_PHYSICS`).
Box-box contacts are 2.1's only in `exact`. The default, `native`, is plain MuJoCo 4.1.

## Measured parity (worst case over all probes)

Measured in `exact` physics (`FBC_PHYSICS=exact`), the closest the port gets to 2.1.
`standard` and the default, `native`, are described in the next sections.

| Category | What | Target | Measured on 4.1 | Status |
|---|---|---|---|---|
| pure | the 264 env ids of 2.1 (the port has 714), kwargs, generated XML over the parameter grid, colours, colour distances, parser, instructions, embeddings, `LanguageWrapper`, mesh assets | exact; colour distances and quaternions 1e-12 | exact (XML after the comment fix) | met |
| model | compiled models: Reach, Push, Pick, Stack, MulticolorShape, 0-4 distractors, default and simplified robot | 1e-9 | 1e-9; mesh-derived sizes 1.9e-7, model centre 5.6e-9 | met (mesh: residual 2) |
| kinematics | poses, Jacobians, mass matrix, bias forces, and the Shaped and LiftRamp rewards, at fixed states | 1e-9 | 9e-14 | met |
| init | state after construction and after seeded resets, goals, sites, colours, instructions, shapes | 1e-6 | qpos 3.5e-7, goals 1.4e-7, qvel 2.3e-5; colours, instructions and RNG exact; two welded-tower Stack constructions differ, see below | met for positions but two; velocities: residual 1 |
| step | one `mj_step` from recorded states | 1e-6 | qpos 1.0e-8, qvel 5.8e-7, contact depth 1.5e-8, qacc 5.8e-4 | met but for qacc (residual 1) |
| env_step | one `env.step`, observation and reward | 1e-5 | observation 1.5e-7, achieved goal 7e-9, reward 1.6e-8, qvel 5.8e-6 | met |
| rollout | open-loop Reach | 1e-3 | 8e-7 | met |
| rollout_contact | open-loop Push and Pick with contacts | 1e-3 | qpos 4.0e-5, observation 4.9e-7 | met |
| task | scripted Reach, Push, Pick, 18 cases (Multicolor and MulticolorShape among them) | same outcome | 16 of 18 the same (success at the same step, final positions within 2.2e-5 m); `push_red_n1_s5` and `push_multicolor_n2_s1` differ, see below | met but two |
| render | RGB, segmentation, frames after reset, alternating envs, table colour, skybox noise, dataset episode, shapes, Stack, instruction overlay | mean ≤ 3/255; labels only at edges | RGB 0.26/255; labels differ only along label edges (at most 3.1% of a 64x64 image) | met |
| api | pickling, time limit, error paths, asset cache, RNG use, dataset CLI, text episodes and errors, a step that raises | exact | exact; physics values 3.9e-7; a step that raises returns another state on purpose, see above | met |
| info | per-step `info` of scripted Reach, Push, Pick and Stack episodes and of the dev tests' grasp and Stack situations | 2e-3; flags on 95% of steps | rewards 3.7e-3, distances 7.4e-4, finger gap 8.3e-4, speeds 1.0e-2; flags agree on 99% of steps; `push_multicolor_n1_s1` differs, see below | met but one (with overrides: 5e-3, speeds 0.03) |

## Residual differences

1. **Solver round-off.** The constraint solver converges to round-off that differs
   between the versions. It shows in accelerations (`qacc_warmstart` 3.6e-3 after
   construction, 3.2e-3 after a rendered step, 7.1e-4 after an env step, `qacc` 2.9e-4
   after one physics step)
   and in velocities (2.3e-5), long before positions (3.5e-7).
2. **Mesh processing.** Mesh-derived geom sizes differ by up to 1.9e-7 (float32 vertex
   processing), and the model's bounding statistics by 5.6e-9.
3. **Rendering.** RGB differs by 0.26/255 on average. Segmentation labels differ only
   along label edges, within one pixel (sub-pixel rasterisation).
4. **`task_push_red_n1_s5`** (an expected failure in `exact` and `standard`): the push succeeds at
   step 51 as in 2.1, but the block then ends 10 cm from 2.1's final position and the
   final success differs. The run is ill-conditioned: under mujoco-py 2.1 itself,
   moving the block by 1e-7 m at reset flips its final success the same way, and the
   port starts within 3.5e-7 of 2.1 in `qpos`.
5. **`task_push_multicolor_n2_s1`, `info_push_multicolor_n1_s1`** (expected failures in every
   mode): a fingertip grazes the block at step 31, the push leaves 2.1's trajectory, and the
   block ends 0.65 m from 2.1's final position (in the second probe it is pushed off the
   table and falls, as the scene has no floor).
6. **`init_stack_onto1fixed_n2`, `init_stack_onto2fixed_n4`** (expected failures in every
   mode): with a welded tower the free blocks are created as a stack, and `object2` drops
   3 cm onto `object0`. The impact amplifies the arm's 1e-7 differences: the top block
   settles 6.6e-5 and 8.1e-4 m from 2.1's [1e-6], qvel differs by 9.5e-4 and 2.0e-2 [5e-5].
7. **The dev branch's own tests** (`test_metrics_info.py`, run on both interpreters, expected
   failures listed per mode in `KNOWN_FAILURES` there). Three scripted episodes already fail
   under mujoco-py 2.1 here (they were written against another set-up): a push with closed
   fingers counts a step as grasped, lifted or held, and two scripted stacks end with
   `object0` not placed (`Onto1`) or never held (`Onto1Fixed`). `exact` physics fails the
   same three the same way. `standard` and `native` fail other ways: in the push the
   fingertips never both touch the block, the `Onto1` script never holds `object0` on the base,
   `Onto1Fixed` succeeds, and in `Onto2` the free tower shifts 1.4 (`native`) to 1.7 cm
   (`standard`) while `object0` is put on it [1 cm].

## Tasks 2.1 does not have

The MulticolorShape tasks come from the branch `prism-shapes-selected-object` (`b552086`), which
runs on MuJoCo 4 without fbc. The port registers its 674 env ids with the same arguments and
episode lengths, plus the 40 Shaped and LiftRamp ids of Stack.

**Scenes.** `test_prism_reference.py` compares 40 of these ids (Reach and Push; levels, splits,
0 to 4 distractors; 5 seeds each) with a recording of that branch: instruction, colours, shapes,
positions, masses, goal and, for Reach, the state after 10 random actions. In `native` physics
Reach is equal bit for bit and Push within 1e-12, apart from two differences in the physics:

- That branch enforces the ranges of the Fetch arm's joints, and fbc, like MuJoCo 2.1, does not.
  With the limits on, its torso joint stays below its minimum and everything sits 3.2e-5 m
  elsewhere. The recording was made with the limits off (see `record_prism_reference.py`).
- That branch pushes moons, stars and pentagons with a wrong mass matrix. It compiles every block
  with a centred mass, for which MuJoCo keeps a diagonal mass matrix (`dof_simplenum`), and moves
  the centre of mass afterwards (by 1.6 to 4 mm). A spinning star then turns differently: the
  largest quaternion component is off by 0.14 after 0.2 s in the air. The port compiles the
  blocks off-centre, so their mass matrix is right (`test_push_shapes.py`). Of the recorded
  states after 10 random actions, some blocks end up to 1.7 cm from that branch's; they are not
  compared.

**Reach MulticolorShape.** With 7 shapes the same seed draws other objects than 2.1's 5 shapes, so
8 probes (`tolerances.PORT_ONLY`) and the MulticolorShape parts of 3 `api_*` probes
(`PARTLY_PORT_ONLY`) are no longer compared with 2.1 but pinned to the port's own output, in every
mode. The scripted `task_reach_shape_*` and `rollout_shape_reach_axes` do not depend on the shapes
and stay compared with 2.1; so do the instructions, embeddings and meshes 2.1 has.

**Push MulticolorShape** (`test_push_shapes.py`), measured with 4 distractors:

| | `native` | `standard` | `exact` |
|---|---|---|---|
| objects that move more than 1 cm in 10 steps after a reset (of 300) | 0 (at most 0.4 mm) | 0 (at most 4.3 mm) | 3, all cubes (up to 39 cm) |
| episodes of 200 random actions that end `unstable`, mixed shapes | 0 of 100 | 0 of 50 | 0 of 20 |
| the same with five blocks of one shape | 0 of 98 | 0 of 49 | 0 of 14 |
| `env.step`, random actions (plain blocks) | 1.5 ms (1.0 ms) | 2.4 ms (1.9 ms) | 4.0 ms (7.9 ms) |

Every block has the geoms of all shapes, and a reset switches one of them on and sets the mass and
inertia. Pushed by the fingers into a second block, each shape follows the path of a block compiled
with that shape alone, in every mode (equal bit for bit where measured; the test allows 1e-9).

The scripted push reaches the goal with every shape in all three modes (at least 2 of 4 tries). In `exact` physics 2.1's
box-box contacts kick a turned cube off its place now and then
(an expected failure, `push_shapes_rest`); the plain blocks, which start square to the table, stay.
Use `native` for these tasks. The times were measured on a shared server, the three modes side by
side, and do not compare with the table under Speed.

**Grasping a shape** (`test_shape_grasp.py`). No registered task can do it yet: Push blocks the gripper and Pick
refuses shapes, so the tests open the gripper of the Push task. For shapes the contacts decide what is grasped, not
the gap between the fingers (see `step_info` and `_squeezed_by_fingers`): around a held sphere, for example, the gap
is 9 mm narrower than the sphere. "Opposition" is minus the cosine between the normals of the two fingers' deepest
contacts; a grasp needs more than 0.1 (`GRASP_OPPOSITION`). Measured with 72 scripted grasps per shape and mode,
"carried" being judged without the flags:

| | sphere | cube | moon | star | pentagon | circle | triangle |
|---|---|---|---|---|---|---|---|
| carried, `native` | 72 | 72 | 67 | 72 | 72 | 72 | 72 |
| carried, `standard` / `exact` | 72 / 72 | 72 / 72 | 42 / 45 | 46 / 41 | 70 / 70 | 72 / 72 | 50 / 44 |
| steps of a carry the block rule calls held, `native` | 0% | 100% | 40% | 73% | 98% | 100% | 83% |
| lowest opposition while carried, `native` | 1.00 | 0.81 | 0.77 | 0.23 | 0.79 | 1.00 | 0.50 |

With closed fingers that push the shape or press on it from above the opposition is at most 0, reached when a
cube's corner wedges between them. Two limits: a corner pushed in between half-open fingers can count as grasped
for a few steps (never as held: it is on the table), and a shape that slips out of the fingers can lose the flags
while they still carry it (a circle gripped 3.5 cm off its middle, half of the steps; one of 812 steps of the
triangle in `exact` physics). Neither the force of the contacts nor the place of the grip separates these cases.

In `standard` and `exact` physics some shapes tremble on the table after the release (circle and pentagon at 0.01
to 0.02 m/s), so `placed`, which wants less than 0.01 m/s, can stay false there.

## `standard` physics

Box-box contacts come from MuJoCo 4.1's own collider, so blocks
rest at the correct contact depth instead of 2.1's doubled one, a few tenths of a
millimetre higher, and contacts push back harder. The environments create their blocks
3 cm inside each other and 4.5 cm inside the table and let them settle for 10 physics
steps, so this matters most at construction: with several blocks the stack is pushed
apart much harder than in 2.1 (with 5 blocks the top one is still in the air, 25 cm
above 2.1's, when the initial state is stored). Reach has no boxes and is unaffected.

52 probes then differ beyond their tolerances. They are expected failures in that mode
(`MODE_DIFFERENCES["standard"]` in `mof_testlib/tolerances.py`, one measured explanation
each):

| Probes | Differs from 2.1 by [tolerance] |
|---|---|
| `init_push_red_n0` | `height_offset`, goals and reset observation 2.6e-4 m [1e-6] |
| `init_pick_red_n2`, `init_push_odd_n3`, `init_pick_reddest_n4`, `init_pick_oddgroups_n4` | `height_offset` 1.6e-4 to 3.6e-4 m [1e-6]; initial `qpos` 7.6e-3 to 0.25 [1e-6] |
| `step_raw_push`, `step_raw_pick`, `step_raw_pick_random` | contact depth 2.2e-2, 1.9e-3, 4.4e-4 [1e-6]; after one physics step `qpos` 2.0e-3, 7.7e-5, 5.3e-6 [1e-6] |
| `step_env_push`, `step_env_pick`, `step_env_pick_random` | after one env step `qpos` 4.0e-2, 3.8e-3, 5.0e-4 [1e-5] |
| `rollout_pick_table_press`, `rollout_pick_random` | final `qpos` 2.9e-3 and 0.33 (a block knocked elsewhere) [1e-3] |
| `task_push_red_n1_s1`, `task_push_odd_n2_s1` | block ends 13 cm and 6.7 cm from 2.1's; first success 14 steps apart in the second [5 steps] |
| `task_push_reddest_n4_s1` | a block still moving after construction leaves the table and, with no floor in the scene, falls: the achieved goal ends 13 m below 2.1's |
| `render_push_frontview`, `render_pick_topview`, `render_pick_simplified` | state after the rendered step: `qpos` 1.6e-4 to 5.0e-4 [1e-4] |
| `init_push_multicolor_n3`, `init_pick_multicolor_n4`, `init_stack_onto1_n0`, `init_stack_onto2_n1`, `init_stack_onto1fixed_n2`, `init_stack_onto2fixed_n4` | as the constructions above: initial `qpos` 5.1e-4 to 0.25 [1e-6] |
| `step_raw_stack`, `step_raw_stack_fixed`, `step_env_stack`, `step_env_stack_fixed` | after one physics step `qpos` 7.8e-5 and 2.6e-4 [1e-6]; after one env step 3.8e-3 and 7.6e-3 [1e-5] |
| `rollout_multicolor_push_random`, `rollout_stack_random`, `rollout_stack_fixed_random` | final `qpos` 1.0e-2 to 0.71 (a block tipped over) [1e-3] |
| `task_push_multicolor_n2_s1` | succeeds 93 steps from 2.1's; the block ends 0.32 m from 2.1's |
| `render_multicolor_pick`, `render_stack_frontview`, `render_stack_fixed_topview` | images match; state after the rendered step `qpos` 2.8e-4 to 2.5e-3 [1e-4] |
| `info_push_red_n0_s2`, `info_push_multicolor_n1_s1`, `info_grasp_events` | the scripted pushes leave 2.1's trajectory: success differs on up to 25% of the steps [5%] |
| `info_pick_*` (3) | reward 5.7e-3 to 7.2e-3 [5e-3]; in `pick_odd_n2_s3` success comes a step apart |
| `info_stack_*` (10) | `object0` is held, lifted and touched on 12-13% of the steps differently [5%]; rewards up to 0.23 [5e-3]; the free Onto2 tower shifts 1.7 cm; a block dropped at the corner of the xy tolerance is placed a step apart |

All Pick tasks still end as in 2.1, as do the Reach probes and Multicolor's scripted Pick.

## `native` physics (the default)

Plain MuJoCo 4.1: the weld that holds the gripper to its mocap target pulls differently,
contact margins add up instead of taking the larger one, convex pairs get several
contacts, box-box contacts have their full depth, and `ctrl`, `mocap_quat` and
`qacc_warmstart` keep what the program wrote. 71 probes differ beyond their tolerances
(`MODE_DIFFERENCES["native"]`):

| Probes | Differs from 2.1 by [tolerance] |
|---|---|
| `init_reach_*` (5) | the arm settles 1.3e-3 from 2.1's joint angles [1e-6]; gripper and goals 4.8e-5 m [1e-6] |
| `init_push_*`, `init_pick_*` (5) | as in `standard` (`height_offset` 1.6e-4 to 3.6e-4 m, initial `qpos` up to 0.25 [1e-6]), plus the arm as above |
| `step_raw_reach`, `step_raw_push`, `step_raw_pick`, `step_raw_pick_random` | after one physics step `qpos` 1.0e-5, 2.0e-3, 7.7e-5, 8.6e-5 [1e-6] |
| `step_env_reach`, `step_env_push`, `step_env_pick`, `step_env_pick_random` | after one env step `qpos` 2.4e-2, 5.4e-2, 1.4e-2, 3.6e-2 [1e-5]; achieved goal up to 5.5e-3 m |
| `rollout_reach_axes`, `rollout_reach_out_of_range` | the gripper ends 1.5e-2 and 6.5e-3 m from 2.1's [1e-3] |
| `rollout_pick_zero`, `rollout_pick_gripper`, `rollout_pick_table_press`, `rollout_pick_random`, `rollout_push_random` | final `qpos` 3.6e-3 to 0.70 [1e-3] |
| `task_pick_red_n1_s1` | succeeds at step 43 instead of 55 [5 steps], ends as in 2.1 |
| `task_push_odd_n2_s1`, `task_push_red_n1_s5` | succeed at steps 97 and 36 instead of 13 and 51, and still hold at the end as in 2.1 |
| `task_push_red_n1_s1` | never succeeds (2.1: at step 35) |
| `task_push_reddest_n4_s1` | as in `standard`: a block leaves the table, the achieved goal ends 22 m below 2.1's |
| `render_*` (5 probes) | images match; the state after rendering differs as above |
| `render_dataset_episode` | the episode drifts: its last frame differs by 4.0/255 on average [3/255] |
| `init_reach_multicolor_n2` | the arm as above; `mocap_quat` keeps the unnormalised value the env writes (0.29 from 2.1's normalised one [1e-6]) |
| `init_push_multicolor_n3`, `init_pick_multicolor_n4`, `init_stack_*` (4) | as in `standard`, plus the arm |
| `step_raw_stack`, `step_raw_stack_fixed`, `step_env_stack`, `step_env_stack_fixed` | after one physics step `qpos` 3.5e-4 and 1.4e-3 [1e-6]; after one env step 5.5e-2 and 9.7e-2 [1e-5] |
| `rollout_shape_reach_axes`, `rollout_multicolor_push_random`, `rollout_stack_random`, `rollout_stack_fixed_random` | the gripper ends 1.5e-2 m from 2.1's; final `qpos` 4.8e-2 to 0.18 [1e-3] |
| `task_push_multicolor_n2_s1` | succeeds 84 steps from 2.1's; the block is pushed off the table |
| `render_multicolor_pick`, `render_stack_frontview`, `render_stack_fixed_topview` | images match; the state after rendering differs as above |
| `info_*` (15) | as in `standard`; also `info_pick_red_n1_s1`: the pick lifts the block at other steps (reward 0.76 [5e-3]) |

The other 12 scripted tasks (3 Reach, 5 Pick, Multicolor Reach and Pick, 2 MulticolorShape Reach) end as in 2.1,
at the same step.

## Pinned output

The probes that differ from 2.1 in `standard` and in `native` are also pinned to the
port's own output in that mode (`tests/golden/port_standard`, `tests/golden/port_native`,
recorded with `FBC_PHYSICS=<mode> python tests/record_goldens.py --pin`;
`test_pinned.py`, tolerance 1e-6, images ±2 levels as GPU rasterisation varies from run
to run). So are, in all three modes (`port_exact` too), the MulticolorShape scenes that 2.1 does not
have (`PORT_ONLY`, `PARTLY_PORT_ONLY`). The suite compares only the pins of the mode it runs in, so any change to that
mode's behaviour is caught. The pins were recorded with `mujoco` 4.1.0 on apollinaris, on
victrix for the Shaped and LiftRamp probes, and on the sr-006 server for the MulticolorShape scenes,
all with GPU rendering (EGL). "Other machines" says what may differ elsewhere.

## Other machines

What the machine changes, and how the suite compares it:

- **CPU rendering** (`MUJOCO_GL=osmesa`) draws edges and shading differently from the GPU of the
  recordings (18% of the pixels of a frame, mostly by a few levels). The images of the pins then have the
  limits used against 2.1 (mean ≤ 3/255, ≤ 1% of pixels off by more than 40, labels only at edges); every other
  pinned value keeps 1e-6. Images under 32x32 pixels, which are mostly edges, may have 2% of pixels off:
  CPU rendering alone puts 0.8% of a 24x20 frame that far off.
- **The font** of the instruction overlay is the system's. The bar and the frame around the text are compared
  exactly, the text by the place and size of its lines.
- **The CPU's maths**: numpy's `sin` and `cos` (AVX512) and OpenBLAS's kernels round differently, by 1e-16
  in quaternions and 5e-14 in colour distances; both are compared to 1e-12.
- **MuJoCo itself**: with the same binary, model and inputs, the last digits differ after 20 to 200 physics steps
  on sr-006 (Xeon, glibc 2.31) and victrix (glibc 2.43); numpy's, OpenBLAS's and glibc's CPU settings do not
  change that. Two contact episodes amplify it in `native`: `info_pick_odd_n2_s3` (2.0e-3 in the block speed, 1.3e-4
  elsewhere) and `render_dataset_episode` (rewards 4.5e-5). Their pins have the limits their probes
  have against 2.1 (5e-3, speeds 0.03; `tolerances.DRIFTING_PINS`).

If a pin fails on another machine for none of these reasons, find out why before re-recording it.

## Speed

Per `env.step` (20 physics steps, no rendering), random actions, on apollinaris (AMD Ryzen 5
4600H), median of three rounds that ran the four engines in turn:

| | Reach, 2 distractors | Push, 1 | Push, 4 | Pick, 2 | Pick, 4 |
|---|---|---|---|---|---|
| mujoco-py 2.1 | 0.80 ms | 1.15 ms | 1.84 ms | 1.34 ms | 1.75 ms |
| `native` | 0.53 ms | 0.71 ms | 0.93 ms | 0.76 ms | 0.88 ms |
| `standard` | 1.64 ms | 2.24 ms | 2.52 ms | 2.17 ms | 2.27 ms |
| `exact` | 1.60 ms | 5.61 ms | 9.51 ms | 6.81 ms | 9.00 ms |

A whole Push episode with 4 distractors (100 steps, `env.step` and, if asked,
`env.render` after every step; the port's blocks start at rest), in steps per second:

| | scripted, no frames | 64x64 frames | 256x256 frames | random, no frames | 64x64 | 256x256 |
|---|---|---|---|---|---|---|
| mujoco-py 2.1 | 504 | 428 | 394 | 525 | 399 | 328 |
| `native` | 785 | 603 | 561 | 960 | 619 | 515 |
| `standard` | 261 | 229 | 185 | 361 | 229 | 215 |
| `exact` | 101 | 88 | 84 | 101 | 84 | 82 |

Absolute times depend on the machine's state: in one of the rounds every `native`
measurement was about 1.5x slower, close to what an earlier measurement gave for all three
modes. Times measured side by side compare reliably.

`standard` and `exact` restore 2.1's weld rows, contact margins and inputs in Python on
every physics step, and `exact` also runs 2.1's box-box collider in Python, whose cost
grows with the number of touching box pairs.
