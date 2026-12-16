# MuJoCo 4.1 port: parity with mujoco-py 2.1

The goldens in `tests/golden/` were recorded with the original code (`master`, commit
`e1c7408`) on mujoco-py 2.1.2.14 / MuJoCo 2.1.0, and the reference reproduces all of
them (images within two intensity levels on at most 0.1% of pixels: the GPU rasteriser
is not bit-exact between runs). The port (branch `master_mujoco4`, `mujoco` 4.1.0, and
fetch-block-construction's MuJoCo 4.1 port) is compared with the tolerances in
`mof_testlib/tolerances.py`. Each category's default is the target set before porting,
and the overrides there are the residuals measured below (about 2x, rounded up).

Run `python tests/parity_report.py --keys` under either interpreter for the live numbers.

## What the port changes

- `mujoco_py` is replaced by `fetch_block_construction.envs.robotics.mujoco_compat`,
  which keeps mujoco-py's `sim` interface, `TextureModder` (skybox noise) included.
  Each simulation owns its rendering context, so the offscreen-buffer binding added in
  `e1c7408` for alternating renders is no longer needed (`render_alternating` checks it).
- The generated MJCF had `<-- Add additional cameras -->`, which MuJoCo 2.1's parser
  accepted and 4.1's rejects; it is now a comment.
- Push and Pick (`ManipulateEnv`) take `zero_object_velocities`, on by default: a reset
  starts the blocks at rest instead of with the velocities of the stored state (the
  overlapping blocks pushed apart for 10 steps: up to 1.4 m/s with four distractors, a
  jump of up to 7.5 mm in the first step on 2.1). The suite builds every Push and Pick env
  with it off (`scenarios.PARITY_KWARGS`), as 2.1 behaved; `test_port.py` covers the default.
- The asset cache is keyed by a fingerprint of fetch-block-construction's assets
  (`~/.cache/multi_object_fetch/<fingerprint>/`), so the 2.1 and 4.1 assets, which
  differ, no longer overwrite each other, and an updated fetch-block-construction gets a
  fresh copy.

Everything that makes the physics behave like 2.1 lives in fetch-block-construction (see
its `tests/PARITY.md`): its compat layer restores 2.1's weld rows and contact margins,
and collides convex pairs as 2.1 did. Box-box contacts are 2.1's only with
`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1`.

## Measured parity (worst case over all probes)

Measured with the box-box emulation on (`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1`), the
closest the port gets to 2.1. The default, with it off, is described in the next section.

| Category | What | Target | Measured on 4.1 | Status |
|---|---|---|---|---|
| pure | 84 env ids, kwargs, generated XML over the parameter grid, colours, colour distances, parser | exact | exact (XML after the comment fix) | met |
| model | compiled models: Reach, Push, Pick, 0-4 distractors, default and simplified robot | 1e-9 | 1e-9; mesh-derived sizes 1.9e-7, model centre 5.6e-9 | met (mesh: residual 2) |
| kinematics | poses, Jacobians, mass matrix, bias forces at fixed states | 1e-9 | 9e-14 | met |
| init | state after construction and after seeded resets, goals, sites, colours | 1e-6 | qpos 3.5e-7, goals 1.4e-7, qvel 2.3e-5; colours and RNG exact | met for positions; velocities: residual 1 |
| step | one `mj_step` from recorded states | 1e-6 | qpos 9e-9, qvel 5.8e-7, contact depth 1.2e-8, qacc 2.9e-4 | met but for qacc (residual 1) |
| env_step | one `env.step`, observation and reward | 1e-5 | observation 1.5e-7, achieved goal 7e-9, reward 1.6e-8, qvel 5.8e-6 | met |
| rollout | open-loop Reach | 1e-3 | 8e-7 | met |
| rollout_contact | open-loop Push and Pick with contacts | 1e-3 | qpos 4.0e-5, observation 4.9e-7 | met |
| task | scripted Reach, Push, Pick, 13 cases | same outcome | 12 of 13 the same (success at the same step, final positions within 2.2e-5 m); `push_red_n1_s5` differs, see below | met but one |
| render | RGB, segmentation, frames after reset, alternating envs, table colour, skybox noise, dataset episode | mean ≤ 3/255; labels only at edges | RGB 0.26/255; labels differ only along label edges (at most 3.1% of a 64x64 image) | met |
| api | pickling, time limit, error paths, asset cache, RNG use, dataset CLI | exact | exact; physics values 3.9e-7 | met |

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
4. **`task_push_red_n1_s5`** (an expected failure in both modes): the push succeeds at
   step 51 as in 2.1, but the block then ends 10 cm from 2.1's final position and the
   final success differs. The run is ill-conditioned: under mujoco-py 2.1 itself,
   moving the block by 1e-7 m at reset flips its final success the same way, and the
   port starts within 3.5e-7 of 2.1 in `qpos`.

## Default: box-box emulation off

Without the emulation, box-box contacts come from MuJoCo 4.1's own collider, so blocks
rest at the correct contact depth instead of 2.1's doubled one, a few tenths of a
millimetre higher, and contacts push back harder. The environments create their blocks
3 cm inside each other and 4.5 cm inside the table and let them settle for 10 physics
steps, so this matters most at construction: with several blocks the stack is pushed
apart much harder than in 2.1 (with 5 blocks the top one is still in the air, 25 cm
above 2.1's, when the initial state is stored). Reach has no boxes and is unaffected.

19 probes then differ beyond their tolerances. They are expected failures in that mode
(`BOXBOX_DEPTH_DIFFERENCES` in `mof_testlib/tolerances.py`, one measured explanation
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

All Pick tasks still end as in 2.1, as do the Reach probes.

The same 19 probes are also pinned to the port's own output with the emulation off
(`tests/golden/port_boxbox_off`, recorded with `record_goldens.py --pin-boxbox-off`;
`test_boxbox_off_pinned.py`, tolerance 1e-6). They pass in the default mode, where the
output matches bit for bit, so any change to that behaviour is caught. With
`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` they fail by design (differences of 3e-2 and more).
The pins hold for the machine and MuJoCo build that recorded them (apollinaris,
`mujoco` 4.1.0); on another one, re-record them after confirming nothing else changed.

## Speed

Per `env.step` (20 physics steps, no rendering), random actions:

| | Reach, 2 distractors | Push, 1 | Push, 4 | Pick, 2 | Pick, 4 |
|---|---|---|---|---|---|
| mujoco-py 2.1 | 0.80 ms | 1.16 ms | 1.84 ms | 1.35 ms | 1.74 ms |
| Port (default, emulation off) | 1.58 ms | 2.18 ms | 2.46 ms | 2.17 ms | 2.34 ms |
| Port with `FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` | 1.58 ms | 5.64 ms | 9.53 ms | 6.81 ms | 8.96 ms |

The emulation runs MuJoCo 2.1's box-box collider in Python on every physics step; its
cost grows with the number of touching box pairs.
