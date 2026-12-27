"""Comparison policy per probe category.

The reference must reproduce its own goldens bit for bit, which proves they are
deterministic. The port is compared with the tolerances below: the default of each
category is the target set before porting; overrides are residuals measured on MuJoCo
4.1, explained in tests/PARITY.md.
"""
from mof_testlib import backend
from mof_testlib.goldens import EXACT, Policy, Tol

# Values that come from an RNG or from the code alone, never from physics.
_EXACT_KEYS = (("*/colors/*", EXACT), ("*rng_next", EXACT))

# Solver internals: the constraint solver converges to round-off that differs between
# the versions, which shows in accelerations long before positions.
_SOLVER = (("*qacc_warmstart", Tol(atol=1e-2)), ("*qvel", Tol(atol=5e-5)))

PORT_POLICIES = {
    # numpy's sin and cos (AVX512) and OpenBLAS's kernels round differently on different CPUs.
    "pure": Policy(EXACT, overrides=(("delta_e_*", Tol(rtol=1e-12)), ("quat/*", Tol(atol=1e-12)))),
    # Mesh processing (float32 vertices) moves mesh-derived sizes by up to 1.9e-7, and
    # the model's bounding statistics with them.
    "model": Policy(Tol(atol=1e-9, rtol=1e-9), overrides=(
        ("mesh_geom_size", Tol(atol=5e-7)), ("vis/stat/*", Tol(atol=2e-8, rtol=1e-9)),
        # inertia frames of the MulticolorShape meshes (static bodies): 1.8e-7 apart
        ("fields/body_iquat", Tol(atol=1e-6)))),
    "kinematics": Policy(Tol(atol=1e-9, rtol=1e-7)),
    "init": Policy(Tol(atol=1e-6), overrides=_EXACT_KEYS + _SOLVER),
    "step": Policy(Tol(atol=1e-6), overrides=(("*qacc", Tol(atol=1e-3)), ("*qvel", Tol(atol=2e-6)))),
    "env_step": Policy(Tol(atol=1e-5), overrides=(
        ("*qacc_warmstart", Tol(atol=2e-3)), ("*qvel", Tol(atol=2e-5)))),
    "rollout": Policy(Tol(atol=1e-3)),
    "rollout_contact": Policy(Tol(atol=1e-3)),
    "task": Policy(Tol(atol=5e-3)),  # compare_task applies its own outcome tolerances
    # compare_render applies its own image tolerances; these are for the other keys
    "render": Policy(Tol(atol=1e-4), overrides=(
        ("*skybox", EXACT), ("*table_rgba", EXACT), ("actions", EXACT), ("files", EXACT),
        ("num_frames", EXACT), ("*_equal", EXACT), ("*_differs_from_*", EXACT),
        ("phys/*", Tol(atol=1e-3))) + _SOLVER),
    "api": Policy(EXACT, overrides=(("*phys/*", Tol(atol=5e-4)),)),
    # Positions, distances and rewards over episodes of 50 to 200 steps with contacts; speeds
    # (and the ManiSkill reward, which has 1 - tanh(10 * speed) in it) vary more. Flags are
    # compared on the fraction of steps they agree on (probes_text.compare_info).
    "info": Policy(Tol(atol=5e-3), overrides=(("*object_speed", Tol(atol=0.03)),
                                              ("*maniskill_reward", Tol(atol=0.03)))),  # compare_info applies its own per-step tolerances
}

# Text substitutions the port makes in the generated MJCF, applied to the 2.1 golden
# before the exact comparison. MuJoCo 2.1's XML parser accepted "<-- ... -->" (no "!");
# MuJoCo 4.1's rejects it.
XML_PORT_FIXES = (
    ("<-- Add additional cameras -->", "<!-- Add additional cameras -->"),
)

# Probes whose 2.1 outcome the port does not reproduce, with the reason. Their tests
# are expected to fail on the port (strict: an unexpected pass fails too). Where the
# physics mode of the run lists a probe itself (MODE_DIFFERENCES), its reason is used.
KNOWN_PORT_DIFFERENCES = {
    "task_push_red_n1_s5": "the push succeeds at step 51 as in 2.1, but the block then ends "
                           "10 cm away from 2.1's final position and the final success "
                           "differs: this run is ill-conditioned, since under mujoco-py 2.1 "
                           "itself moving the block by 1e-7 m at reset flips the final "
                           "success the same way",
    # The dev branch's tasks. Numbers measured in exact physics.
    "init_stack_onto1fixed_n2": "the welded tower blocks get no initial position, so the free blocks "
                                "start as a stack: object2 drops 3 cm onto object0, object3 is created "
                                "inside object2. The impact amplifies the arm's 1e-7 differences: the top "
                                "block settles 6.6e-5 m from 2.1's [1e-6], qvel differs by 9.5e-4 [5e-5]",
    "init_stack_onto2fixed_n4": "the same stacked start with 5 free blocks: the top block settles 8.1e-4 m "
                                "from 2.1's [1e-6], qvel differs by 2.0e-2 [5e-5], height_offset by "
                                "2.0e-5 m [1e-6]",
    "task_push_multicolor_n2_s1": "a fingertip grazes the block, the push leaves 2.1's trajectory, and the "
                                  "block ends 0.65 m from 2.1's final position [5e-3]",
    "info_push_multicolor_n1_s1": "from step 31, when a fingertip grazes the block, the push leaves 2.1's "
                                  "trajectory; it ends pushing the block off the table (88 m below, there "
                                  "is no floor)",
}

# Further differences per physics mode (FBC_PHYSICS); "exact" has none.
#
# standard: MuJoCo 2.1's box-box collider reported half the depth of face-to-face
# contacts, so blocks sank twice as deep into the table and into each other. With MuJoCo
# 4.1's collider they rest at the correct depth, a few tenths of a millimetre higher, and
# contacts push back harder. This matters most at construction, where the env creates
# its blocks 3 cm inside each other and 4.5 cm inside the table. The numbers are the
# measured deviations (tolerances in brackets).
_STACK_HELD = ("object0 is grasped differently: held, lifted and the contact set differ on {}% "
               "of the steps [5%]")
_STANDARD = {
    "init_push_red_n0": "the block rests 0.26 mm higher, so height_offset, the goals and the "
                        "reset observation differ by 2.6e-4 m [1e-6], qvel at reset by "
                        "2.1e-3 [5e-5]",
    "init_pick_red_n2": "the 3 blocks, created inside each other, are pushed apart harder: "
                        "height_offset differs by 1.6e-4 m [1e-6], the initial qpos and "
                        "qvel by 7.6e-3 and 0.13 [1e-6, 5e-5]",
    "init_push_odd_n3": "the 4 blocks, created inside each other, are pushed apart harder: "
                        "height_offset differs by 3.2e-4 m [1e-6], the initial qpos and "
                        "qvel by 0.15 and 1.1 [1e-6, 5e-5]",
    "init_pick_reddest_n4": "the 5 blocks, created inside each other, are pushed apart "
                            "harder: when the initial state is stored the top block is "
                            "still in the air, 25 cm above 2.1's (initial qpos differs by "
                            "0.25, qvel by 1.3), and height_offset by 3.6e-4 m [1e-6]",
    "init_pick_oddgroups_n4": "the same 5-block construction as init_pick_reddest_n4: "
                              "initial qpos differs by 0.25, qvel by 1.3, height_offset by "
                              "3.6e-4 m [1e-6]",
    "step_raw_push": "in states from a scripted push the contact depths differ (min_dist "
                     "by 2.2e-2 [1e-6]), so one physics step changes qacc by 1.2e3 [1e-3], "
                     "qvel by 2.3 [2e-6] and qpos by 2.0e-3 [1e-6]",
    "step_env_push": "one env step from those states changes qpos by 4.0e-2 [1e-5], the "
                     "achieved goal by 3.2e-3 m [1e-5] and the reward by 2.3e-2 [1e-5]",
    "step_raw_pick": "in states from a scripted pick the contact depths differ (min_dist "
                     "by 1.9e-3 [1e-6]), so one physics step changes qacc by 39 [1e-3], "
                     "qvel by 7.7e-2 [2e-6] and qpos by 7.7e-5 [1e-6]",
    "step_env_pick": "one env step from those states changes qpos by 3.8e-3 [1e-5], the "
                     "achieved goal by 1.5e-4 m [1e-5] and the reward by 5.7e-4 [1e-5]",
    "step_raw_pick_random": "with blocks resting on the table the contact depth differs by "
                            "4.4e-4 [1e-6], so one physics step changes qacc by 1.3 [1e-3], "
                            "qvel by 2.7e-3 [2e-6] and qpos by 5.3e-6 [1e-6]",
    "step_env_pick_random": "one env step from those states changes qpos by 5.0e-4 [1e-5] "
                            "and the achieved goal by 2.6e-4 m [1e-5]",
    "rollout_pick_table_press": "pressing the gripper into the table ends with qpos "
                                "2.9e-3 [1e-3], qvel 7.4e-3 [1e-3] and the observation "
                                "1.7e-3 [1e-3] apart",
    "rollout_pick_random": "random actions knock a block elsewhere: final qpos differs by "
                           "0.33 [1e-3], the observation by 3.1e-3 [1e-3]",
    "task_push_red_n1_s1": "the push succeeds at the same step as in 2.1, but the block ends "
                           "13 cm away from 2.1's final position, and the final success "
                           "differs",
    "task_push_odd_n2_s1": "the push succeeds 14 steps from 2.1's [5 steps], and the block "
                           "ends 6.7 cm away from 2.1's final position",
    "task_push_reddest_n4_s1": "a block of the 5-block construction, still moving when the "
                               "initial state was stored, leaves the table, and the scene "
                               "has no floor: the achieved goal ends 13 m below 2.1's",
    "render_push_frontview": "the block rests 0.16 mm higher: the state differs by 1.6e-4 "
                             "in qpos and 6.5e-4 in qvel [1e-4, 5e-5]",
    "render_pick_topview": "the 4 blocks of the construction are pushed apart harder: the "
                           "state differs by 5.0e-4 in qpos and 1.1 in qvel [1e-4, 5e-5]",
    "render_pick_simplified": "the 3 blocks of the construction are pushed apart harder: "
                              "the state differs by 1.6e-4 in qpos and 0.13 in qvel "
                              "[1e-4, 5e-5]",
    # The dev branch's tasks.
    "init_push_multicolor_n3": "the 4 blocks, created inside each other, are pushed apart harder: "
                               "the initial qpos and qvel differ by 0.15 and 1.1 [1e-6, 5e-5]",
    "init_pick_multicolor_n4": "the 5 blocks, created inside each other, are pushed apart harder: "
                               "the initial qpos and qvel differ by 0.25 and 1.3 [1e-6, 5e-5]",
    "init_stack_onto1_n0": "the 2 blocks rest 0.32 mm higher: height_offset differs by 3.2e-4 m "
                           "[1e-6], qpos by 5.1e-4 [1e-6], qvel by 1.7e-3 [5e-5]",
    "init_stack_onto2_n1": "the 4 blocks, created inside each other, are pushed apart harder: "
                           "the initial qpos and qvel differ by 0.15 and 1.1 [1e-6, 5e-5]",
    "init_stack_onto1fixed_n2": "the free blocks, created as a stack, rest 0.37 mm higher: "
                                "height_offset differs by 3.7e-4 m [1e-6], qpos by 9.2e-4 [1e-6], "
                                "qvel by 1.5e-3 [5e-5]",
    "init_stack_onto2fixed_n4": "the free blocks, created as a stack, rest 0.45 mm higher: "
                                "height_offset differs by 4.5e-4 m [1e-6], qpos by 9.3e-4 [1e-6], "
                                "qvel by 6.6e-3 [5e-5]",
    "step_raw_stack": "in states from a scripted stack the contacts differ (one more or fewer, "
                      "min_dist by 1.9e-3 [1e-6]), so one physics step changes qacc by 39 [1e-3], "
                      "qvel by 7.8e-2 [2e-6] and qpos by 7.8e-5 [1e-6]",
    "step_env_stack": "one env step from those states changes qpos by 3.8e-3 [1e-5], the "
                      "observation by 6.4e-3 [1e-5] and the reward by 2.2e-3 [1e-5]",
    "step_raw_stack_fixed": "with object0 above a welded tower the contacts differ (2 more or "
                            "fewer, min_dist by 8.2e-4 [1e-6]): one physics step changes qacc by "
                            "1.3e2 [1e-3], qvel by 0.26 [2e-6] and qpos by 2.6e-4 [1e-6]",
    "step_env_stack_fixed": "one env step from those states changes qpos by 7.6e-3 [1e-5], the "
                            "observation by 1.5e-2 [1e-5] and the reward by 1.6e-2 [1e-5]",
    "rollout_multicolor_push_random": "random actions: final qpos differs by 1.0e-2, qvel by "
                                      "9.9e-3, the observation by 3.8e-3 [1e-3]",
    "rollout_stack_random": "random actions: the observation ends 2.3e-2 apart, qvel 8.4e-3, the "
                            "reward 6.8e-3 [1e-3]",
    "rollout_stack_fixed_random": "random actions tip a block over: final qpos differs by 0.71, "
                                  "the observed block rotation by 1.1, the achieved goal by "
                                  "0.10 m [1e-3]",
    "task_push_multicolor_n2_s1": "the push succeeds 93 steps from 2.1's [5 steps], the final "
                                  "success differs, and the block ends 0.32 m from 2.1's final "
                                  "position [5e-3]",
    "render_multicolor_pick": "the images match; the blocks rest higher: the state differs by "
                              "2.8e-4 in qpos [1e-4], 5.9e-3 in qvel [5e-5], the targets by "
                              "3.2e-4 m [1e-4]",
    "render_stack_frontview": "the images match; the construction is pushed apart harder: the "
                              "state differs by 2.5e-3 in qpos [1e-4], 3.2e-2 in qvel [5e-5]",
    "render_stack_fixed_topview": "the images match; the free blocks rest higher: the state "
                                  "differs by 3.2e-4 in qpos [1e-4], 2.2e-3 in qvel [5e-5]",
    "info_push_red_n0_s2": "the scripted push leaves 2.1's trajectory: success differs on 25% of "
                           "the steps [5%], the block-goal distance by 0.17 m [5e-3]",
    "info_push_multicolor_n1_s1": "the scripted push leaves 2.1's trajectory and pushes the block "
                                  "off the table: the block-goal distance ends 1.2e2 m apart",
    "info_pick_multicolor_n2_s0": "the reward differs by 7.2e-3 [5e-3], the gripper-block "
                                  "distance by 5.7e-3 m [5e-3]",
    "info_pick_red_n1_s1": "the reward differs by 5.7e-3 [5e-3]",
    "info_pick_odd_n2_s3": "success comes a step apart (a step's reward differs by 1 [5e-3]); the "
                           "block speed differs by 0.19 [0.03], the block-goal distance by "
                           "1.3e-2 m [5e-3]",
    "info_stack_onto1_n2": _STACK_HELD.format(13) + ", the reward by 2.2e-2 [5e-3]",
    "info_stack_onto1fixed_n2": _STACK_HELD.format(13) + ", the reward by 0.19, the staged reward "
                                "by 0.10 [5e-3], the ManiSkill reward by 0.13 [0.03]",
    "info_stack_onto2_n2": _STACK_HELD.format(12) + "; success comes at another step (a step's "
                           "reward differs by 0.22 [5e-3]), the tower shifts 1.7e-2 m from 2.1's "
                           "[5e-3]",
    "info_stack_onto2fixed_n2": _STACK_HELD.format(12) + ", the reward by 0.23, the staged reward "
                                "by 0.10 [5e-3], the ManiSkill reward by 0.14 [0.03]",
    "info_stack_onto1fixed_n0_sparse": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_staged": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_shaped": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_liftramp": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_maniskill": _STACK_HELD.format(13) + ", the reward by 1.0e-2 [5e-3]",
    "info_stack_events": "object0 dropped at the corner of the xy tolerance is placed a step "
                         "apart (that step's reward differs by 0.71 [5e-3]); pushing the free "
                         "base shifts it 1.2e-2 m from 2.1's [5e-3]",
    "info_grasp_events": "the push with closed fingers leaves 2.1's trajectory: success flips "
                         "(the reward differs by 0.24 [5e-3]), the block contacts differ on 24% "
                         "of the steps [5%]",
}

# native: plain MuJoCo 4.1. Beyond the box-box contacts of "standard", the weld that
# holds the gripper to its mocap target pulls differently, contact margins add up instead
# of taking the larger one, convex pairs get several contacts, and ctrl / mocap_quat /
# qacc_warmstart keep what the program wrote (2.1 clipped ctrl, normalised mocap_quat and
# copied qacc into the warm start in place).
_INIT_REACH = ("the arm settles under 4.1's weld 1.3e-3 from 2.1's joint angles [1e-6], so "
               "the gripper and the goal start 4.8e-5 m apart [1e-6]")
_INIT_REACH_DEV = ("the arm settles under 4.1's weld 1.3e-3 from 2.1's joint angles [1e-6]; "
                   "the gripper ends 2.2e-4 m from 2.1's [1e-6], and mocap_quat keeps the "
                   "unnormalised value the env writes (0.29 from 2.1's normalised one [1e-6])")
_NATIVE = {
    "init_reach_red_n0": _INIT_REACH,
    "init_reach_red_n2": _INIT_REACH,
    "init_reach_reddest_n3": _INIT_REACH,
    "init_reach_odd_n2": _INIT_REACH,
    "init_reach_oddgroups_n4": _INIT_REACH,
    "init_push_red_n0": "the arm settles 1.3e-3 from 2.1's joint angles and the block rests "
                        "0.26 mm higher: height_offset, goals and observation differ by "
                        "2.6e-4 m [1e-6], qvel at reset by 2.1e-3 [5e-5]",
    "init_push_odd_n3": "the 4 blocks, created inside each other, are pushed apart harder: "
                        "height_offset differs by 3.2e-4 m [1e-6], the initial qpos and qvel "
                        "by 0.15 and 1.1 [1e-6, 5e-5]",
    "init_pick_red_n2": "the 3 blocks, created inside each other, are pushed apart harder: "
                        "height_offset differs by 1.6e-4 m [1e-6], the initial qpos and qvel "
                        "by 7.6e-3 and 0.13 [1e-6, 5e-5]",
    "init_pick_reddest_n4": "the 5 blocks, created inside each other, are pushed apart "
                            "harder: the initial qpos differs by 0.25, qvel by 1.3, "
                            "height_offset by 3.6e-4 m [1e-6]",
    "init_pick_oddgroups_n4": "the same 5-block construction as init_pick_reddest_n4: initial "
                              "qpos differs by 0.25, qvel by 1.3, height_offset by 3.6e-4 m [1e-6]",
    "step_raw_reach": "the weld pulls the gripper differently: one physics step changes qacc "
                      "by 2.5 [1e-3], qvel by 5.2e-3 [2e-6] and qpos by 1.0e-5 [1e-6]",
    "step_raw_push": "in states from a scripted push the contacts differ (other pairs, up to "
                     "2 more or fewer), so one physics step changes qacc by 1.2e3 [1e-3], qvel "
                     "by 2.3 [2e-6] and qpos by 2.0e-3 [1e-6]",
    "step_raw_pick": "in states from a scripted pick the contacts differ (min_dist by 1.9e-3 "
                     "[1e-6], one more or fewer), so one physics step changes qacc by 39 "
                     "[1e-3], qvel by 7.7e-2 [2e-6] and qpos by 7.7e-5 [1e-6]",
    "step_raw_pick_random": "blocks resting on the table report their full depth (min_dist "
                            "differs by 4.4e-4 [1e-6]): one physics step changes qacc by 23 "
                            "[1e-3], qvel by 4.3e-2 [2e-6] and qpos by 8.6e-5 [1e-6]",
    "step_env_reach": "one env step changes qpos by 2.4e-2 [1e-5], the gripper position by "
                      "6.1e-4 m [1e-5] and the reward by 1.0e-3 [1e-5]",
    "step_env_push": "one env step from scripted-push states changes qpos by 5.4e-2 [1e-5], "
                     "the achieved goal by 5.5e-3 m [1e-5] and the reward by 2.5e-2 [1e-5]",
    "step_env_pick": "one env step from scripted-pick states changes qpos by 1.4e-2 [1e-5], "
                     "the achieved goal by 5.3e-4 m [1e-5] and the reward by 4.8e-3 [1e-5]",
    "step_env_pick_random": "one env step from random states changes qpos by 3.6e-2 [1e-5] "
                            "and the achieved goal by 2.6e-4 m [1e-5]",
    "rollout_reach_axes": "the gripper follows its mocap target differently along each axis "
                          "and ends 1.5e-2 m from 2.1's [1e-3] (qpos 8.5e-2 [1e-3])",
    "rollout_reach_out_of_range": "out-of-range actions: the gripper ends 6.5e-3 m from "
                                  "2.1's [1e-3] (qvel 0.58 [1e-3]); ctrl reads back unclipped",
    "rollout_pick_zero": "with zero actions the arm sags differently under its weld: qpos "
                         "ends 3.6e-3 [1e-3] from 2.1's",
    "rollout_pick_gripper": "the fingers close with ctrl unclipped in the state (0.16 "
                            "[1e-3]); qpos ends 3.7e-3 [1e-3] apart",
    "rollout_pick_table_press": "pressing the gripper into the table ends with qpos 3.1e-2, "
                                "qvel 0.22 and the observation 6.5e-3 [1e-3] apart",
    "rollout_pick_random": "random actions knock a block elsewhere: final qpos differs by "
                           "0.70 [1e-3], the observation by 6.2e-2 [1e-3]",
    "rollout_push_random": "random actions: final qpos differs by 5.6e-2 [1e-3], the "
                           "observation by 8.6e-3 [1e-3]",
    "task_pick_red_n1_s1": "the scripted pick succeeds at step 43 instead of 55 [5 steps] "
                           "and ends as in 2.1",
    "task_push_odd_n2_s1": "the push succeeds at step 97 instead of 13 [5 steps]; the block "
                           "ends 3.6e-2 m from 2.1's final position",
    "task_push_red_n1_s1": "the push never succeeds (2.1: at step 35): the block ends 6.0e-2 m "
                           "from 2.1's final position",
    "task_push_red_n1_s5": "the push succeeds at step 36 instead of 51 [5 steps] and still "
                           "holds at the end, as in 2.1; the block ends 5.1e-2 m from 2.1's "
                           "final position",
    "task_push_reddest_n4_s1": "a block of the 5-block construction, still moving when the "
                               "initial state was stored, leaves the table, and the scene has "
                               "no floor: the achieved goal ends 22 m below 2.1's",
    "render_reach_frontview": "the images match; the arm settles differently under 4.1's "
                              "weld, so the state differs by 1.4e-2 in qpos [1e-4]",
    "render_reach_topview": "the images match; the arm settles 1.3e-3 from 2.1's joint "
                            "angles [1e-4]",
    "render_push_frontview": "the images match; the state differs by 3.9e-2 in qpos [1e-4]",
    "render_pick_topview": "the images match; the construction is pushed apart harder: qvel "
                           "differs by 1.1 [5e-5]",
    "render_pick_simplified": "the images match; the construction is pushed apart harder: "
                              "qvel differs by 0.13 [5e-5]",
    "render_dataset_episode": "the episode drifts from 2.1's, so its last frame differs by "
                              "4.0/255 on average [3/255]",
    # The dev branch's tasks.
    "init_reach_multicolor_n2": _INIT_REACH_DEV,
    "init_push_multicolor_n3": "the arm settles differently and the 4 blocks, created inside each "
                               "other, are pushed apart harder: the initial qpos and qvel differ "
                               "by 0.15 and 1.1 [1e-6, 5e-5]",
    "init_pick_multicolor_n4": "the arm settles differently and the 5 blocks, created inside each "
                               "other, are pushed apart harder: the initial qpos and qvel differ "
                               "by 0.25 and 1.3 [1e-6, 5e-5]",
    "init_stack_onto1_n0": "the arm settles 1.3e-3 from 2.1's joint angles and the 2 blocks rest "
                           "0.32 mm higher: height_offset differs by 3.2e-4 m [1e-6], qvel by "
                           "1.7e-3 [5e-5]",
    "init_stack_onto2_n1": "the arm settles differently and the 4 blocks, created inside each "
                           "other, are pushed apart harder: the initial qpos and qvel differ by "
                           "0.15 and 1.1 [1e-6, 5e-5]",
    "init_stack_onto1fixed_n2": "the arm settles 1.3e-3 from 2.1's joint angles and the free "
                                "blocks, created as a stack, rest 0.37 mm higher: height_offset "
                                "differs by 3.7e-4 m [1e-6], qvel by 1.5e-3 [5e-5]",
    "init_stack_onto2fixed_n4": "the arm settles 1.3e-3 from 2.1's joint angles and the free "
                                "blocks, created as a stack, rest 0.45 mm higher: height_offset "
                                "differs by 4.5e-4 m [1e-6], qvel by 6.6e-3 [5e-5]",
    "step_raw_stack": "in states from a scripted stack the contacts differ (other pairs, up to 8 "
                      "more or fewer), so one physics step changes qacc by 1.8e2 [1e-3], qvel by "
                      "0.35 [2e-6] and qpos by 3.5e-4 [1e-6]",
    "step_env_stack": "one env step from those states changes qpos by 5.5e-2 [1e-5], the "
                      "observation by 1.7e-2 [1e-5] and the reward by 4.0e-2 [1e-5]",
    "step_raw_stack_fixed": "with object0 above a welded tower the contacts differ (2 more or "
                            "fewer): one physics step changes qacc by 3.5e2 [1e-3], qvel by 0.68 "
                            "[2e-6] and qpos by 1.4e-3 [1e-6]",
    "step_env_stack_fixed": "one env step from those states changes qpos by 9.7e-2 [1e-5], the "
                            "observation by 2.7e-2 [1e-5] and the reward by 1.7e-2 [1e-5]",
    "rollout_shape_reach_axes": "the gripper follows its mocap target differently along each axis "
                                "and ends 1.5e-2 m from 2.1's [1e-3] (qpos 8.5e-2 [1e-3])",
    "rollout_multicolor_push_random": "random actions: final qpos differs by 4.8e-2, qvel by "
                                      "7.7e-2, the observation by 7.3e-3 [1e-3]",
    "rollout_stack_random": "random actions: final qpos differs by 0.18, the observation by "
                            "2.0e-2, the reward by 7.6e-3 [1e-3]",
    "rollout_stack_fixed_random": "random actions: final qpos differs by 5.0e-2, the observed "
                                  "block rotation by 0.46, the achieved goal by 4.2e-2 m [1e-3]",
    "task_push_multicolor_n2_s1": "the push succeeds 84 steps from 2.1's [5 steps] and the block "
                                  "is pushed off the table: the achieved goal ends 49 m from "
                                  "2.1's [5e-3]",
    "render_multicolor_pick": "the images match; the construction is pushed apart harder: the "
                              "state differs by 1.5e-2 in qpos [1e-4], 0.83 in qvel [5e-5]",
    "render_stack_frontview": "the images match; the construction is pushed apart harder: the "
                              "state differs by 1.5e-2 in qpos [1e-4], 0.83 in qvel [5e-5]",
    "render_stack_fixed_topview": "the images match; the arm settles differently and the free "
                                  "blocks rest higher: the state differs by 1.3e-3 in qpos "
                                  "[1e-4], 2.2e-3 in qvel [5e-5]",
    "info_push_red_n0_s2": "the scripted push leaves 2.1's trajectory: success differs on 22% of "
                           "the steps [5%], the block-goal distance by 0.11 m [5e-3]",
    "info_push_multicolor_n1_s1": "the scripted push leaves 2.1's trajectory: success differs on "
                                  "14% of the steps [5%], the reward by 0.62 [5e-3]",
    "info_pick_multicolor_n2_s0": "the reward differs by 6.2e-3 [5e-3], the gripper-block "
                                  "distance by 5.7e-3 m [5e-3]",
    "info_pick_red_n1_s1": "the scripted pick lifts the block at other steps: the lift differs by 0.32 m, the reward by 0.76 [5e-3]",
    "info_pick_odd_n2_s3": "success comes a step apart (a step's reward differs by 1 [5e-3]); the "
                           "block speed differs by 8.4e-2 [0.03], the block contacts on 7% of the "
                           "steps [5%]",
    "info_stack_onto1_n2": _STACK_HELD.format(13) + ", the reward by 2.6e-2 [5e-3]",
    "info_stack_onto1fixed_n2": _STACK_HELD.format(13) + ", the reward by 0.19, the staged reward "
                                "by 0.10 [5e-3], the ManiSkill reward by 0.13 [0.03]",
    "info_stack_onto2_n2": _STACK_HELD.format(13) + ", the reward by 0.22 [5e-3]; the tower "
                           "shifts 1.4e-2 m from 2.1's [5e-3]",
    "info_stack_onto2fixed_n2": _STACK_HELD.format(13) + ", the reward by 0.23, the staged reward "
                                "by 0.10 [5e-3], the ManiSkill reward by 0.14 [0.03]",
    "info_stack_onto1fixed_n0_sparse": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_staged": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_shaped": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_liftramp": _STACK_HELD.format(13),
    "info_stack_onto1fixed_n0_maniskill": _STACK_HELD.format(13) + ", the reward by 7.9e-3 [5e-3]",
    "info_stack_events": "object0 dropped at the corner of the xy tolerance is placed a step "
                         "apart (that step's reward differs by 0.71 [5e-3]); pushing the welded "
                         "tower's top block, the grasp is 3.7e-2 m off-centre from 2.1's [5e-3]",
    "info_grasp_events": "the push with closed fingers leaves 2.1's trajectory: success flips "
                         "(the reward differs by 0.44 [5e-3]), the block contacts differ on 24% "
                         "of the steps [5%]",
}

MODE_DIFFERENCES = {"standard": _STANDARD, "native": _NATIVE}
_MODE_REASONS = {"standard": "2.1's box-box contacts are not emulated: ",
                 "native": "plain MuJoCo 4.1, no 2.1 emulation: "}

# Probes whose scenes the port changed on purpose: MulticolorShape has 7 shapes, 2.1 has 5, so the same seed draws
# other objects. The port does not compare them with 2.1 but, in every mode, with its own output (test_pinned.py), and
# the scenes with the branch they come from (test_prism_reference.py). The scripted MulticolorShape tasks
# (task_reach_shape_*, rollout_shape_reach_axes) do not depend on the shapes and stay compared with 2.1.
PORT_ONLY = frozenset({
    "init_reach_shape_n0", "init_reach_shape_n4", "init_reach_shape_train_n1", "init_reach_shape_val_n4",
    "model_reach_shape_n2", "render_shape_frontview", "render_shape_topview", "info_reach_shape_n4_s1"})
# Probes with some such scenes: the port compares the rest with 2.1 and pins the whole output.
PARTLY_PORT_ONLY = frozenset({"api_text_episodes", "api_unstable_step", "api_language_env"})

# Keys of ``info`` that 2.1 has not; the probes leave them out (test_shape_tasks.py checks them).
PORT_INFO_KEYS = frozenset({
    "same_color_distractors", "same_shape_distractors",
    # Reach only
    "object_colors", "object_shapes", "nearest_object", "nearest_kind", "nearest_dist", "selected_object",
    "selected_kind", "num_objects_visited"})

# All of these are pinned to the port's own output in each mode (tests/golden/port_<mode>,
# recorded by ``FBC_PHYSICS=<mode> record_goldens.py --pin``). Images may differ as much as
# the renderer differs between runs (probes_render.compare_render_pinned).
PINNED = Policy(Tol(atol=1e-6, rtol=1e-6))

# Pins of long contact runs that MuJoCo itself computes differently on another machine: its last digits
# differ after 20 to 200 steps, and the contacts amplify that (measured: 2.0e-3 in the block speed, 1.3e-4
# elsewhere). They have the limits their probes have against 2.1.
DRIFTING = PORT_POLICIES["info"]
DRIFTING_PINS = {"native": {"info_pick_odd_n2_s3", "render_dataset_episode"}}


def mode_differences():
    """Probes that differ from 2.1 in the physics mode of this run, with the reason."""
    return MODE_DIFFERENCES.get(backend.PHYSICS, {})


def pinned():
    """Probes pinned to the port's own output in the physics mode of this run."""
    return PORT_ONLY | PARTLY_PORT_ONLY | set(mode_differences())


def known_difference(name):
    """Why probe ``name`` is expected to differ from 2.1 in this run, or None."""
    if backend.IS_REFERENCE:
        return None
    differences = mode_differences()
    if name in differences:   # a mode's own explanation comes first
        return _MODE_REASONS[backend.PHYSICS] + differences[name]
    return KNOWN_PORT_DIFFERENCES.get(name)


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
