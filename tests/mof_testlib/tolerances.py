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
    "pure": Policy(EXACT),
    # Mesh processing (float32 vertices) moves mesh-derived sizes by up to 1.9e-7, and
    # the model's bounding statistics with them.
    "model": Policy(Tol(atol=1e-9, rtol=1e-9), overrides=(
        ("mesh_geom_size", Tol(atol=5e-7)), ("vis/stat/*", Tol(atol=2e-8, rtol=1e-9)))),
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
}

# Text substitutions the port makes in the generated MJCF, applied to the 2.1 golden
# before the exact comparison. MuJoCo 2.1's XML parser accepted "<-- ... -->" (no "!");
# MuJoCo 4.1's rejects it.
XML_PORT_FIXES = (
    ("<-- Add additional cameras -->", "<!-- Add additional cameras -->"),
)

# Probes whose 2.1 outcome the port does not reproduce, with the reason. Their tests
# are expected to fail on the port (strict: an unexpected pass fails too).
KNOWN_PORT_DIFFERENCES = {
    "task_push_red_n1_s5": "the push succeeds at step 51 as in 2.1, but the block then ends "
                           "10 cm away from 2.1's final position and the final success "
                           "differs: this run is ill-conditioned, since under mujoco-py 2.1 "
                           "itself moving the block by 1e-7 m at reset flips the final "
                           "success the same way",
}

# Further differences per physics mode (FBC_PHYSICS); "exact" has none.
#
# standard: MuJoCo 2.1's box-box collider reported half the depth of face-to-face
# contacts, so blocks sank twice as deep into the table and into each other. With MuJoCo
# 4.1's collider they rest at the correct depth, a few tenths of a millimetre higher, and
# contacts push back harder. This matters most at construction, where the env creates
# its blocks 3 cm inside each other and 4.5 cm inside the table. The numbers are the
# measured deviations (tolerances in brackets).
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
}

MODE_DIFFERENCES = {"standard": _STANDARD}
_MODE_REASONS = {"standard": "2.1's box-box contacts are not emulated: "}

# The same probes, pinned to the port's own output in that mode (tests/golden/port_<mode>,
# recorded by ``FBC_PHYSICS=<mode> record_goldens.py --pin``).
PINNED = Policy(Tol(atol=1e-6, rtol=1e-6))


def mode_differences():
    """Probes that differ from 2.1 in the physics mode of this run, with the reason."""
    return MODE_DIFFERENCES.get(backend.PHYSICS, {})


def known_difference(name):
    """Why probe ``name`` is expected to differ from 2.1 in this run, or None."""
    if backend.IS_REFERENCE:
        return None
    if name in KNOWN_PORT_DIFFERENCES:
        return KNOWN_PORT_DIFFERENCES[name]
    if name in mode_differences():
        return _MODE_REASONS[backend.PHYSICS] + mode_differences()[name]
    return None


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
