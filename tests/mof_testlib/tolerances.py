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

PORT_POLICIES = {
    "pure": Policy(EXACT),
    "model": Policy(Tol(atol=1e-9, rtol=1e-9)),
    "kinematics": Policy(Tol(atol=1e-9, rtol=1e-7)),
    "init": Policy(Tol(atol=1e-6), overrides=_EXACT_KEYS),
    "step": Policy(Tol(atol=1e-6)),
    "env_step": Policy(Tol(atol=1e-5)),
    "rollout": Policy(Tol(atol=1e-3)),
    "rollout_contact": Policy(Tol(atol=1e-3)),
    "task": Policy(Tol(atol=5e-3)),  # compare_task applies its own outcome tolerances
    # compare_render applies its own image tolerances; these are for the other keys
    "render": Policy(Tol(atol=1e-4), overrides=(
        ("*skybox", EXACT), ("*table_rgba", EXACT), ("actions", EXACT), ("files", EXACT),
        ("num_frames", EXACT), ("*_equal", EXACT), ("*_differs_from_*", EXACT),
        ("phys/*", Tol(atol=1e-3)))),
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
KNOWN_PORT_DIFFERENCES = {}

# Further differences while mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH is off (the
# default; FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1 turns it on).
BOXBOX_DEPTH_DIFFERENCES = {}

# The same probes, pinned to the port's own output with the emulation off
# (tests/golden/port_boxbox_off, recorded by ``record_goldens.py --pin-boxbox-off``).
BOXBOX_OFF_PINNED = Policy(Tol(atol=1e-6, rtol=1e-6))


def known_difference(name):
    """Why probe ``name`` is expected to differ from 2.1 in this run, or None."""
    if backend.IS_REFERENCE:
        return None
    if name in KNOWN_PORT_DIFFERENCES:
        return KNOWN_PORT_DIFFERENCES[name]
    if name in BOXBOX_DEPTH_DIFFERENCES and not backend.boxbox_depth_emulated():
        return "2.1's half-depth box contacts are not emulated: " + BOXBOX_DEPTH_DIFFERENCES[name]
    return None


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
