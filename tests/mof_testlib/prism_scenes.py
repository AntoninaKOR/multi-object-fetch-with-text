"""What the original code (branch ``heart-shape``, see record_prism_reference.py) registers and draws for the
MulticolorShape tasks.

``tests/record_prism_reference.py`` stores it under that branch, ``test_prism_reference.py`` compares it with the
code under test. Both branches keep mujoco-py's ``env.sim`` interface, so the same functions read both. Imports
neither ``fbc`` nor the rest of the test library, which that branch does without.
"""
import json

import gym
import numpy as np

SEEDS = range(5)
STEPS = 10  # Steps with the same random actions after each reset.
# (difficulty level, distractors, reward type and split) of the recorded scenes, for Reach and for Push.
_CASES = [("", n, "Dense") for n in range(5)] + [
    ("", 1, "Dense_Train"), ("", 4, "Dense_Train"), ("", 1, "Dense_Val"), ("", 4, "Sparse_Val"),
    ("C0S0", 0, "Dense"), ("C1S0", 1, "Dense"), ("C0S1", 2, "Dense"), ("C1S1", 3, "Dense"), ("C1S2", 3, "Sparse"),
    ("C0S0", 4, "Dense"), ("C4S0", 4, "Dense"), ("C0S4", 4, "Dense"), ("C2S2", 4, "Sparse_Train"),
    ("C3S1", 4, "Dense_Train"), ("C0S4", 4, "Dense_Val")]
SCENE_IDS = [f"{environment}MulticolorShape{level}_{n}Distractors_{suffix}-v1"
             for environment in ("Reach", "Push") for level, n, suffix in _CASES]


def registry():
    """Every registered env of the package: entry point, episode length, keyword arguments that are not None."""
    specs = sorted((s for s in gym.envs.registry.all() if str(s.entry_point).startswith("multi_object_fetch")),
                   key=lambda s: s.id)
    return {
        "ids": np.array([s.id for s in specs]),
        "entry_points": np.array([s.entry_point for s in specs]),
        "max_episode_steps": np.array([s.max_episode_steps for s in specs]),
        "kwargs": np.array([json.dumps({k: v for k, v in s._kwargs.items() if v is not None}, sort_keys=True)
                            for s in specs]),
    }


def _shown_geom(model, name, shapes):
    """(shape, geom id) of the visible geom "<name>:<shape>", or None."""
    shown = [(s, model.geom_name2id(f"{name}:{s}")) for s in shapes if f"{name}:{s}" in model.geom_names]
    shown = [(s, g) for s, g in shown if model.geom_rgba[g][3] == 1]
    assert len(shown) <= 1, shown
    return shown[0] if shown else None


def _objects(env, shapes):
    """Every object, target first: shape, colour, and pose, for blocks also their mass properties."""
    model, data = env.sim.model, env.sim.data
    rows = []
    if hasattr(env, "num_blocks"):
        for name in (f"object{i}" for i in range(env.num_blocks)):
            shape, geom = _shown_geom(model, name, shapes)
            body = model.body_name2id(name)
            rows.append({"shape": shape, "rgb": model.geom_rgba[geom][:3], "pos": data.get_body_xpos(name),
                         "rot": data.get_body_xmat(name), "mass": model.body_mass[body],
                         "inertia": model.body_inertia[body], "center_of_mass": model.body_ipos[body]})
    else:
        for name in ["target0"] + [f"distractor{i}" for i in range(env.num_distractors)]:
            site = model.site_name2id(name)
            mesh = _shown_geom(model, name, shapes)
            if mesh:
                shape, rgb, rot = mesh[0], model.geom_rgba[mesh[1]][:3], data.get_body_xmat(f"{name}:shapes")
            else:
                shape = shapes[env.shape_geoms.index(int(model.site_type[site]))]
                rgb, rot = model.site_rgba[site][:3], data.site_xmat[site].reshape(3, 3)
            rows.append({"shape": shape, "rgb": rgb, "pos": data.site_xpos[site], "rot": rot})
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def scenes(env_id):
    """The scene after a reset from each seed (one env, so every reset but the first follows an episode), and after
    STEPS random actions."""
    from multi_object_fetch.language.instructions import MULTISHAPE_NAMES
    env = gym.make(env_id).unwrapped
    out = {}
    for seed in SEEDS:
        env.seed(seed)
        env.reset()
        scene = {"instruction": np.array(env.instruction), "target_color": np.array(env.target_color),
                 "target_shape": np.array(env.target_shape), "goal": np.array(env.goal),
                 "gripper": np.array(env.sim.data.get_site_xpos("robot0:grip")),
                 "objects": _objects(env, MULTISHAPE_NAMES)}
        rng = np.random.RandomState(seed)
        for _ in range(STEPS):
            _, reward, _, _ = env.step(rng.uniform(-1, 1, size=4))
        moved = _objects(env, MULTISHAPE_NAMES)
        scene["later"] = {"reward": np.array(float(reward)), "pos": moved["pos"], "rot": moved["rot"],
                          "gripper": np.array(env.sim.data.get_site_xpos("robot0:grip"))}
        scene["rng_next"] = np.array(env.np_random.randint(2 ** 31, size=3))
        out[f"seed{seed}"] = scene
    return out
