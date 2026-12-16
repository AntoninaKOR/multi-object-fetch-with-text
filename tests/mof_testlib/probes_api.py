"""Probes for API behaviour that users of the package rely on.

Keys under ``phys/`` hold simulation-derived numbers and get a physics tolerance on the
port; everything else must match exactly.
"""
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

from mof_testlib import backend, bootstrap, probes_render, scenarios
from mof_testlib.registry import register

CATEGORY = "api"


def _outcome(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return np.array(type(exc).__name__)
    return np.array("ok")


def _files(root):
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def asset_cache():
    """Envs copy the fetch-block-construction assets to the cache once and write their
    generated XML there only for the time it takes to load it."""
    source = _files(bootstrap.FBC_DIR / "envs" / "robotics" / "assets")
    out = {}
    for i, (environment, task, n) in enumerate((("Reach", "Red", 1), ("Pick", "Odd", 2), ("Push", "Red", 0))):
        scenarios.make(environment, task, n)
        copies = sorted(p.parent.parent for p in bootstrap.CACHE_DIR.rglob("fetch/shared.xml"))
        cached = _files(copies[0]) if copies else set()
        out[f"after_env{i}"] = {
            "asset_copies": np.array(len(copies)),
            "files_not_in_source": np.array(sorted(cached - source)),
            "source_files_not_cached": np.array(sorted(source - cached)),
        }
    return out


def pickling():
    """EzPickle: unpickling builds a new env from the constructor arguments."""
    env = scenarios.make_unwrapped("Pick", "Reddest", 2)
    obs0 = scenarios.reset(env, 7)
    clone = pickle.loads(pickle.dumps(env))
    obs1 = scenarios.reset(clone, 7)
    return {
        "type": np.array(type(clone).__name__),
        "same_obs": np.array(all(np.array_equal(obs0[k], obs1[k]) for k in obs0)),
        "same_rgba": np.array(np.array_equal(backend.model_field(env.sim, "geom_rgba"),
                                             backend.model_field(clone.sim, "geom_rgba"))),
        "args": np.array(repr(clone._ezpickle_args[1:])),
        "phys": {"obs": np.array(obs1["observation"])},
    }


def time_limit():
    out = {}
    for environment in scenarios.ENVIRONMENTS:
        env = scenarios.make(environment, "Red", 1)
        env.seed(0)
        env.reset()
        steps, done = 0, False
        while not done:
            _, _, done, info = env.step(np.zeros(4))
            steps += 1
        out[environment] = {"steps": np.array(steps),
                            "truncated": np.array(bool(info.get("TimeLimit.truncated", False))),
                            "info_keys": np.array(sorted(info))}
    return out


def _make(environment, task, num_distractors, /, **overrides):
    """gym.make with constructor arguments that override the registered ones."""
    import gym
    return gym.make(scenarios.env_id(environment, task, num_distractors), **overrides)


def error_paths():
    out = {}
    env = _make("Reach", "Red", 1, task="Blue").unwrapped
    out["reach_bad_task_reset"] = _outcome(env.reset)
    out["pick_bad_task_reset"] = _outcome(lambda: _make("Pick", "Red", 1, task="Blue").reset())
    for obs_type in ("dictimage", "np", "nonsense"):
        out[f"obs_type_{obs_type}"] = _outcome(lambda t=obs_type: _make("Reach", "Red", 1, obs_type=t))
    out["reach_5_distractors"] = _outcome(lambda: _make("Reach", "Red", 1, num_distractors=5))
    out["pick_6_distractors_reset"] = _outcome(lambda: _make("Pick", "Red", 1, num_distractors=6).reset())
    out["bad_viewpoint_render"] = _outcome(
        lambda: _make("Reach", "Red", 1, viewpoint="nocam").render(mode="rgb_array", size=(8, 8)))
    return out


def rng_consumption():
    """What the env's RNG yields after a reset: pins the order and number of draws."""
    out = {}
    for environment, task, n in (("Reach", "OddGroups", 4), ("Push", "Reddest", 3), ("Pick", "Odd", 2)):
        env = scenarios.make_unwrapped(environment, task, n)
        scenarios.reset(env, 11)
        out[f"{environment}_{task}"] = np.array(env.np_random.randint(2 ** 31, size=3))
    return out


def _load_generate_module():
    path = bootstrap.PACKAGE_ROOT / "datasets" / "generate.py"
    spec = importlib.util.spec_from_file_location("mof_datasets_generate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_episode():
    """datasets/generate.py save_episode with a seeded action space."""
    from PIL import Image
    generate = _load_generate_module()
    env = scenarios.make("Pick", "Red", 1)
    env.seed(0)
    env.action_space.seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "episode")
        generate.save_episode(path, env, width=24, height=20, action_repeat=2)
        files = sorted(os.listdir(path))
        pngs = sorted((f for f in files if f.endswith(".png")), key=lambda f: int(f[:-4]))
        frames = np.stack([np.array(Image.open(os.path.join(path, f))) for f in pngs])
        actions = np.load(os.path.join(path, "actions.npy"))
        rewards = np.load(os.path.join(path, "rewards.npy"))
    return {
        "files": np.array([f for f in files if not f.endswith(".png")]),
        "num_frames": np.array(len(pngs)),
        "actions": actions,
        "phys": {"rewards": rewards},
        "rgb_frames_first": frames[:4],
        "rgb_frames_last": frames[-4:],
    }


def dataset_cli():
    """datasets/generate.py as a program, with tiny counts (its actions are unseeded)."""
    script = bootstrap.PACKAGE_ROOT / "datasets" / "generate.py"
    with tempfile.TemporaryDirectory() as tmp:
        dataset = os.path.join(tmp, "ds")
        proc = subprocess.run(
            [sys.executable, str(script), "--environment", "Reach", "--task", "OddGroups", "--num_train", "2",
             "--num_val", "1", "--num_test", "0", "--width", "8", "--height", "6", "--dataset_dir", dataset],
            cwd=tmp, env=bootstrap.subprocess_env(), capture_output=True, text=True, timeout=600)
        tree = {}
        if os.path.isdir(dataset):
            for root, _, files in os.walk(dataset):
                rel = os.path.relpath(root, dataset)
                tree[rel] = {"png": sum(f.endswith(".png") for f in files),
                             "npy": sorted(f for f in files if f.endswith(".npy"))}
        shapes = {}
        for rel, entry in tree.items():
            if entry["npy"]:
                shapes[rel] = list(np.load(os.path.join(dataset, rel, "actions.npy")).shape)
    return {
        "returncode": np.array(proc.returncode),
        "stderr_tail": np.array(proc.stderr.strip().splitlines()[-1] if proc.returncode else ""),
        "tree": np.array(json.dumps(tree, sort_keys=True)),
        "action_shapes": np.array(json.dumps(shapes, sort_keys=True)),
    }


register("api_asset_cache", CATEGORY, asset_cache)
register("api_pickling", CATEGORY, pickling)
register("api_time_limit", CATEGORY, time_limit)
register("api_error_paths", CATEGORY, error_paths)
register("api_rng_consumption", CATEGORY, rng_consumption)
register("api_dataset_cli", CATEGORY, dataset_cli)
register("render_dataset_episode", "render", dataset_episode, compare=probes_render.compare_render)
