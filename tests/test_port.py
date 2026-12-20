"""Port only: what the MuJoCo 4.1 port adds beyond parity with mujoco-py 2.1."""
import os
import pickle
import re
import shutil
import subprocess
import sys
import zipfile

import gym
import numpy as np

import pytest

from mof_testlib import backend, bootstrap, scenarios

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 port")

if not backend.IS_REFERENCE:
    from fbc.envs.robotics import mujoco_compat
    from multi_object_fetch import env as mof_env


def _object_state(env):
    sim = env.unwrapped.sim
    names = [f"{o}:joint" for o in env.unwrapped.object_names]
    return (np.array([sim.data.get_joint_qpos(n) for n in names]),
            np.array([sim.data.get_joint_qvel(n) for n in names]))


@pytest.mark.parametrize("environment", ["Push", "Pick"])
def test_blocks_start_at_rest_by_default(environment):
    """With four distractors the stored state's blocks move at up to 1.4 m/s; by default a
    reset stops them and leaves everything else as the 2.1 behaviour (the option off) has it."""
    states = {}
    for option in (None, False):
        kwargs = {} if option is None else {"zero_object_velocities": option}
        env = gym.make(scenarios.env_id(environment, "Red", 4), **kwargs)
        obs = scenarios.reset(env, 3)
        states[option] = (*_object_state(env), obs)
        env.close()
    (qpos, qvel, obs), (qpos_kept, qvel_kept, obs_kept) = states[None], states[False]
    assert np.abs(qvel_kept).max() > 0.1
    np.testing.assert_array_equal(qvel, 0)
    np.testing.assert_array_equal(qpos, qpos_kept)
    np.testing.assert_array_equal(obs["desired_goal"], obs_kept["desired_goal"])


@pytest.mark.parametrize("environment, task", [("Push", "Red"), ("Pick", "Multicolor"), ("Stack", "Onto2")])
def test_blocks_are_at_rest_after_an_unstable_step(environment, task, monkeypatch):
    """A step that raises MujocoException restores the stored state; by default its blocks stop too."""
    from fbc.envs.robotics import fetch_env

    def explode(self, action):
        raise backend.MujocoException("forced instability")

    env = gym.make(scenarios.env_id(environment, task, 2))
    scenarios.reset(env, 3)
    env.step(np.array([0.5, -0.5, 0.2, 1.0]))
    monkeypatch.setattr(fetch_env.FetchEnv, "step", explode)
    obs, reward, done, info = env.step(np.zeros(4))
    assert info["unstable"] and done
    sim = env.unwrapped.sim
    free = [f"{o}:joint" for o in env.unwrapped.object_names if f"{o}:joint" in sim.model.joint_names]
    np.testing.assert_array_equal([sim.data.get_joint_qvel(n) for n in free], 0)
    env.close()


def test_resting_blocks_move_less_in_the_first_step():
    moved = {}
    for option in (True, False):
        env = gym.make(scenarios.env_id("Push", "Red", 4), zero_object_velocities=option)
        scenarios.reset(env, 3)
        before = _object_state(env)[0][:, :3]
        env.step(np.zeros(4))
        moved[option] = np.linalg.norm(_object_state(env)[0][:, :3] - before, axis=1).max()
        env.close()
    assert moved[True] < 1e-3 < moved[False]


def test_the_option_survives_pickling():
    env = scenarios.make_unwrapped("Pick", "Red", 1, zero_object_velocities=False)
    assert pickle.loads(pickle.dumps(env)).zero_object_velocities is False
    assert pickle.loads(pickle.dumps(scenarios.make_unwrapped("Pick", "Red", 1, zero_object_velocities=True))
                        ).zero_object_velocities is True


def test_no_mujoco_py_import_is_left():
    sources = [p for d in ("multi_object_fetch", "datasets", "examples")
               for p in (bootstrap.PACKAGE_ROOT / d).rglob("*.py")]
    assert sources
    pattern = re.compile(r"^\s*(from|import)\s+mujoco_py\b", re.M)
    assert [str(p) for p in sources if pattern.search(p.read_text())] == []


def test_asset_fingerprint_follows_contents_not_transient_files(tmp_path):
    fingerprint = mof_env._assets_fingerprint.__wrapped__
    (tmp_path / "fetch").mkdir()
    (tmp_path / "fetch" / "shared.xml").write_text("<mujoco/>")
    before = fingerprint(tmp_path)
    # fbc's envs write tmp*.xml into its assets while loading
    (tmp_path / "fetch" / "tmpk2j4h1.xml").write_text("<mujoco/>")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert fingerprint(tmp_path) == before
    (tmp_path / "fetch" / "shared.xml").write_text("<mujoco><option/></mujoco>")
    assert fingerprint(tmp_path) != before


def test_assets_are_copied_once_into_a_fingerprinted_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    first = mof_env.prepare_fetch_assets()
    assert first.parent == tmp_path / ".cache" / "multi_object_fetch"
    assert (first / "fetch" / "shared.xml").is_file()
    (first / "marker").write_text("")
    assert mof_env.prepare_fetch_assets() == first
    assert (first / "marker").exists()
    assert [p.name for p in first.parent.iterdir()] == [first.name]  # no partial copy left behind


def _fake_assets(tmp_path, monkeypatch):
    """A fake fbc assets tree, with the transient files its envs make."""
    package = tmp_path / "package"
    (package / "assets" / "fetch").mkdir(parents=True)
    (package / "assets" / "fetch" / "shared.xml").write_text("<mujoco/>")
    (package / "assets" / "fetch" / "tmpk2j4h1.xml").write_text("<mujoco/>")
    (package / "assets" / "__pycache__").mkdir()
    monkeypatch.setattr(mof_env, "files", lambda _: package)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    mof_env._assets_fingerprint.cache_clear()


def test_a_file_deleted_during_the_copy_is_skipped(tmp_path, monkeypatch):
    _fake_assets(tmp_path, monkeypatch)
    copy2 = shutil.copy2

    def vanishing(src, dst, **kwargs):   # the env that wrote tmp*.xml deletes it now
        if os.path.basename(src).startswith("tmp"):
            raise FileNotFoundError(src)
        return copy2(src, dst, **kwargs)
    monkeypatch.setattr(mof_env.shutil, "copy2", vanishing)
    copy = mof_env.prepare_fetch_assets()
    assert sorted(p.name for p in copy.rglob("*")) == ["__pycache__", "fetch", "shared.xml"]


def test_a_failed_copy_leaves_no_partial_directory(tmp_path, monkeypatch):
    _fake_assets(tmp_path, monkeypatch)

    def failing_copytree(src, dst, **kwargs):
        raise shutil.Error("a file vanished")
    monkeypatch.setattr(mof_env.shutil, "copytree", failing_copytree)
    with pytest.raises(shutil.Error):
        mof_env.prepare_fetch_assets()
    assert list((tmp_path / "home" / ".cache" / "multi_object_fetch").iterdir()) == []


def test_a_stale_cache_in_the_old_layout_is_ignored(tmp_path, monkeypatch):
    """The 2.1 package copied the assets straight into ~/.cache/multi_object_fetch and
    never refreshed them; their shared.xml does not fit fbc."""
    monkeypatch.setenv("HOME", str(tmp_path))
    old = tmp_path / ".cache" / "multi_object_fetch" / "fetch"
    old.mkdir(parents=True)
    (old / "shared.xml").write_text("<mujoco/>")
    env = scenarios.make_unwrapped("Reach", "Red", 1)
    assert env.sim.model.geom_name2id("table0") >= 0
    assert (old / "shared.xml").read_text() == "<mujoco/>"


@pytest.mark.parametrize("physics", ["native", "standard", "exact"])
def test_the_environments_simulate_in_the_process_default_mode(monkeypatch, physics):
    monkeypatch.setattr(mujoco_compat, "PHYSICS", physics)
    assert scenarios.make_unwrapped("Pick", "Red", 0).sim.physics == physics


def test_exact_physics_reaches_the_environments(monkeypatch):
    """With 2.1's half-depth box contacts the blocks settle deeper into the table."""
    heights = {}
    for physics in ("standard", "exact"):
        monkeypatch.setattr(mujoco_compat, "PHYSICS", physics)
        heights[physics] = scenarios.make_unwrapped("Pick", "Red", 0).height_offset
    assert heights["exact"] < heights["standard"] - 1e-4


def test_a_built_wheel_carries_the_data_files(tmp_path):
    """Not only editable installs: the language cache, sentences and meshes are package data."""
    source = tmp_path / "source"   # a copy: building writes build/ next to setup.py
    shutil.copytree(bootstrap.PACKAGE_ROOT / "multi_object_fetch", source / "multi_object_fetch",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(bootstrap.PACKAGE_ROOT / "setup.py", source)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q",
                    "-w", str(tmp_path / "dist"), str(source)], check=True, capture_output=True, timeout=600)
    wheel, = (tmp_path / "dist").glob("multi_object_fetch-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    for name in ("multi_object_fetch/language/embeds.pkl", "multi_object_fetch/language/sentences.txt",
                 "multi_object_fetch/assets/meshes/moon.stl", "multi_object_fetch/assets/meshes/star.stl",
                 "multi_object_fetch/assets/meshes/pentagon.stl"):
        assert name in names
