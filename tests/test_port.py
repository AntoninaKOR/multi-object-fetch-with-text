"""Port only: what the MuJoCo 4.1 port adds beyond parity with mujoco-py 2.1."""
import copy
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
from multi_object_fetch.language.instructions import MESH_SHAPE_NAMES
from multi_object_fetch.utils.parser import MOFParser

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 port")

if not backend.IS_REFERENCE:
    from fbc.envs.robotics import fetch_env, mujoco_compat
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


UNSTABLE_TASKS = [("Push", "Red"), ("Pick", "Multicolor"), ("Stack", "Onto2"), ("Reach", "MulticolorShape"),
                  ("Push", "MulticolorShape")]
SCRIPT = ([0.5, -0.5, 0.2, 1.0], [-0.3, 0.2, -0.4, -1.0])


def _blow_up(self, action):
    """The step diverges after its action is applied: the state is garbage when MuJoCo gives up."""
    data = self.sim.data
    data.ctrl[:] = 1.0
    data.mocap_pos[:] += 0.05
    data.xfrc_applied[:] = 7.0
    data.qpos[:] = np.nan
    data.qvel[:] = 1e10
    raise backend.MujocoException("forced instability")


@pytest.fixture
def blow_up(monkeypatch):
    """Call it to make every later env step diverge (``monkeypatch.undo()`` ends that)."""
    return lambda: monkeypatch.setattr(fetch_env.FetchEnv, "step", _blow_up)


def _assert_same_obs(obs, expected):
    assert obs.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(obs[key], expected[key], err_msg=key)


def _full_state(env):
    """The simulation state but the solver's warm start, which forward() rewrites in standard and
    exact physics, as MuJoCo 2.1 did."""
    state = backend.get_full_state(env.unwrapped.sim)
    del state["qacc_warmstart"]
    return state


def _unstable_env(environment, task, steps=SCRIPT):
    """A seeded env after ``steps``, with the observation of the last one."""
    env = gym.make(scenarios.env_id(environment, task, 2))
    obs = scenarios.reset(env, 3)
    for action in steps:
        obs, *_ = env.step(np.array(action))
    return env, obs


@pytest.mark.parametrize("steps", [SCRIPT, ()], ids=["later_step", "first_step"])
@pytest.mark.parametrize("environment, task", UNSTABLE_TASKS)
def test_an_unstable_step_returns_the_last_good_observation(environment, task, steps, blow_up):
    """A step that raises MujocoException ends the episode where it was: the observation and the
    simulation are those of the last good step (or of the reset), not the state stored at construction."""
    env, kept = _unstable_env(environment, task, steps)
    kept, state = copy.deepcopy(kept), _full_state(env)
    blow_up()
    obs, reward, done, info = env.step(np.zeros(4))
    assert (reward, done, info["unstable"], info["success"]) == (0.0, True, True, False)
    _assert_same_obs(obs, kept)
    _assert_same_obs(_full_state(env), state)
    env.close()


@pytest.mark.parametrize("environment, task", [("Push", "Red"), ("Reach", "Multicolor")])
def test_a_real_blow_up_returns_to_the_last_good_state(environment, task, monkeypatch):
    """MuJoCo itself detects a bad velocity during the step and resets its data (the mocap to the
    model's pose, ctrl and the warm start to zero); the env still goes back to the last good step."""
    env, kept = _unstable_env(environment, task)
    kept, state = copy.deepcopy(kept), _full_state(env)
    step = mujoco_compat.MjSim.step

    def diverging_step(sim, *args, **kwargs):
        sim.data.qvel[:] = 1e12
        return step(sim, *args, **kwargs)

    monkeypatch.setattr(mujoco_compat.MjSim, "step", diverging_step)
    obs, reward, done, info = env.step(np.array([0.5, 0.5, 0.5, 1.0]))
    assert (reward, done, info["unstable"]) == (0.0, True, True)
    _assert_same_obs(obs, kept)
    _assert_same_obs(_full_state(env), state)
    env.close()


def test_an_unstable_step_renders_the_last_good_frame(blow_up):
    env, _ = _unstable_env("Push", "Red")
    frame = env.render(mode="rgb_array", size=(64, 64)).astype(int)
    blow_up()
    env.step(np.zeros(4))
    after = env.render(mode="rgb_array", size=(64, 64)).astype(int)
    # The GPU rasteriser may differ by a level or two on a few pixels between renders.
    assert np.mean(np.abs(after - frame) > 2) <= 1e-3
    env.close()


def test_the_last_good_observation_is_kept_apart_from_the_returned_ones(blow_up):
    """Changing a returned observation in place does not change what a later unstable step returns,
    also for two unstable steps in a row."""
    env, obs = _unstable_env("Pick", "Multicolor", SCRIPT[:1])
    kept = copy.deepcopy(obs)
    for value in obs.values():
        value[...] = 0
    blow_up()
    first, *_ = env.step(np.zeros(4))
    _assert_same_obs(first, kept)
    for value in first.values():
        value[...] = -1
    second, _, done, info = env.step(np.zeros(4))
    assert done and info["unstable"]
    _assert_same_obs(second, kept)
    env.close()


@pytest.mark.parametrize("environment, task", [("Push", "Red"), ("Stack", "Onto2")])
def test_a_reset_after_an_unstable_step_starts_as_before(environment, task, blow_up, monkeypatch):
    """The next episode starts as one after a normal episode does: the same seed gives the same
    reset observation, and the blocks are at rest."""
    env, first = _unstable_env(environment, task, steps=())
    first = copy.deepcopy(first)
    env.step(np.array(SCRIPT[0]))
    blow_up()
    env.step(np.zeros(4))
    monkeypatch.undo()
    _assert_same_obs(scenarios.reset(env, 3), first)
    sim = env.unwrapped.sim
    free = [f"{o}:joint" for o in env.unwrapped.object_names if f"{o}:joint" in sim.model.joint_names]
    np.testing.assert_array_equal([sim.data.get_joint_qvel(n) for n in free], 0)
    obs, *_ = env.step(np.zeros(4))
    assert all(np.isfinite(value).all() for value in obs.values())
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


def test_the_parser_accepts_the_registered_reward_types():
    registered = {s._kwargs["reward_type"] for s in gym.envs.registry.all() if s.id.startswith("Stack")}
    choices = next(a.choices for a in MOFParser()._actions if a.dest == "reward_type")
    assert set(choices) == registered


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


_RENDER_FRAMES = """
import sys
import gym
import numpy as np
import multi_object_fetch  # noqa: F401  (registers the environments)
from mujoco.rendering.classic import gl_context
print(gl_context.GLContext.__module__)
frames = []
for env_id in sys.argv[2:]:
    env = gym.make(env_id)
    env.seed(0)
    env.reset()
    for action in ([0.5, -0.5, 0.2, 1.0], [0.0, 0.0, 0.0, -1.0]):
        env.step(np.array(action))
        frames.append(env.render(mode="rgb_array", size=(64, 64)))
    env.close()
np.save(sys.argv[1], np.stack(frames))
"""


def _render_frames(backend_name, path, env_ids):
    """Frames rendered in a fresh process with MUJOCO_GL=backend_name, and the GL context class it used.
    LD_LIBRARY_PATH is dropped: the libraries must come from the environment itself."""
    environ = bootstrap.subprocess_env()
    for name in ("LD_LIBRARY_PATH", "PYOPENGL_PLATFORM"):
        environ.pop(name, None)
    environ["MUJOCO_GL"] = backend_name
    result = subprocess.run([sys.executable, "-c", _RENDER_FRAMES, str(path), *env_ids], env=environ,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    return np.load(path), result.stdout.strip().splitlines()[0]


def test_osmesa_renders_like_egl(tmp_path):
    """environment.yml installs OSMesa (software rendering), for machines where EGL does not work."""
    env_ids = [scenarios.env_id(e) for e in ("Reach", "Push", "Pick")]
    egl, egl_context = _render_frames("egl", tmp_path / "egl.npy", env_ids)
    osmesa, osmesa_context = _render_frames("osmesa", tmp_path / "osmesa.npy", env_ids)
    assert "egl" in egl_context and "osmesa" in osmesa_context, (egl_context, osmesa_context)
    assert osmesa.shape == egl.shape == (2 * len(env_ids), 64, 64, 3)
    assert (osmesa.reshape(len(osmesa), -1).std(axis=1) > 20).all()
    assert np.abs(osmesa.astype(float) - egl).mean() < 2.0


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
    meshes = [path.relative_to(bootstrap.PACKAGE_ROOT).as_posix()
              for path in (bootstrap.PACKAGE_ROOT / "multi_object_fetch").rglob("*.stl")]
    assert len(meshes) >= len(MESH_SHAPE_NAMES)
    for name in ("multi_object_fetch/language/embeds.pkl", "multi_object_fetch/language/sentences.txt", *meshes):
        assert name in names
