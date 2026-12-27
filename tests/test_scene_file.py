"""The environments write the scene they generate into the asset cache, where the scene's
includes resolve, and must delete it however construction ends."""
import pytest

from mof_testlib import backend, scenarios

pytestmark = pytest.mark.skipif(
    backend.IS_REFERENCE, reason="the reference copy is the original code, which leaves the "
                                 "scene file behind when construction fails")

if not backend.IS_REFERENCE:
    from fbc.envs.robotics import fetch_env
    from multi_object_fetch import env as mof_env

# ReachEnv and ManipulateEnv (Push, Pick) each build their own scene, the latter another one for shapes.
ENVIRONMENTS = [("Reach", "Red"), ("Push", "Red"), ("Push", "MulticolorShape")]


class Sentinel(Exception):
    pass


def _raise_sentinel(*args, **kwargs):
    raise Sentinel


@pytest.fixture
def new_scene_files():
    """Returns the names of the XML files created in the cached Fetch assets since the test
    started; deletes them afterwards, so a failing test leaves the cache as it found it."""
    folder = mof_env.prepare_fetch_assets() / "fetch"
    before = set(folder.glob("*.xml"))

    def created():
        return sorted(p.name for p in set(folder.glob("*.xml")) - before)

    yield created
    for name in created():
        (folder / name).unlink()


@pytest.mark.parametrize("environment, task", ENVIRONMENTS)
def test_a_constructed_env_leaves_no_scene_file(new_scene_files, environment, task):
    env = scenarios.make(environment, task)
    env.reset()
    assert new_scene_files() == []


@pytest.mark.parametrize("environment, task", ENVIRONMENTS)
def test_a_model_that_fails_to_load_leaves_no_scene_file(new_scene_files, monkeypatch, environment, task):
    monkeypatch.setattr(mof_env, "generate_multi_camera_xml", lambda *a, **k: "<mujoco><worldbody>")
    with pytest.raises(Exception, match="XML parse error"):
        scenarios.make(environment, task)
    assert new_scene_files() == []


@pytest.mark.parametrize("environment, task", ENVIRONMENTS)
def test_a_failure_in_generating_the_scene_leaves_no_scene_file(new_scene_files, monkeypatch, environment, task):
    monkeypatch.setattr(mof_env, "generate_multi_camera_xml", _raise_sentinel)
    with pytest.raises(Sentinel):
        scenarios.make(environment, task)
    assert new_scene_files() == []


@pytest.mark.parametrize("environment, task", ENVIRONMENTS)
def test_the_original_error_reaches_the_caller(new_scene_files, monkeypatch, environment, task):
    monkeypatch.setattr(fetch_env.FetchEnv, "__init__", _raise_sentinel)
    with pytest.raises(Sentinel):
        scenarios.make(environment, task)
    assert new_scene_files() == []
