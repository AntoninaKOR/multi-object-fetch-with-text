"""Port only: the MulticolorShape tasks are those of the original code they were ported from (branch
``prism-shapes-selected-object``, b552086, and ``heart-shape``, which adds the heart and takes the sphere out of
Push): the same env ids, and from the same seed the same scenes. Recorded by ``record_prism_reference.py`` from ``heart-shape``."""
import functools

import numpy as np
import pytest

from mof_testlib import backend, goldens, prism_scenes
from mof_testlib.goldens import EXACT, Policy, Tol

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")


@functools.lru_cache(maxsize=None)
def recorded(name):
    return goldens.load(f"prism/{name}")


@pytest.mark.skipif(backend.PHYSICS != "native", reason="that branch has plain MuJoCo physics")
@pytest.mark.parametrize("env_id", prism_scenes.SCENE_IDS)
def test_scenes_are_those_of_the_prism_branch(env_id):
    """Push: the scene after the reset only, and up to rounding. That branch pushes moons, stars and pentagons with a
    wrong mass matrix (see test_every_shape_moves_like_a_body_compiled_with_its_inertia), the port does not."""
    golden = {k[len(env_id) + 1:]: v for k, v in recorded("scenes").items() if k.startswith(env_id + goldens.SEP)}
    actual, policy = goldens.flatten(prism_scenes.scenes(env_id)), Policy(EXACT)
    if env_id.startswith("Push"):
        actual, golden = ({k: v for k, v in flat.items() if "/later/" not in k} for flat in (actual, golden))
        policy = Policy(Tol(atol=1e-12))
    results = goldens.compare(actual, golden, policy)
    assert all(r.ok for r in results), goldens.failure_report(env_id, results)


def test_env_ids_are_those_of_the_prism_branch():
    """Every id of that branch, with the same entry point, arguments and episode length."""
    golden, actual = recorded("registry"), prism_scenes.registry()
    compare = goldens.compare_grown(ids=[column for column in golden if column != "ids"])
    results = compare(actual, golden, Policy(EXACT))
    assert all(r.ok for r in results), goldens.failure_report("registry", results)
    # The port adds Stack's Shaped and LiftRamp rewards, and the 24-color palette's ids (test_color_vocab).
    theirs, ours = set(golden["ids"].tolist()), set(actual["ids"].tolist())
    colors24 = {i for i in ours if "24Color" in i.split("_")[0]}
    assert (len(theirs), len(ours - colors24)) == (674, 714)
    assert {i.split("_")[-1] for i in ours - colors24 - theirs} == {"Shaped-v1", "LiftRamp-v1"}
