"""Port only: the MulticolorShape tasks are those of branch ``prism-shapes-selected-object`` (b552086), from which they
were ported: the same env ids, and from the same seed the same scenes. Recorded by ``record_prism_reference.py``."""
import functools
import re

import numpy as np
import pytest

from mof_testlib import backend, goldens, prism_scenes
from mof_testlib.goldens import EXACT, Policy, Tol

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

PORTED = "Reach(?!MulticolorShapeC)|(Push|Pick)(?!MulticolorShape)|Stack"  # Env ids ported so far.


@functools.lru_cache(maxsize=None)
def recorded(name):
    return goldens.load(f"prism/{name}")


@pytest.mark.skipif(backend.PHYSICS != "native", reason="that branch has plain MuJoCo physics")
@pytest.mark.parametrize("env_id", [i for i in prism_scenes.SCENE_IDS if re.match(PORTED, i)])
def test_scenes_are_those_of_the_prism_branch(env_id):
    golden = {k[len(env_id) + 1:]: v for k, v in recorded("scenes").items() if k.startswith(env_id + goldens.SEP)}
    results = goldens.compare(goldens.flatten(prism_scenes.scenes(env_id)), golden, Policy(EXACT))
    assert all(r.ok for r in results), goldens.failure_report(env_id, results)


def test_env_ids_are_those_of_the_prism_branch():
    """Every id of that branch, with the same entry point, arguments and episode length."""
    golden, actual = recorded("registry"), prism_scenes.registry()
    columns = [c for c in golden if c != "ids"]
    ours = {i: [actual[c][k] for c in columns] for k, i in enumerate(actual["ids"])}
    theirs = {i: [golden[c][k] for c in columns] for k, i in enumerate(golden["ids"]) if re.match(PORTED, i)}
    assert {i: ours.get(i) for i in theirs} == theirs
