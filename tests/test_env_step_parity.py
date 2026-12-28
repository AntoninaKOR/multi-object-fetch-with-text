"""One env.step (20 physics steps, observation, reward, success) from recorded states."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("env_step"))
def test_matches_reference(name):
    harness.check(name)
