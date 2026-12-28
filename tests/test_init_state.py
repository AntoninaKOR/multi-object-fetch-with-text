"""Environment construction (the settling steps) and reset: state, goals, colours, RNG."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("init"))
def test_matches_reference(name):
    harness.check(name)
