"""Registration, MJCF generation, colour maths and the CLI parser."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("pure"))
def test_matches_reference(name):
    harness.check(name)
