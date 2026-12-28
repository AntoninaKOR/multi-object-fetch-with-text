"""One physics step from states recorded under the reference."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("step"))
def test_matches_reference(name):
    harness.check(name)
