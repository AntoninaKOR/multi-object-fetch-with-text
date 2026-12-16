"""API behaviour: asset cache, pickling, time limits, error paths, RNG use, the dataset CLI."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("api"))
def test_matches_reference(name):
    harness.check(name)
