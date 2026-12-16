"""The compiled model: sizes, names, physical parameters, options, visuals and textures."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("model"))
def test_matches_reference(name):
    harness.check(name)
