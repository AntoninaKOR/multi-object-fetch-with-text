"""Kinematics and smooth dynamics at fixed states."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("kinematics"))
def test_matches_reference(name):
    harness.check(name)
