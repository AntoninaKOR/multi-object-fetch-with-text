"""Closed-loop tasks with scripted Reach, Push and Pick controllers."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("task"))
def test_matches_reference(name):
    harness.check(name)
