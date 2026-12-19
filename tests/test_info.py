"""Per-step metrics in info (grasped, lifted, held, placed, Stack's on_base, rewards) on
scripted episodes and set-up situations."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("info"))
def test_matches_reference(name):
    harness.check(name)
