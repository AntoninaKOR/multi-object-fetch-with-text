"""Open-loop rollouts, in free space and with contacts."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("rollout") + registry.names("rollout_contact"))
def test_matches_reference(name):
    harness.check(name)
