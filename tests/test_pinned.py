"""Port only: the port's own output where it differs from MuJoCo 2.1 by design.

In ``standard`` and ``native`` physics some probes differ from MuJoCo 2.1 (their expected
failures and reasons are in ``tolerances.MODE_DIFFERENCES``). Here the same probes are
compared with the port's own output in that mode, recorded with
``FBC_PHYSICS=<mode> python tests/record_goldens.py --pin``, so any change to that
behaviour fails. So are, in every mode, the scenes that the port changed on purpose
(``tolerances.PORT_ONLY`` and ``PARTLY_PORT_ONLY``).
"""
import pytest

from mof_testlib import backend, harness, tolerances

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="pins the MuJoCo 4.1 port's own output")


@pytest.mark.parametrize("name", sorted(tolerances.pinned()))
def test_matches_pinned_port_output(name):
    harness.check_pinned(name)
