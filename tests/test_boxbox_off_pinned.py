"""Port only: the current behaviour with the box-box emulation off (the default).

Without the emulation, the probes in ``tolerances.BOXBOX_DEPTH_DIFFERENCES`` differ from
MuJoCo 2.1 (their expected failures, with reasons). Here the same probes are compared
with the port's own output, recorded with the emulation off
(``record_goldens.py --pin-boxbox-off``), so any change to that behaviour fails.

They fail with FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1 by design: the emulation changes
exactly this behaviour.
"""
import pytest

from mof_testlib import backend, harness, tolerances

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="pins the MuJoCo 4.1 port's own output")


@pytest.mark.parametrize("name", sorted(tolerances.BOXBOX_DEPTH_DIFFERENCES))
def test_matches_pinned_port_output(name):
    harness.check_pinned_boxbox_off(name)
