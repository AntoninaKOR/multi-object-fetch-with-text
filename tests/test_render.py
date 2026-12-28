"""Rendering: images, segmentation, cameras, colour randomisation, dataset frames."""
import pytest

from mof_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("render"))
def test_matches_reference(name):
    harness.check(name)
