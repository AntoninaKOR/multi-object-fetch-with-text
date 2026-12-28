"""Probe registry.

A probe is a deterministic function that exercises one behaviour and returns a nested
dict of arrays. The reference run stores the result as a golden; the port is compared
against it. Some probes take *inputs* (e.g. simulator states) that only the reference
can generate; those are stored as separate ``inputs__*`` goldens.
"""
from dataclasses import dataclass
from typing import Callable, Optional

PROBES = {}
INPUT_GENERATORS = {}


@dataclass
class Probe:
    name: str
    category: str
    fn: Callable[[], dict]
    compare: Optional[Callable] = None  # custom comparison: (actual_flat, golden_flat, policy) -> [KeyResult]
    compare_pinned: Optional[Callable] = None  # the same against the port's own recording (pins)


def register(name, category, fn, compare=None, compare_pinned=None):
    if name in PROBES:
        raise ValueError(f"duplicate probe {name}")
    PROBES[name] = Probe(name, category, fn, compare, compare_pinned)
    return PROBES[name]


def register_inputs(name, fn):
    """Register a generator for reference-only inputs, stored as golden ``inputs__<name>``."""
    INPUT_GENERATORS[name] = fn


def names(category):
    """The probes of ``category`` that this backend compares with the 2.1 goldens."""
    from mof_testlib import backend, tolerances
    skipped = () if backend.IS_REFERENCE else tolerances.PORT_ONLY
    return [p.name for p in PROBES.values() if p.category == category and p.name not in skipped]


def load_all():
    """Import every probe module so the registry is complete."""
    from mof_testlib import (probes_pure, probes_model, probes_kinematics,  # noqa: F401
                             probes_dynamics, probes_render, probes_api, probes_text)
