"""Shared helpers for the multi-object-fetch parity test suite.

The same tests run under two interpreters:

* the mujoco-py 2.1 reference, which records and validates the golden data, and
* the MuJoCo 4.1 port, which is compared against those goldens.

Import :mod:`mof_testlib.bootstrap` before anything that imports ``multi_object_fetch``
or ``fetch_block_construction``, so the packages under test are the ones selected by
``MOF_PACKAGE_ROOT`` and ``FBC_PACKAGE_ROOT``.
"""
