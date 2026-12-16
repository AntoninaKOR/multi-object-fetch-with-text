"""Port only: what the MuJoCo 4.1 port adds beyond parity with mujoco-py 2.1."""
import os
import re
import shutil

import pytest

from mof_testlib import backend, bootstrap, scenarios

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 port")

if not backend.IS_REFERENCE:
    from fetch_block_construction.envs.robotics import mujoco_compat
    from multi_object_fetch import env as mof_env


def test_no_mujoco_py_import_is_left():
    sources = [p for d in ("multi_object_fetch", "datasets", "examples")
               for p in (bootstrap.PACKAGE_ROOT / d).rglob("*.py")]
    assert sources
    pattern = re.compile(r"^\s*(from|import)\s+mujoco_py\b", re.M)
    assert [str(p) for p in sources if pattern.search(p.read_text())] == []


def test_asset_fingerprint_follows_contents_not_transient_files(tmp_path):
    fingerprint = mof_env._assets_fingerprint.__wrapped__
    (tmp_path / "fetch").mkdir()
    (tmp_path / "fetch" / "shared.xml").write_text("<mujoco/>")
    before = fingerprint(tmp_path)
    # fetch-block-construction's envs write tmp*.xml into its assets while loading
    (tmp_path / "fetch" / "tmpk2j4h1.xml").write_text("<mujoco/>")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"\0")
    assert fingerprint(tmp_path) == before
    (tmp_path / "fetch" / "shared.xml").write_text("<mujoco><option/></mujoco>")
    assert fingerprint(tmp_path) != before


def test_assets_are_copied_once_into_a_fingerprinted_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    first = mof_env.prepare_fetch_assets()
    assert first.parent == tmp_path / ".cache" / "multi_object_fetch"
    assert (first / "fetch" / "shared.xml").is_file()
    (first / "marker").write_text("")
    assert mof_env.prepare_fetch_assets() == first
    assert (first / "marker").exists()
    assert [p.name for p in first.parent.iterdir()] == [first.name]  # no partial copy left behind


def _fake_assets(tmp_path, monkeypatch):
    """A fake fetch-block-construction assets tree, with the transient files its envs make."""
    package = tmp_path / "package"
    (package / "assets" / "fetch").mkdir(parents=True)
    (package / "assets" / "fetch" / "shared.xml").write_text("<mujoco/>")
    (package / "assets" / "fetch" / "tmpk2j4h1.xml").write_text("<mujoco/>")
    (package / "assets" / "__pycache__").mkdir()
    monkeypatch.setattr(mof_env, "files", lambda _: package)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    mof_env._assets_fingerprint.cache_clear()


def test_a_file_deleted_during_the_copy_is_skipped(tmp_path, monkeypatch):
    _fake_assets(tmp_path, monkeypatch)
    copy2 = shutil.copy2

    def vanishing(src, dst, **kwargs):   # the env that wrote tmp*.xml deletes it now
        if os.path.basename(src).startswith("tmp"):
            raise FileNotFoundError(src)
        return copy2(src, dst, **kwargs)
    monkeypatch.setattr(mof_env.shutil, "copy2", vanishing)
    copy = mof_env.prepare_fetch_assets()
    assert sorted(p.name for p in copy.rglob("*")) == ["__pycache__", "fetch", "shared.xml"]


def test_a_failed_copy_leaves_no_partial_directory(tmp_path, monkeypatch):
    _fake_assets(tmp_path, monkeypatch)

    def failing_copytree(src, dst, **kwargs):
        raise shutil.Error("a file vanished")
    monkeypatch.setattr(mof_env.shutil, "copytree", failing_copytree)
    with pytest.raises(shutil.Error):
        mof_env.prepare_fetch_assets()
    assert list((tmp_path / "home" / ".cache" / "multi_object_fetch").iterdir()) == []


def test_a_stale_cache_in_the_old_layout_is_ignored(tmp_path, monkeypatch):
    """The 2.1 package copied the assets straight into ~/.cache/multi_object_fetch and
    never refreshed them; their shared.xml does not fit fetch-block-construction 4.1."""
    monkeypatch.setenv("HOME", str(tmp_path))
    old = tmp_path / ".cache" / "multi_object_fetch" / "fetch"
    old.mkdir(parents=True)
    (old / "shared.xml").write_text("<mujoco/>")
    env = scenarios.make_unwrapped("Reach", "Red", 1)
    assert env.sim.model.geom_name2id("table0") >= 0
    assert (old / "shared.xml").read_text() == "<mujoco/>"


def test_boxbox_depth_emulation_switch_reaches_the_environments(monkeypatch):
    """With 2.1's half-depth box contacts the blocks settle deeper into the table."""
    heights = {}
    for emulate in (False, True):
        monkeypatch.setattr(mujoco_compat, "EMULATE_MUJOCO21_BOXBOX_DEPTH", emulate)
        heights[emulate] = scenarios.make_unwrapped("Pick", "Red", 0).height_offset
    assert heights[True] < heights[False] - 1e-4
