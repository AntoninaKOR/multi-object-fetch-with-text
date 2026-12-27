"""The suite's own comparisons: what may differ between machines passes, a real change does not."""
import numpy as np
import pytest

from mof_testlib import backend, goldens, harness, probes_render, tolerances

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="the port's limits; the reference repeats its goldens")


def failing(results):
    return {r.key for r in results if not r.ok}


@pytest.fixture
def pin():
    return goldens.load(goldens.pinned_name(backend.PHYSICS, "render_shape_frontview"))


def drawn_by_another_renderer(image):
    """``image`` with a fifth of its pixels a few levels off, and a few object edges far off."""
    rng = np.random.RandomState(0)
    where = rng.uniform(size=image.shape[:2])
    out = image.astype(int)
    out[where < 0.2] += 5
    out[where < 0.005] += 60
    return np.clip(out, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("software", [False, True])
def test_pinned_images_allow_another_renderer_only_on_the_cpu(pin, monkeypatch, software):
    monkeypatch.setattr(backend, "SOFTWARE_RENDERER", software)
    actual = {**pin, "rgb_96x96": drawn_by_another_renderer(pin["rgb_96x96"])}
    results = probes_render.compare_render_pinned(actual, pin, tolerances.PINNED)
    assert failing(results) == (set() if software else {"rgb_96x96"})


@pytest.mark.parametrize("software, size, bad, ok", [
    (True, (4, 20, 24, 3), 0.015, True), (True, (4, 20, 24, 3), 0.025, False),
    (True, (64, 64, 3), 0.015, False), (False, (4, 20, 24, 3), 0.015, False)])
def test_small_images_drawn_on_the_cpu_have_a_wider_limit(monkeypatch, software, size, bad, ok):
    monkeypatch.setattr(backend, "SOFTWARE_RENDERER", software)
    golden = np.zeros(size, np.uint8)
    actual = golden.copy().reshape(-1, 3)
    actual[:round(bad * len(actual))] = 100
    result, = probes_render.compare_render({"rgb": actual.reshape(size)}, {"rgb": golden}, tolerances.policy("render"))
    assert result.ok == ok


@pytest.mark.parametrize("software", [False, True])
def test_pinned_images_show_the_same_scene(pin, monkeypatch, software):
    monkeypatch.setattr(backend, "SOFTWARE_RENDERER", software)
    moved = {key: np.roll(pin[key], 3, axis=1) for key in ("rgb_96x96", "seg_64x64")}
    results = probes_render.compare_render_pinned({**pin, **moved}, pin, tolerances.PINNED)
    assert failing(results) == set(moved)


@pytest.mark.parametrize("software", [False, True])
def test_pinned_state_is_compared_the_same_with_every_renderer(pin, monkeypatch, software):
    monkeypatch.setattr(backend, "SOFTWARE_RENDERER", software)
    actual = {**pin, "site_pos_after": pin["site_pos_after"] + 1e-5}
    results = probes_render.compare_render_pinned(actual, pin, tolerances.PINNED)
    assert failing(results) == {"site_pos_after"}


def test_drifting_pins_are_still_compared():
    """The pins that drift between machines have wider limits, only in the mode where that was seen."""
    for physics, names in tolerances.DRIFTING_PINS.items():
        for name in names:
            assert goldens.exists(goldens.pinned_name(physics, name))
    golden = {"info/dist": np.array([0.1]), "info/object_speed": np.array([0.2])}
    for shift, fails in ((2e-3, set()), (6e-3, {"info/dist"}), (0.04, set(golden))):
        actual = {k: v + shift for k, v in golden.items()}
        assert failing(goldens.compare(actual, golden, tolerances.DRIFTING)) == fails
    policy, _ = harness.pin_comparison("info_pick_odd_n2_s3", "exact")
    assert policy is tolerances.PINNED
