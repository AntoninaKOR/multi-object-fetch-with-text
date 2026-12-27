"""The suite's own comparisons: what may differ between machines passes, a real change does not."""
import numpy as np
import pytest
from PIL import ImageFont

from mof_testlib import backend, goldens, harness, probes_render, probes_text, registry, tolerances
from multi_object_fetch.utils import viz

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


@pytest.mark.parametrize("name, key", [("pure_colors", "delta_e_pairwise"), ("pure_mesh_assets", "quat/product")])
def test_maths_may_round_differently(name, key):
    probe, golden = registry.PROBES[name], goldens.load(name)
    for error, fails in ((1e-14, set()), (3e-8, {key})):
        compared = (probe.compare or goldens.compare)({**golden, key: golden[key] * (1 + error)}, golden,
                                                      tolerances.policy("pure"))
        assert failing(compared) - {k for k in golden if k.startswith(("circle/", "triangle/"))} == fails


def test_mesh_sizes_stay_exact():
    golden = goldens.load("pure_mesh_assets")
    key = next(k for k in golden if "radius" in k and not k.startswith(("circle", "triangle")))
    shifted = {**golden, key: golden[key] + 3e-8}
    assert key in failing(registry.PROBES["pure_mesh_assets"].compare(shifted, golden, tolerances.policy("pure")))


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


def overlay_failures():
    golden = goldens.load("render_language_overlay")
    actual = goldens.flatten(probes_text.language_overlay())
    return failing(registry.PROBES["render_language_overlay"].compare(actual, golden, tolerances.policy("render")))


OVERLAYS = {"rgb_overlay", "rgb_overlay_no_token", "rgb_overlay_tall_bar", "rgb_wrapper"}


def _redraw(monkeypatch, **changes):
    draw = viz.overlay_language
    monkeypatch.setattr(probes_text, "overlay_language",
                        lambda image, instruction, piece="", token=None, bar_height=56: draw(
                            image, *changes.get("text", lambda *a: a)(instruction, piece),
                            token=None if changes.get("no_token") else token,
                            bar_height=bar_height + changes.get("bar", 0)))


def test_overlay_accepts_another_font(monkeypatch):
    assert overlay_failures() == set()
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
    try:
        ImageFont.truetype(font, 16)
    except OSError:
        pytest.skip("no second font here")
    monkeypatch.setattr(viz, "_font", lambda size: ImageFont.truetype(font, size))
    assert overlay_failures() == set()


@pytest.mark.parametrize("bar", [-1, 1])
def test_overlay_rejects_another_bar(monkeypatch, bar):
    _redraw(monkeypatch, bar=bar)
    assert {"rgb_overlay", "rgb_overlay_no_token"} <= overlay_failures()


def test_overlay_rejects_missing_text(monkeypatch):
    _redraw(monkeypatch, text=lambda instruction, piece: ("", piece))
    assert {"rgb_overlay", "rgb_overlay_no_token"} <= overlay_failures()


def test_overlay_rejects_a_missing_token(monkeypatch):
    _redraw(monkeypatch, no_token=True)
    assert "rgb_overlay" in overlay_failures()


@pytest.mark.parametrize("dx, dy", [(0, 5), (5, 0)])
def test_overlay_rejects_shifted_text(monkeypatch, dx, dy):
    draw_text = viz.ImageDraw.ImageDraw.text
    monkeypatch.setattr(viz.ImageDraw.ImageDraw, "text",
                        lambda self, xy, *args, **kwargs: draw_text(self, (xy[0] + dx, xy[1] + dy), *args, **kwargs))
    assert overlay_failures() == OVERLAYS
