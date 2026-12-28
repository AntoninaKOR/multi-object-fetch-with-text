"""Probes for rendering: env.render in rgb_array and seg modes, cameras, sizes, several
environments rendered in turn, and the table / skybox colour randomisation."""
import numpy as np

from mof_testlib import backend, goldens, scenarios
from mof_testlib.probes_model import SKYBOX
from mof_testlib.goldens import KeyResult, Tol
from mof_testlib.registry import register

CATEGORY = "render"


def _env(environment, task, num_distractors, seed, steps=0, **kwargs):
    env = scenarios.make_unwrapped(environment, task, num_distractors, **kwargs)
    scenarios.reset(env, seed)
    for action in scenarios.script_axes(steps=2)[:steps]:
        env.step(action)
    return env


def frames(environment, task, num_distractors, seed, sizes, seg_sizes=(), steps=0, **kwargs):
    env = _env(environment, task, num_distractors, seed, steps, **kwargs)
    out = {}
    for w, h in sizes:
        out[f"rgb_{w}x{h}"] = np.array(env.render(mode="rgb_array", size=(w, h)))
    for w, h in seg_sizes:
        out[f"seg_{w}x{h}"] = np.array(env.render(mode="seg", size=(w, h)))
    out["full_state_after"] = backend.get_full_state(env.sim)
    out["site_pos_after"] = backend.model_field(env.sim, "site_pos")
    return out


def default_size():
    """No size: the env's width x height (512 x 512)."""
    env = _env("Reach", "Odd", 2, 4)
    return {"rgb_default": np.array(env.render(mode="rgb_array")),
            "seg_default": np.array(env.render(mode="seg"))}


def alternating():
    """Two environments rendered in turn: each frame must show its own, current scene.

    mujoco-py shares one OpenGL context between simulations; without binding each
    simulation's own framebuffer (commit e1c7408) the first frame after another env
    rendered was stale.
    """
    a = _env("Pick", "Red", 1, 0)
    b = _env("Reach", "Red", 2, 1)
    size = (48, 48)
    out = {"rgb_a0": np.array(a.render(mode="rgb_array", size=size))}
    for action in scenarios.script_axes(steps=2)[:3]:
        a.step(action)
    out["rgb_b0"] = np.array(b.render(mode="rgb_array", size=size))
    out["rgb_a1"] = np.array(a.render(mode="rgb_array", size=size))
    out["rgb_b1"] = np.array(b.render(mode="rgb_array", size=(32, 24)))
    out["seg_a1"] = np.array(a.render(mode="seg", size=size))
    out["a1_repeat_equal"] = np.array(np.array_equal(out["rgb_a1"], a.render(mode="rgb_array", size=size)))
    out["a1_differs_from_a0"] = np.array(not np.array_equal(out["rgb_a0"], out["rgb_a1"]))
    return out


def table_color():
    """randomize_table_color draws from the global numpy RNG on every reset."""
    env = scenarios.make_unwrapped("Push", "Red", 2)
    env.randomize_table_color = True
    out = {}
    for seed in (3, 4):
        np.random.seed(seed)
        scenarios.reset(env, seed)
        table = backend.name2id(env.sim, "geom", "table0")
        out[f"reset{seed}"] = {
            "table_rgba": backend.model_field(env.sim, "geom_rgba")[table],
            "rgb_64x64": np.array(env.render(mode="rgb_array", size=(64, 64))),
        }
    return out


def skybox_noise():
    """randomize_background_color: TextureModder.rand_noise on the skybox at every reset.

    The modder is created on the first reset with an unseeded RandomState; it is then
    reseeded so the next reset is reproducible.
    """
    env = scenarios.make_unwrapped("Reach", "Red", 2)
    env.randomize_background_color = True
    scenarios.reset(env, 0)
    m, _ = backend.raw(env.sim)
    skybox = [i for i in range(m.ntex) if int(m.tex_type[i]) == SKYBOX][0]
    out = {"modder_type": np.array(type(env.texture_modder).__name__),
           "render_contexts_after_first_reset": np.array(len(env.sim.render_contexts))}
    for seed in (0, 1):
        env.texture_modder.random_state = np.random.RandomState(seed)
        scenarios.reset(env, seed)
        out[f"reset{seed}"] = {
            "skybox": backend.texture_bitmap(env.sim, skybox),
            "rgb_64x64": np.array(env.render(mode="rgb_array", size=(64, 64))),
        }
    return out


# The reference rasterises on the GPU and is not bit-exact between runs: a few pixels
# move by one intensity level. It must stay within these limits.
REF_RGB_MAX = 2
REF_RGB_CHANGED_FRACTION = 0.001

# Thresholds for the MuJoCo 4.1 port.
RGB_MEAN_ABS = 3.0       # mean |diff| over all pixels and channels, in 0..255 units
RGB_BAD_FRACTION = 0.01  # fraction of pixels whose max channel diff exceeds RGB_BAD_LEVEL
RGB_BAD_LEVEL = 40
# Drawn on the CPU, 0.8% of the pixels of a 24x20 image differ that much by themselves: it is mostly edges.
SMALL_IMAGE = 32 * 32    # pixels
SMALL_CPU_BAD_FRACTION = 0.02
SEG_BOUNDARY_PX = 1      # segmentation labels may differ only this close to a boundary
SEG_BAD_FRACTION = 0.06  # ... and on at most this fraction of all pixels (3.1% measured at 64x64)


def _rgb_result(key, a, g, own_recording=backend.IS_REFERENCE):
    """Images. Compared with the renderer's own recording (the reference's reruns, the
    port's pins) they may differ only by rasterisation noise; else by RGB_* on average."""
    if a.shape != g.shape:
        return KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}")
    diff = np.abs(a.astype(int) - g.astype(int))
    if own_recording:
        changed = float((diff.max(axis=-1) > 0).mean())
        ok = diff.max() <= REF_RGB_MAX and changed <= REF_RGB_CHANGED_FRACTION
        return KeyResult(key, Tol(atol=REF_RGB_MAX), ok, float(diff.max()), changed,
                         "" if ok else f"max diff {diff.max()}, {changed:.3%} of pixels changed")
    mean_abs = float(diff.mean())
    bad = float((diff.max(axis=-1) > RGB_BAD_LEVEL).mean())
    small = a.shape[-3] * a.shape[-2] < SMALL_IMAGE
    limit = SMALL_CPU_BAD_FRACTION if small and backend.SOFTWARE_RENDERER else RGB_BAD_FRACTION
    ok = mean_abs <= RGB_MEAN_ABS and bad <= limit
    return KeyResult(key, Tol(atol=RGB_MEAN_ABS), ok, mean_abs, bad,
                     "" if ok else f"mean |diff| {mean_abs:.2f}, {bad:.2%} of pixels off by > {RGB_BAD_LEVEL}")


def _seg_result(key, a, g):
    """Label images (env.render(mode='seg')): equal away from label boundaries."""
    if a.shape != g.shape:
        return KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}")
    differ = a != g
    if backend.IS_REFERENCE:
        bad = int(differ.sum())
        return KeyResult(key, goldens.EXACT, bad == 0, float(bad), 0.0,
                         "" if bad == 0 else f"{bad} pixels differ")
    near_edge = np.zeros_like(differ)
    r = SEG_BOUNDARY_PX
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            near_edge |= np.roll(g, (dy, dx), axis=(0, 1)) != g
    off_edge = int((differ & ~near_edge).sum())
    frac = float(differ.mean())
    ok = off_edge == 0 and frac <= SEG_BAD_FRACTION
    return KeyResult(key, Tol(atol=0), ok, float(off_edge), frac,
                     "" if ok else f"{off_edge} pixels differ away from label boundaries, "
                                   f"{frac:.2%} differ in all")


def _is_image(key):
    return key.rsplit(goldens.SEP, 1)[-1].startswith("rgb")


def compare_render_pinned(actual, golden, policy):
    """Against the port's own recording, drawn on a GPU: images within the GPU's run-to-run noise,
    everything else with ``policy``. Drawn on the CPU, images are compared as with 2.1's."""
    if backend.SOFTWARE_RENDERER:
        return compare_render(actual, golden, policy)
    images = sorted(k for k in golden if _is_image(k) and k in actual)
    rest = goldens.compare({k: v for k, v in actual.items() if k not in images},
                           {k: v for k, v in golden.items() if k not in images}, policy)
    return rest + [_rgb_result(k, np.asarray(actual[k]), golden[k], own_recording=True)
                   for k in images]


def compare_render(actual, golden, policy):
    """Images with image tolerances; every other key with the category policy."""
    results = []
    for key in sorted(set(golden) | set(actual)):
        if key not in actual or key not in golden:
            results.append(KeyResult(key, Tol(), False, np.inf, np.inf,
                                     "missing in actual" if key not in actual else "not in golden"))
            continue
        leaf = key.rsplit(goldens.SEP, 1)[-1]
        a, g = np.asarray(actual[key]), golden[key]
        if _is_image(key):
            results.append(_rgb_result(key, a, g))
        elif leaf.startswith("seg"):
            results.append(_seg_result(key, a, g))
        else:
            results.append(goldens.compare_key(key, a, g, policy.for_key(key)))
    return results


register("render_reach_frontview", CATEGORY,
         lambda: frames("Reach", "Red", 2, 0, [(64, 64), (96, 48)], [(64, 64)], steps=3),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_reach_topview", CATEGORY,
         lambda: frames("Reach", "OddGroups", 4, 2, [(64, 64)], [(64, 64)], viewpoint="topview"),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_push_frontview", CATEGORY,
         lambda: frames("Push", "Odd", 2, 1, [(64, 64), (40, 72)], [(80, 60)], steps=4),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_pick_topview", CATEGORY,
         lambda: frames("Pick", "Reddest", 3, 0, [(64, 64)], [(64, 64)], viewpoint="topview"),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_pick_simplified", CATEGORY,
         lambda: frames("Pick", "Red", 2, 3, [(64, 64)], [(64, 64)], robot_configuration="simplified"),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_default_size", CATEGORY, default_size, compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_alternating", CATEGORY, alternating, compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_table_color", CATEGORY, table_color, compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_skybox_noise", CATEGORY, skybox_noise, compare=compare_render,
         compare_pinned=compare_render_pinned)
# The dev branch's scenes: mesh shapes (hidden ones in group 3, which must not be drawn,
# not even in the label image), twisted cubes, Stack towers (free and welded).
register("render_shape_frontview", CATEGORY,
         lambda: frames("Reach", "MulticolorShape", 4, 0, [(96, 96)], [(64, 64)]),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_shape_topview", CATEGORY,
         lambda: frames("Reach", "MulticolorShape", 3, 5, [(64, 64)], [(64, 64)], viewpoint="topview"),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_multicolor_pick", CATEGORY,
         lambda: frames("Pick", "Multicolor", 3, 2, [(64, 64)], [(64, 64)], steps=3),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_stack_frontview", CATEGORY,
         lambda: frames("Stack", "Onto2", 2, 1, [(64, 64)], [(64, 64)], steps=3),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_stack_fixed_topview", CATEGORY,
         lambda: frames("Stack", "Onto1Fixed", 1, 3, [(64, 64)], [(64, 64)], viewpoint="topview"),
         compare=compare_render,
         compare_pinned=compare_render_pinned)
