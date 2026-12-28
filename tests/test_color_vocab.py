"""Port only: the 24-color palette (7 color terms, each dark, plain and light, plus three new words) and its held-out
colors (color_split)."""
import itertools
import gym
import numpy as np
import pytest

from mof_testlib import backend
from multi_object_fetch.env import ColorsMixin
from multi_object_fetch.language.instructions import (
    ALL_COLOR_NAMES, COLOR_NAMES, COLORS24_HARD, COLORS24_NAMES, COLORS24_TERMS, COLORS24_TRAIN, COLORS24_VAL,
    INSTRUCTIONS, MULTISHAPE_NAMES, build_instruction)
from test_metrics_info import make, multishape_objects

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

ADJECTIVES = ("dark", "", "light")
GRID = COLORS24_NAMES[:21]


def split_name(name):
    """(adjective or '', color term) of a grid color name."""
    words = name.split()
    return (words[0], words[1]) if len(words) == 2 else ("", words[0])


def test_grid_is_every_term_with_every_adjective():
    assert len(COLORS24_NAMES) == len(set(COLORS24_NAMES)) == 24
    assert {split_name(n) for n in GRID} == set(itertools.product(ADJECTIVES, COLORS24_TERMS))
    assert set(COLORS24_TRAIN) | set(COLORS24_VAL) == set(GRID) and not set(COLORS24_TRAIN) & set(COLORS24_VAL)
    assert (len(COLORS24_TRAIN), len(COLORS24_VAL), len(COLORS24_HARD)) == (15, 6, 3)


def test_training_shades_per_term():
    """Three terms with all three shades, one (dark, plain) pair, one (plain, light) pair, one dark, one light."""
    shades = {t: frozenset(a for a, term in map(split_name, COLORS24_TRAIN) if term == t) for t in COLORS24_TERMS}
    assert sorted(map(sorted, shades.values())) == sorted(map(sorted, [ADJECTIVES] * 3 + [("dark", ""), ("", "light"),
                                                                                         ("dark",), ("light",)]))


def test_val_colors_are_new_combinations_of_training_words():
    train = [split_name(n) for n in COLORS24_TRAIN]
    for adjective, term in map(split_name, COLORS24_VAL):
        assert (adjective, term) not in train
        assert term in {t for _, t in train} and adjective in {a for a, _ in train}
    words = {w for n in GRID for w in n.split()}
    for name in COLORS24_HARD:  # hard colors: a word of their own
        assert " " not in name and name not in words


def test_dark_and_light_are_no_exact_offset():
    """The shades are jittered: dark / light change the RGB by a different amount for every term."""
    rgb = dict(zip(COLORS24_NAMES, ColorsMixin.COLORS24))
    for adjective in ("dark", "light"):
        offsets = [rgb[f"{adjective} {t}"] - rgb[t] for t in COLORS24_TERMS]
        assert all(not np.allclose(a, b, atol=0.02) for a, b in itertools.combinations(offsets, 2))
    luminance = {n: c @ (0.2126, 0.7152, 0.0722) for n, c in rgb.items()}
    for t in COLORS24_TERMS:  # but the direction is consistent
        assert luminance[f"dark {t}"] < luminance[t] < luminance[f"light {t}"]


def test_colors24_names_have_instructions():
    for name in COLORS24_NAMES:
        for environment in ("Reach", "Push", "Pick"):
            assert INSTRUCTIONS[(environment, "Multicolor", name)] == build_instruction(
                environment, "Multicolor", color_name=name)
        for shape in MULTISHAPE_NAMES:
            assert INSTRUCTIONS[("Push", "MulticolorShape", name, shape)] == f"push the {name} {shape}"
    assert set(ALL_COLOR_NAMES) == set(COLOR_NAMES) | set(COLORS24_NAMES)
    with pytest.raises(ValueError):
        build_instruction("Stack", "Onto1", color_name="tan", base_color_name="red")  # Stack: classic only


def test_classic_is_the_default():
    env = make("ReachMulticolor_2Distractors_Dense-v1")
    assert env.color_vocab == "classic" and env.color_split is None
    assert env.color_names == COLOR_NAMES and len(env.colors) == 16


def test_24color_palette():
    env = make("ReachMulticolor24ColorTrain_2Distractors_Dense-v1")
    assert env.color_names == COLORS24_NAMES
    np.testing.assert_array_equal(env.colors, ColorsMixin.COLORS24)
    assert len({tuple(c) for c in np.round(env.colors, 6)}) == 24


def drawn_colors(env):
    """Color index of every object as drawn (from its RGB), target first."""
    m = env.sim.model
    if env.environment == "Reach":
        rgbs = [m.site_rgba[m.site_name2id(n)][:3] for n in env.object_names]
    else:
        rgbs = [m.geom_rgba[m.geom_name2id(n)][:3] for n in env.object_names]
    return [int(np.argmin(np.abs(env.colors - rgb).sum(1))) for rgb in rgbs]


SPLITS = {"Train": (COLORS24_TRAIN, COLORS24_TRAIN), "Val": (COLORS24_VAL, GRID), "Hard": (COLORS24_HARD, COLORS24_NAMES)}


@pytest.mark.parametrize("environment", ["Reach", "Push"])
@pytest.mark.parametrize("split", list(SPLITS))
def test_multicolor_split_colors(environment, split):
    targets, objects = SPLITS[split]
    env = make(f"{environment}Multicolor24Color{split}_4Distractors_Dense-v1")
    seen = set()
    for _ in range(40):
        env.reset()
        colors = drawn_colors(env)
        names = [env.color_names[c] for c in colors]
        assert colors[0] == env.target_color and len(set(colors)) == len(colors)
        assert names[0] in targets and all(n in objects for n in names)
        assert env.instruction == build_instruction(environment, "Multicolor", color_name=names[0])
        seen.add(names[0])
    assert seen == set(targets) if len(targets) <= 6 else len(seen) >= len(targets) - 4


@pytest.mark.parametrize("environment", ["Reach", "Push"])
@pytest.mark.parametrize("split", list(SPLITS))
def test_multicolorshape_split_colors(environment, split):
    targets, objects = SPLITS[split]
    env = make(f"{environment}MulticolorShape24Color{split}_4Distractors_Dense-v1")
    assert env.heldout_pairs == []
    for _ in range(25):
        env.reset()
        pairs = env.episode_objects
        names = [env.color_names[c] for c, _ in pairs]
        assert names[0] in targets and all(n in objects for n in names) and len(set(pairs)) == len(pairs)
        assert env.instruction == build_instruction(environment, "MulticolorShape", color_name=names[0],
                                                    shape_name=MULTISHAPE_NAMES[pairs[0][1]])
        if environment == "Reach":
            assert [o[0] for o in multishape_objects(env)] == [c for c, _ in pairs]  # drawn in those colors
        else:  # Push leaves the sphere out (EXCLUDED_SHAPES), also with held-out colors
            assert MULTISHAPE_NAMES.index("sphere") not in [s for _, s in pairs]


def test_level_with_held_out_colors():
    env = make("ReachMulticolorShape24ColorC2S1Val_4Distractors_Dense-v1")
    for _ in range(20):
        env.reset()
        (color, shape), *others = env.episode_objects
        assert env.color_names[color] in COLORS24_VAL
        assert sum(c == color for c, _ in others) == 2 and sum(s == shape for _, s in others) == 1


def test_ids_keep_three_parts():
    """dynalang's parse_mof_name splits an id at '_' into exactly three parts."""
    ids = [s.id for s in gym.envs.registry.all() if "24Color" in s.id]
    assert ids and all(len(i[:-len("-v1")].split("_")) == 3 for i in ids)
    assert {"PickMulticolor24ColorHard_4Distractors_Sparse-v1", "PushMulticolorShape24ColorC1S1Train_2Distractors_Dense-v1"} <= set(ids)
    assert not any("MulticolorShape" in i and i.startswith("Pick") for i in ids)
    assert not any(i.split("_")[0].endswith("24Color") for i in ids)  # every id has a split


@pytest.mark.parametrize("kwargs", [dict(task="Red", color_vocab="24color", color_split="train"),
                                    dict(task="Multicolor", color_split="val"),
                                    dict(task="Multicolor", color_vocab="24color"),
                                    dict(task="Multicolor", color_vocab="fancy"),
                                    dict(task="Multicolor", color_vocab="24color", color_split="test"),
                                    dict(task="MulticolorShape", color_vocab="24color", color_split="val",
                                         split="val")])
def test_invalid_color_arguments(kwargs):
    with pytest.raises(ValueError):
        gym.make("ReachMulticolor_2Distractors_Dense-v1", **kwargs)
