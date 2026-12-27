"""Port only: what the MulticolorShape tasks have beyond mujoco-py 2.1's (difficulty levels)."""
import pickle

import gym
import numpy as np
import pytest

from mof_testlib import backend, scenarios
from fbc.envs.robotics import fetch_env
from multi_object_fetch.language.instructions import COLOR_NAMES, MULTISHAPE_NAMES
from test_metrics_info import HELDOUT, SHAPE, make, multishape_objects

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

ALL_PAIRS = {(c, s) for c in range(len(COLOR_NAMES)) for s in range(len(MULTISHAPE_NAMES))}

# Difficulty levels: C{c}S{s} has exactly c same-color and s same-shape distractors.
LEVEL = '{}MulticolorShapeC{}S{}_{}Distractors_Dense{}-v1'


def level_counts(pairs):
    """(same color, other shape), (same shape, other color) and unrelated distractors of pairs[0]."""
    color, shape = pairs[0]
    same_color = sum(1 for c, s in pairs[1:] if c == color and s != shape)
    same_shape = sum(1 for c, s in pairs[1:] if s == shape and c != color)
    return same_color, same_shape, len(pairs) - 1 - same_color - same_shape


def reset_pairs(env):
    """(color, shape) of the objects drawn after a reset, target first."""
    env.reset()
    return [o[:2] for o in multishape_objects(env)]


@pytest.mark.parametrize('same_color,same_shape,num_distractors', [
    (0, 0, 0), (0, 0, 4), (4, 0, 4), (0, 4, 4), (2, 2, 4), (1, 0, 1), (0, 1, 2), (3, 1, 4)])
def test_level_scene(same_color, same_shape, num_distractors):
    env = make(LEVEL.format('Reach', same_color, same_shape, num_distractors, ''))
    assert (env.same_color, env.same_shape) == (same_color, same_shape)
    assert env.spec.max_episode_steps == 100
    target_shapes, first_distractor_same_color = set(), set()
    for _ in range(80):
        pairs = reset_pairs(env)
        assert pairs[0] == (env.target_color, env.target_shape)
        assert env.instruction == f"reach the {COLOR_NAMES[pairs[0][0]]} {MULTISHAPE_NAMES[pairs[0][1]]}"
        assert len(set(pairs)) == len(pairs)  # exactly one object matches the instruction
        assert level_counts(pairs) == (same_color, same_shape, num_distractors - same_color - same_shape)
        assert (env.same_color_distractors, env.same_shape_distractors) == (same_color, same_shape)
        target_shapes.add(pairs[0][1])
        if num_distractors:
            first_distractor_same_color.add(pairs[1][0] == pairs[0][0])
    assert target_shapes == set(range(len(MULTISHAPE_NAMES)))
    if 0 < same_color < num_distractors:
        assert first_distractor_same_color == {True, False}  # distractor kinds are shuffled over the sites


def test_level_info():
    env = make(LEVEL.format('Reach', 1, 2, 4, ''))
    env.reset()
    for _ in range(2):
        _, _, _, info = env.step(env.action_space.sample())
        assert (info['same_color_distractors'], info['same_shape_distractors']) == (1, 2)


@pytest.mark.parametrize('name', ['ReachMulticolor_2Distractors_Dense-v1', 'ReachRed_1Distractors_Dense-v1',
                                  'PickMulticolor_2Distractors_Dense-v1', 'StackOnto1_1Distractors_Dense-v1'])
def test_other_tasks_have_no_level(name):
    env = make(name)
    env.reset()
    _, _, _, info = env.step(env.action_space.sample())
    assert (info['same_color_distractors'], info['same_shape_distractors']) == (-1, -1)


def test_without_a_level_the_sampled_counts_are_reported():
    env = make(SHAPE.format(4))
    assert (env.same_color, env.same_shape) == (None, None)
    seen = set()
    for _ in range(30):
        counts = level_counts(reset_pairs(env))[:2]
        assert (env.same_color_distractors, env.same_shape_distractors) == counts
        assert min(counts) >= 1
        seen.add(counts)
    assert len(seen) > 1


@pytest.mark.parametrize('same_color,same_shape', [(0, 4), (3, 1), (2, 2)])
@pytest.mark.parametrize('split', ['Train', 'Val'])
def test_level_split(split, same_color, same_shape):
    env = make(LEVEL.format('Reach', same_color, same_shape, 4, f'_{split}'))
    for _ in range(30):
        pairs = reset_pairs(env)
        assert (pairs[0] in HELDOUT) == (split == 'Val')
        if split == 'Train':
            assert not set(pairs) & HELDOUT  # not even as distractors
        assert len(set(pairs)) == len(pairs)
        assert level_counts(pairs)[:2] == (same_color, same_shape)


def test_level_restricts_the_targets():
    # A training target with c same-color distractors needs c + 1 training shapes of its color. With 7 shapes every
    # color has at most 2 held out, so even 4 same-color distractors leave every training pair as a target.
    env = make(LEVEL.format('Reach', 4, 0, 4, '_Train'))
    assert set(env.target_pairs) == ALL_PAIRS - HELDOUT
    # Red keeps 2 shapes in training: enough for 1 same-color distractor, not for 2.
    heldout = [('red', shape) for shape in MULTISHAPE_NAMES[2:]]
    red = COLOR_NAMES.index('red')
    for same_color, with_red in ((1, True), (2, False)):
        env = gym.make(LEVEL.format('Reach', same_color, 0, 2, '_Train'), heldout_pairs=heldout).unwrapped
        assert any(c == red for c, _ in env.target_pairs) == with_red
    # Fewer than 1 + same_color training shapes for every color leave no target.
    with pytest.raises(ValueError, match='No target'):
        gym.make(LEVEL.format('Reach', 4, 0, 4, '_Train'),
                 heldout_pairs=[(c, sh) for c in COLOR_NAMES for sh in MULTISHAPE_NAMES[:3]])


def test_level_errors():
    with pytest.raises(gym.error.Error):  # not registered: more matching distractors than distractors
        gym.make(LEVEL.format('Reach', 2, 1, 2, ''))
    for kwargs, message in (({'same_color': 1}, 'both same_color and same_shape'),
                            ({'same_shape': 0}, 'both same_color and same_shape'),
                            ({'same_color': 2, 'same_shape': 1}, 'num_distractors'),
                            ({'same_color': -1, 'same_shape': 1}, 'num_distractors')):
        with pytest.raises(ValueError, match=message):
            gym.make(SHAPE.format(2), **kwargs)
    with pytest.raises(ValueError, match='only supported by MulticolorShape'):
        gym.make('ReachMulticolor_2Distractors_Dense-v1', same_color=1, same_shape=0)


def test_pickling_keeps_level_and_split():
    env = gym.make(LEVEL.format('Reach', 1, 2, 4, '_Val')).unwrapped
    clone = pickle.loads(pickle.dumps(env))
    assert (clone.same_color, clone.same_shape, clone.split) == (1, 2, 'val')
    assert clone.target_pairs == env.target_pairs and clone.object_pairs == env.object_pairs
    for seed in range(3):
        for e in (env, clone):
            scenarios.reset(e, seed)
        assert multishape_objects(env)[0][:2] == multishape_objects(clone)[0][:2]
        assert env.instruction == clone.instruction


def test_unstable_step_keeps_the_episode_info(monkeypatch):
    env = make(LEVEL.format('Reach', 2, 1, 4, ''))
    env.reset()
    _, _, _, before = env.step(env.action_space.sample())
    monkeypatch.setattr(fetch_env.FetchEnv, 'step', _explode)
    _, reward, done, info = env.step(env.action_space.sample())
    assert done and reward == 0.0 and info['unstable'] is True and 'dist' not in info
    assert (info['same_color_distractors'], info['same_shape_distractors']) == (2, 1)
    assert {k: info[k] for k in env.episode_info()} == {k: before[k] for k in env.episode_info()}


def _explode(self, action):
    raise backend.MujocoException('forced instability')
