"""Port only: what the tasks have beyond mujoco-py 2.1's: MulticolorShape's difficulty levels, and in Reach's info the
object that the gripper is at."""
import pickle

import gym
import numpy as np
import pytest

from mof_testlib import backend, scenarios
from fbc.envs.robotics import fetch_env
from multi_object_fetch import env as mof_env
from multi_object_fetch.language import LanguageWrapper
from multi_object_fetch.language.instructions import COLOR_NAMES, MULTISHAPE_NAMES
from test_metrics_info import (HELDOUT, SHAPE, check_step, episode_length, make, multishape_objects, run_plan,
                               site)

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

# The sites of the target, then each distractor (not taken from the env, whose order the tests check).
REACH_SITES = ['target0'] + [f'distractor{i}' for i in range(4)]
TARGET, SAME_COLOR, SAME_SHAPE, OTHER = range(4)  # Indices into env.OBJECT_KINDS.
SELECTION_KEYS = ('nearest_object', 'nearest_kind', 'nearest_dist', 'selected_object', 'selected_kind',
                  'num_objects_visited')
OBJECT_KEYS = ('object_colors', 'object_shapes')
ALL_PAIRS = {(c, s) for c in range(len(COLOR_NAMES)) for s in range(len(MULTISHAPE_NAMES))}

# Difficulty levels: C{c}S{s} has exactly c same-color and s same-shape distractors.
LEVEL = '{}MulticolorShapeC{}S{}_{}Distractors_Dense{}-v1'


def level_counts(pairs):
    """(same color, other shape), (same shape, other color) and unrelated distractors of pairs[0]."""
    color, shape = pairs[0]
    same_color = sum(1 for c, s in pairs[1:] if c == color and s != shape)
    same_shape = sum(1 for c, s in pairs[1:] if s == shape and c != color)
    return same_color, same_shape, len(pairs) - 1 - same_color - same_shape


def object_pairs(env):
    """(color, shape) of the objects drawn in a Reach env, target first."""
    return [o[:2] for o in multishape_objects(env)]


def reset_pairs(env):
    env.reset()
    return object_pairs(env)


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
        assert object_pairs(env) == object_pairs(clone)
        assert env.instruction == clone.instruction


def test_unstable_step_keeps_the_episode_info(monkeypatch):
    env = make(LEVEL.format('Reach', 2, 1, 4, ''))
    env.reset()
    _, _, _, before = env.step(env.action_space.sample())
    monkeypatch.setattr(fetch_env.FetchEnv, 'step', _explode)
    _, reward, done, info = env.step(env.action_space.sample())
    assert done and reward == 0.0 and info['unstable'] is True
    assert not set(info) & {'dist', *SELECTION_KEYS}
    assert (info['same_color_distractors'], info['same_shape_distractors']) == (2, 1)
    assert {k: info[k] for k in env.episode_info()} == {k: before[k] for k in env.episode_info()}


def _explode(self, action):
    raise backend.MujocoException('forced instability')


# Which object the gripper is at.

def move_object(env, index, pos):
    """Put a Reach object (0: the target) at a world position, as _reset_sim places it."""
    if index == 0:
        env.goal = np.array(pos)
    else:
        model, data = env.sim.model, env.sim.data
        site_id = model.site_name2id(REACH_SITES[index])
        model.site_pos[site_id] = pos - (data.site_xpos - model.site_pos)[0]
    env._render_callback()  # moves the target's site and the mesh shapes, and updates the positions


def place(env, offsets):
    """Move the objects to {index: offset from the gripper} and all others out of reach; the info after one step."""
    grip = site(env, 'robot0:grip')
    for i in range(1 + env.num_distractors):
        move_object(env, i, grip + offsets.get(i, (0, 1 + 0.2 * i, 0)))
    _, _, _, info = env.step(np.zeros(4))
    assert np.linalg.norm(site(env, 'robot0:grip') - grip) < 0.005  # the gripper stays where the objects were put
    check_step(info)
    return info


def object_kind(pairs, index):
    """Relation to the target pairs[0] of object index, from the (color, shape) pairs read from the model."""
    if index == 0:
        return TARGET
    (color, shape), (c, s) = pairs[0], pairs[index]
    assert (c, s) != (color, shape)
    return SAME_COLOR if c == color else SAME_SHAPE if s == shape else OTHER


def test_object_kinds():
    assert mof_env.OBJECT_KINDS == ('target', 'same_color', 'same_shape', 'other')


@pytest.mark.parametrize('distances, expected', [
    ([0.3, 0.1, 0.2], (1, -1)),  # nothing within the threshold
    ([0.3, 0.04, 0.2], (1, 1)),
    ([0.04, 0.02], (1, 1)),  # both within it: the nearer one, even if the other is the target
    ([0.05], (0, -1)),  # exactly at the threshold: not selected, as for success
    ([np.nextafter(0.05, 0)], (0, 0)),
    ([0.2, 0.03, 0.03], (1, 1)),  # ties go to the lower index
    ([0.03, 0.03], (0, 0)),  # so to the target first
    ([0.0, 0.0], (0, 0)),
])
def test_select_object(distances, expected):
    result = mof_env.select_object(distances, 0.05)
    assert result == expected and all(type(index) is int for index in result)


@pytest.mark.parametrize('name', ['ReachRed_2Distractors_Dense-v1', 'ReachReddest_1Distractors_Dense-v1',
                                  'ReachOdd_2Distractors_Dense-v1', 'ReachOddGroups_4Distractors_Sparse-v1',
                                  'ReachMulticolor_0Distractors_Dense-v1', 'ReachMulticolor_2Distractors_Sparse-v1',
                                  'ReachMulticolorShape_0Distractors_Dense-v1',
                                  'ReachMulticolorShape_4Distractors_Sparse-v1',
                                  'ReachMulticolorShapeC1S1_2Distractors_Dense_Val-v1'])
def test_selection_keys_and_types(name):
    env = make(name)
    env.reset()
    _, _, _, info = env.step(np.zeros(4))
    for key in SELECTION_KEYS:  # plain Python types, so that info can be written as JSON
        assert type(info[key]) is (float if key == 'nearest_dist' else int), key
    for key in OBJECT_KEYS:
        assert type(info[key]) is list and all(type(value) is int for value in info[key]), key
        assert len(info[key]) == (1 + env.num_distractors if 'Shape' in name else 0), key
    check_step(info)


@pytest.mark.parametrize('name', ['PushMulticolor_2Distractors_Dense-v1',
                                  'PickMulticolor_2Distractors_Dense-v1', 'StackOnto1_2Distractors_Dense-v1'])
def test_selection_is_reported_in_reach_only(name):
    env = make(name)
    env.reset()
    _, _, _, info = env.step(np.zeros(4))
    assert not set(info) & {*SELECTION_KEYS, *OBJECT_KEYS}


def test_reaching_a_distractor_reports_its_relation_to_the_target():
    env = make(LEVEL.format('Reach', 1, 1, 3, ''))
    kinds, shapes = set(), set()
    for _ in range(15):
        pairs = reset_pairs(env)
        for i in range(1, 4):
            info = run_plan(env, [(site(env, REACH_SITES[i]), 0.0, episode_length('Reach'))])[-1]
            assert not info['success']
            assert (info['selected_object'], info['selected_kind']) == (i, object_kind(pairs, i))
            kinds.add(info['selected_kind'])
            shapes.add(pairs[i][1])
        assert info['num_objects_visited'] >= 3
    assert kinds == {SAME_COLOR, SAME_SHAPE, OTHER} and shapes == set(range(len(MULTISHAPE_NAMES)))


def test_nothing_is_selected_away_from_the_objects():
    env = make(SHAPE.format(3))
    pairs = reset_pairs(env)
    for i in range(4):
        info = place(env, {i: (0, 0.1, 0)})
        assert (info['selected_object'], info['selected_kind'], info['num_objects_visited']) == (-1, -1, 0)
        assert (info['nearest_object'], info['nearest_kind']) == (i, object_kind(pairs, i))
        assert info['nearest_dist'] == pytest.approx(0.1, abs=0.005)


def test_nearer_of_two_objects_is_selected():
    env = make(SHAPE.format(2))
    pairs = reset_pairs(env)
    info = place(env, {0: (0.03, 0, 0), 2: (-0.015, 0, 0)})
    assert info['success']  # the target is within the threshold too, but the gripper is at the distractor
    assert (info['selected_object'], info['selected_kind']) == (2, object_kind(pairs, 2))
    assert info['num_objects_visited'] == 1  # passing near the target does not count as a visit
    info = place(env, {0: (0.015, 0, 0), 2: (-0.03, 0, 0)})
    assert info['success'] and (info['selected_object'], info['selected_kind']) == (0, TARGET)


def test_visited_objects_are_counted_once_per_episode():
    env = make(SHAPE.format(2))
    for _ in range(2):  # the count starts again in every episode
        env.reset()
        visits = [place(env, {i: (0, 0, 0)})['num_objects_visited'] for i in (-1, 1, 1, -1, 0, 1, -1, 2, -1)]
        assert visits == [0, 1, 1, 1, 2, 2, 2, 3, 3]  # -1: away from every object


def test_step_info_does_not_change_the_state():
    env = make(SHAPE.format(2))
    env.reset()
    info = place(env, {1: (0, 0, 0)})
    for _ in range(2):
        step_info = env.step_info()
        assert step_info == {key: info[key] for key in step_info} and set(SELECTION_KEYS) <= set(step_info)


@pytest.mark.parametrize('name', [SHAPE.format(4), 'ReachMulticolorShapeC1S2_4Distractors_Dense_Train-v1',
                                  'ReachMulticolorShape_0Distractors_Dense_Val-v1'])
def test_object_colors_and_shapes(name):
    env = make(name)
    env.action_space.seed(0)
    for _ in range(20):
        pairs = reset_pairs(env)
        for _ in range(3):
            _, _, _, info = env.step(env.action_space.sample())
            assert list(zip(info['object_colors'], info['object_shapes'])) == pairs
            assert pairs[0] == (info['target_color'], info['target_shape'])
            assert level_counts(pairs)[:2] == (info['same_color_distractors'], info['same_shape_distractors'])
            info['object_colors'].clear()  # the caller's copy: later steps are not affected


@pytest.mark.parametrize('name', ['ReachMulticolor_2Distractors_Dense-v1', 'ReachOdd_2Distractors_Dense-v1'])
def test_other_reach_tasks_only_tell_the_target_from_the_others(name):
    env = make(name)
    env.reset()
    for i, kind in enumerate([TARGET, OTHER, OTHER]):
        info = place(env, {i: (0, 0, 0)})
        assert (info['selected_object'], info['selected_kind']) == (i, kind)
        assert info['object_colors'] == info['object_shapes'] == []


def test_selection_passes_through_the_language_wrapper():
    env = LanguageWrapper(make(SHAPE.format(2)))
    env.reset()
    _, _, _, info = env.step(np.zeros(4))
    expected = {**env.unwrapped.step_info(), **env.unwrapped.episode_info()}
    assert {*SELECTION_KEYS, *OBJECT_KEYS} <= set(expected)
    assert {key: info[key] for key in expected} == expected
