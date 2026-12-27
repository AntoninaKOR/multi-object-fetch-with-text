"""Port only: when a MulticolorShape object counts as grasped, held and placed. No registered task can grasp one yet
(Push blocks the gripper), so these tests open the gripper of the Push task."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from mof_testlib import backend
from multi_object_fetch.env import ManipulateEnv
from multi_object_fetch.language.instructions import MULTISHAPE_NAMES
from test_metrics_info import FINGERS, air_goal, pick_plan, reset_until, run_plan, set_object, site, table_goal
from test_push_shapes import collision_points, make_target

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

OPEN, CLOSED = 1.0, -1.0
# In standard and exact physics the other shapes often slip out of the fingers.
EASY_SHAPES = ('sphere', 'cube', 'pentagon', 'circle')


def make_pick(shape):
    return make_target(shape, block_gripper=False, target_in_the_air=True)


def grasp_point(env):
    """The middle of object0 between the fingers, which close along y."""
    point, y = site(env, 'object0'), collision_points(env, 'object0')[:, 1]
    point[1] = (y.max() + y.min()) / 2
    return point


def lift_plan(point):
    return pick_plan(point, point)[:3] + [(point + [0, 0, 0.2], CLOSED, 25)]


def carried(infos):
    """For each step, whether the fingers alone carry object0, judged without the flags: for 10 steps it has been in
    the air, touching both fingers and nothing else, and moved with the gripper."""
    up = np.array([i['object_lift'] > 0.05 and set(i['object_contacts']) == FINGERS for i in infos])
    with_gripper = np.abs(np.diff([i['grip_object_dist'] for i in infos], prepend=np.inf)) < 0.005
    return [k >= 9 and (up & with_gripper)[k - 9:k + 1].all() for k in range(len(infos))]


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_a_carried_shape_is_held(shape):
    env = make_pick(shape)
    carries, steps = 0, []
    for yaw in np.radians(np.arange(0, 360, 15)):
        env.reset()
        set_object(env, 'object0', yaw=yaw)
        point = grasp_point(env)
        infos = run_plan(env, lift_plan(point) + [(point + [0, 0.08, 0.2], CLOSED, 15)])
        while_carried = [i for i, c in zip(infos, carried(infos)) if c]
        carries += bool(while_carried)
        steps += while_carried
    held = np.mean([i['grasped'] and i['held'] for i in steps])
    if backend.PHYSICS == 'native':
        assert carries >= 20 and held == 1, (carries, held)
        if shape in ('sphere', 'star', 'moon', 'triangle'):
            # Grasps that the rule for blocks misses.
            assert any(abs(i['finger_gap'] - i['object_width']) > env.GRASP_GAP_TOLERANCE for i in steps)
    else:  # a slipping shape can turn between the fingers for a step
        assert carries >= (20 if shape in EASY_SHAPES else 5) and held > 0.99, (carries, held)


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES if backend.PHYSICS == 'native' else EASY_SHAPES)
def test_placed_in_the_air_and_on_the_table(shape):
    env = make_pick(shape)
    in_the_air = on_the_table = 0
    for _ in range(4):
        reset_until(env, air_goal)
        run_plan(env, lift_plan(grasp_point(env)))
        in_the_hand = site(env, 'object0') - site(env, 'robot0:grip')  # the moon shifts when the fingers close
        infos = run_plan(env, [(env.goal - in_the_hand, CLOSED, 40)])
        if carried(infos)[-1] and infos[-1]['success']:
            in_the_air += 1
            assert infos[-1]['held'] and infos[-1]['placed']

        reset_until(env, table_goal)
        point = grasp_point(env)
        over = env.goal + point - site(env, 'object0') + [0, 0, 0.005]
        lifting = run_plan(env, lift_plan(point))
        lowered = run_plan(env, [(over + [0, 0, 0.1], CLOSED, 30), (over, CLOSED, 20)])
        released = run_plan(env, [(over, OPEN, 5), (over + [0, 0, 0.15], OPEN, 15)])
        if carried(lifting)[-1] and lowered[-1]['success'] and lowered[-1]['grasped'] and released[-1]['success']:
            on_the_table += 1
            assert not lowered[-1]['placed']
            assert not released[-1]['grasped']
            # In standard and exact physics some shapes tremble on the table, faster than PLACED_SPEED.
            if backend.PHYSICS == 'native' or released[-1]['object_speed'] < env.PLACED_SPEED:
                assert released[-1]['placed']
    assert in_the_air >= 2 and on_the_table >= 2, (in_the_air, on_the_table)


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_a_dropped_shape_is_lifted_but_not_held(shape):
    env = make_pick(shape)
    env.reset()
    point = grasp_point(env)
    infos = run_plan(env, lift_plan(point))
    if not carried(infos)[-1]:
        assert backend.PHYSICS != 'native' and shape not in EASY_SHAPES
        pytest.skip(f"{backend.PHYSICS} physics: the {shape} slips out of the fingers")
    dropped = run_plan(env, [(point + [0, 0, 0.2], OPEN, 20)])
    falling = [i for i in dropped if i['lifted'] and not FINGERS & set(i['object_contacts'])]
    assert falling and not any(i['grasped'] or i['held'] for i in falling)
    assert not (dropped[-1]['lifted'] or dropped[-1]['grasped'] or dropped[-1]['held'])


def both_touch(infos):
    return [i for i in infos if FINGERS.issubset(i['object_contacts'])]


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_pushing_with_closed_fingers_is_not_a_grasp(shape):
    """From two sides, on and off the middle, any side first: at 45 degrees a cube's corner points at the slit
    between the fingers and wedges into it."""
    env = make_pick(shape)
    touching = []
    for yaw in np.radians([*range(0, 360, 30), 45]):
        for direction in (-1, 1):
            for side in (0, 0.005, 0.02):
                env.reset()
                set_object(env, 'object0', yaw=yaw)
                start = site(env, 'object0') + [0, side, 0.005]
                behind = start - [0.12 * direction, 0, 0]
                infos = run_plan(env, [(behind + [0, 0, 0.15], CLOSED, 20), (behind, CLOSED, 12),
                                       (start + [0.05 * direction, 0, 0], CLOSED, 20)])
                assert not any(i['grasped'] or i['held'] for i in infos), (np.degrees(yaw), direction, side)
                touching += both_touch(infos)
    assert len(touching) >= 10


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_pushing_with_half_open_fingers_is_not_held(shape):
    """A corner between the fingers may count as grasped, but on the table never as held or placed."""
    env = make_pick(shape)
    touching = []
    for yaw in np.radians(np.arange(0, 360, 30)):
        for closing in (3, 7):  # steps
            env.reset()
            set_object(env, 'object0', yaw=yaw)
            start = site(env, 'object0') + [0, 0, 0.005]
            behind = start - [0.12, 0, 0]
            infos = run_plan(env, [(behind + [0, 0, 0.15], OPEN, 20), (behind, OPEN, 12), (behind, CLOSED, closing),
                                   (start + [0.05, 0, 0], 0, 20)])
            assert not any(i['held'] or (i['grasped'] and i['placed']) for i in infos), (np.degrees(yaw), closing)
            touching += both_touch(infos)
    assert touching


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_pressing_from_above_is_not_a_grasp(shape):
    """The star's convex pieces meet under the fingers and make sideways contacts there, just out of touch."""
    env = make_pick(shape)
    touching = []
    for yaw in np.radians(np.arange(0, 360, 30)):
        env.reset()
        set_object(env, 'object0', yaw=yaw)
        obj = site(env, 'object0')
        infos = run_plan(env, [(obj + [0, 0, 0.15], CLOSED, 25), (obj + [0, 0, 0.02], CLOSED, 12)])
        assert not any(i['grasped'] or i['held'] for i in infos), np.degrees(yaw)
        touching += both_touch(infos)
    assert len(touching) >= 10


@pytest.mark.parametrize('shape', MULTISHAPE_NAMES)
def test_open_fingers_are_not_a_grasp(shape):
    """Around the object without touching it, then touching it with one finger."""
    env = make_pick(shape)
    env.reset()
    set_object(env, 'object0', yaw=0)  # a cube turned by 45 degrees is wider than the open gripper
    point = grasp_point(env)
    around = run_plan(env, lift_plan(point)[:2])
    assert not FINGERS & set(around[-1]['object_contacts'])
    one = run_plan(env, [(point + [0, 0.06, 0], OPEN, 10)])
    assert any(len(FINGERS & set(i['object_contacts'])) == 1 for i in one)
    assert not any(i['grasped'] or i['grasped_geometric'] or i['held'] for i in around + one if not both_touch([i]))


def test_a_pickled_env_reports_the_same():
    env = make_pick('sphere')
    flags = []
    for e in (env, pickle.loads(pickle.dumps(env))):
        e.seed(3)
        e.reset()
        infos = run_plan(e, lift_plan(grasp_point(e)))
        flags.append([(i['grasped'], i['held'], i['lifted']) for i in infos])
    assert flags[0] == flags[1] and flags[0][-1] == (True, True, True)


# The rule itself, with made-up contacts. The left finger is at y = +1 and the right one at y = -1.
TABLE, LEFT, RIGHT, OBJECT, PIECE = range(5)
DIAGONAL = np.sqrt(0.5)


@pytest.mark.parametrize('contacts, squeezed', [
    ([(LEFT, OBJECT, [0, -1, 0], 0), (RIGHT, OBJECT, [0, 1, 0], 0)], True),
    ([(OBJECT, LEFT, [0, 1, 0], 0), (RIGHT, PIECE, [0, 1, 0], 0)], True),  # a normal points to the second geom
    ([(LEFT, OBJECT, [0.5, -0.87, 0], 0), (RIGHT, OBJECT, [0, 1, 0], 0)], True),  # a triangle's side
    ([(LEFT, OBJECT, [0, 1, 0], 0), (RIGHT, OBJECT, [0, -1, 0], 0)], False),  # the object is around the fingers
    ([(LEFT, OBJECT, [1, 0, 0], 0), (RIGHT, OBJECT, [1, 0, 0], 0)], False),  # a push
    ([(LEFT, OBJECT, [DIAGONAL, -DIAGONAL, 0], 0), (RIGHT, OBJECT, [DIAGONAL, DIAGONAL, 0], 0)], False),  # a wedge
    ([(LEFT, OBJECT, [0, -1, 0], 0)], False),
    ([(LEFT, OBJECT, [0, -1, 0], 0), (RIGHT, TABLE, [0, 1, 0], 0)], False),
    ([(LEFT, OBJECT, [0, -1, 0], 0), (OBJECT, TABLE, [0, 1, 0], 0)], False),
    ([], False),
    # the deepest contact of a finger decides
    ([(LEFT, OBJECT, [0, -1, 0], 6e-4), (LEFT, PIECE, [0, 0, -1], -1e-4), (RIGHT, OBJECT, [0, 1, 0], 0)], False),
    ([(LEFT, OBJECT, [0, -1, 0], -6e-4), (LEFT, PIECE, [0, 0, -1], 1e-4), (RIGHT, OBJECT, [0, 1, 0], 0)], True),
])
def test_squeezed_by_the_fingers(contacts, squeezed):
    model = SimpleNamespace(geom_bodyid=np.array([0, 1, 2, 3, 3]), body_name2id={'object0': 3}.get)
    contact = SimpleNamespace(geom=np.array([c[:2] for c in contacts], dtype=int).reshape(-1, 2),
                              frame=np.array([[*c[2], *[0] * 6] for c in contacts], dtype=float).reshape(-1, 9),
                              dist=np.array([c[3] for c in contacts], dtype=float))
    env = SimpleNamespace(sim=SimpleNamespace(model=model, data=SimpleNamespace(contact=contact)),
                          GRASP_OPPOSITION=ManipulateEnv.GRASP_OPPOSITION)
    assert ManipulateEnv._squeezed_by_fingers(env, LEFT, RIGHT, np.array([0., 1., 0.])) is squeezed
