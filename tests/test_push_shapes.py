"""Port only: Push MulticolorShape, where every block is a physical object of any of the 8 shapes but the sphere.
The flat shapes are drawn as a mesh and collide as convex pieces."""
import pickle
import xml.etree.ElementTree as ElementTree

import gym
import numpy as np
import pytest

from mof_testlib import backend, scenarios
from multi_object_fetch import env as mof_env
from multi_object_fetch.language.instructions import COLOR_NAMES, MESH_SHAPE_NAMES, MULTISHAPE_NAMES
from test_metrics_info import HELDOUT, check_step, known_failure, make, move_towards, site
from test_shape_tasks import LEVEL, level_counts

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 has no version of these tasks")

PUSH_SHAPE = 'PushMulticolorShape_{}Distractors_Dense-v1'
# Push has no spheres (ManipulateEnv.EXCLUDED_SHAPES: they roll away); its blocks have the other shapes.
PUSH_SHAPES = tuple(shape for shape in MULTISHAPE_NAMES if shape != 'sphere')
STIFF_SOLREF, DEFAULT_SOLREF = (0.004, 1), (0.02, 1)
GRIPPER_OPEN = np.array([0., 0., 0., 1.])


def body_geoms(env, name):
    return np.flatnonzero(env.sim.model.geom_bodyid == env.sim.model.body_name2id(name))


def collision_points(env, name):
    """World points spanning the colliding geometry of a block (mesh vertices, box corners, sphere poles)."""
    m, d = env.sim.model, env.sim.data
    points = []
    for g in body_geoms(env, name):
        if not m.geom_contype[g]:
            continue
        if m.geom_type[g] == backend.GEOM_MESH:
            mesh = m.geom_dataid[g]
            local = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        elif m.geom_type[g] == backend.GEOM_BOX:
            local = m.geom_size[g] * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        else:
            local = m.geom_size[g][0] * np.array([[0, 0, -1], [0, 0, 1]])
        points.append(d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(points)


def push_objects(env):
    """(color index, MULTISHAPE_NAMES index) of object0, then each distractor.

    Checks that exactly the block's shape draws and collides, with stiff contacts on the mesh pieces only, and that
    the block has that shape's mass.
    """
    m = env.sim.model
    objects = []
    for name in env.object_names:
        geoms = body_geoms(env, name)
        shown = [g for g in geoms if m.geom_rgba[g][3] == 1 and m.geom_group[g] == 0]
        colliding = [g for g in geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
        assert all(m.geom_contype[g] == m.geom_conaffinity[g] == 1 for g in colliding)
        shape = env.object_shapes[name]
        assert [m.geom_id2name(g) for g in shown] == [f'{name}:{shape}']
        if shape in MESH_SHAPE_NAMES:
            assert ({m.geom_id2name(g) for g in colliding}
                    == {f'{name}:{shape}:{k}' for k in range(len(env.shape_objects[shape][1]))})
            assert all(np.allclose(m.geom_solref[g], STIFF_SOLREF) for g in colliding)
        else:
            assert colliding == shown and np.allclose(m.geom_solref[shown[0]], DEFAULT_SOLREF)
        assert m.body_mass[m.body_name2id(name)] == pytest.approx(env.shape_inertials[shape][0])
        color = int(np.argmin(np.abs(env.colors - m.geom_rgba[shown[0]][:3]).sum(1)))
        objects.append((color, MULTISHAPE_NAMES.index(shape)))
    return objects


def make_target(shape, num_distractors=0, **kwargs):
    """An env whose target (object0) always has ``shape``: a validation split with only its pairs held out."""
    env = gym.make(PUSH_SHAPE.format(num_distractors), split='val',
                   heldout_pairs=[(color, shape) for color in COLOR_NAMES], **kwargs).unwrapped
    env.seed(0)
    return env


def built_directly(env, monkeypatch):
    """A copy of ``env``, just reset for the first time after seed 0, whose blocks are compiled as the shapes they
    have in this episode: with that shape's geoms and inertia only, and nothing to switch."""
    generate = mof_env.generate_multi_camera_xml
    # Compiled with their own inertia MuJoCo takes these for "simple" bodies: correct, but calculated in another way,
    # and in a push the rounding grows to centimeters. So they get it after compiling, like the switched blocks;
    # test_every_shape_moves_like_a_body_compiled_with_its_inertia covers it.
    centered = ('sphere', 'cube', 'triangle')

    def with_current_shapes(*args, **kwargs):
        root = ElementTree.fromstring(generate(*args, **kwargs).strip())
        for name, shape in env.object_shapes.items():
            body = root.find(f".//body[@name='{name}']")
            for geom in body.findall('geom'):
                if geom.get('name').split(':')[1] != shape:
                    body.remove(geom)
            if shape not in centered:
                for key, value in zip(('mass', 'pos', 'quat', 'diaginertia'), env.shape_inertials[shape]):
                    body.find('inertial').set(key, ' '.join(repr(float(v)) for v in np.atleast_1d(value)))
        return ElementTree.tostring(root, encoding='unicode')

    def set_inertia(self, name, _):
        shape, model = env.object_shapes[name], self.sim.model
        if shape in centered:
            body = model.body_name2id(name)
            (model.body_mass[body], model.body_ipos[body], model.body_iquat[body],
             model.body_inertia[body]) = env.shape_inertials[shape]

    with monkeypatch.context() as patch:
        patch.setattr(mof_env, 'generate_multi_camera_xml', with_current_shapes)
        patch.setattr(mof_env.ManipulateEnv, '_take_shape', set_inertia)
        direct = pickle.loads(pickle.dumps(env))
        direct.seed(0)
        direct.reset()
    assert direct.object_shapes == env.object_shapes and direct.sim.model.ngeom < env.sim.model.ngeom
    # Construction settled the switchable blocks as cubes, these as their shapes: continue from the same state.
    direct.sim.set_state(env.sim.get_state())
    for field in ('mocap_pos', 'mocap_quat', 'ctrl', 'qacc_warmstart'):
        getattr(direct.sim.data, field)[:] = getattr(env.sim.data, field)
    direct.sim.forward()
    return direct


def object_contacts(env):
    """Names of the blocks' geoms that touch anything now."""
    names = {env.sim.model.geom_id2name(g) for contact in backend.contacts(env.sim) for g in contact['pair']}
    return {name for name in names if name is not None and name.startswith('object')}


@pytest.mark.parametrize('num_distractors', [0, 1, 2, 4])
def test_scene(num_distractors):
    env = make(PUSH_SHAPE.format(num_distractors))
    assert env.spec.max_episode_steps == 200
    target_shapes = set()
    for _ in range(80):
        env.reset()
        pairs = push_objects(env)
        color, shape = pairs[0]
        assert (color, shape) == (env.target_color, env.target_shape)
        assert env.instruction == f"push the {COLOR_NAMES[color]} {MULTISHAPE_NAMES[shape]}"
        assert len(set(pairs)) == len(pairs)  # the instruction names exactly one object
        assert all(MULTISHAPE_NAMES[s] in PUSH_SHAPES for _, s in pairs)
        assert level_counts(pairs)[:2] == (env.same_color_distractors, env.same_shape_distractors)
        if num_distractors >= 1:
            assert env.same_color_distractors >= 1
        if num_distractors >= 2:
            assert env.same_shape_distractors >= 1
        for name in env.object_names:
            # Lying flat on the table: upright z axis, lowest point on the table top.
            assert env.sim.data.get_body_xmat(name)[2, 2] == pytest.approx(1)
            assert collision_points(env, name)[:, 2].min() == pytest.approx(env.table_top, abs=1e-4)
        # The goal is where object0's center is when it rests on the table.
        assert env.goal[2] == pytest.approx(site(env, 'object0')[2])
        target_shapes.add(MULTISHAPE_NAMES[shape])
    assert target_shapes == set(PUSH_SHAPES)


@pytest.mark.parametrize('zero_object_velocities', [True, False])
def test_a_reset_puts_every_object_on_the_table_at_rest(zero_object_velocities):
    """The objects are parked beside the table while the reset places them, and the reset recomputes the model's
    constants; neither may show afterwards."""
    env = gym.make(PUSH_SHAPE.format(4), zero_object_velocities=zero_object_velocities).unwrapped
    env.seed(0)
    m, d = env.sim.model, env.sim.data
    table = m.geom_name2id('table0')
    weld, robot = m.eq_data.copy(), None
    for _ in range(20):
        env.reset()
        np.testing.assert_array_equal(m.eq_data, weld)  # the gripper's weld to its mocap target
        qpos = env.sim.get_state().qpos[:-7 * len(env.object_names)].copy()
        robot = qpos if robot is None else robot
        np.testing.assert_array_equal(qpos, robot)  # every episode starts from the same arm pose
        for name in env.object_names:
            np.testing.assert_array_equal(d.get_joint_qvel(f'{name}:joint'), np.zeros(6))
            assert (np.abs(site(env, name) - d.geom_xpos[table])[:2] < m.geom_size[table][:2]).all()
        positions = [site(env, name)[:2] for name in env.object_names]
        distances = [np.linalg.norm(a - b) for i, a in enumerate(positions) for b in positions[:i]]
        assert min(distances) >= 2 * np.sqrt(2) * env.object_size
        env.step(env.action_space.sample())


def test_masses_follow_the_volume():
    """The density of the 2 kg block for every shape."""
    env = make(PUSH_SHAPE.format(0))
    mass = {shape: env.shape_inertials[shape][0] for shape in MULTISHAPE_NAMES}
    assert mass['cube'] == pytest.approx(2)
    assert mass['sphere'] == pytest.approx(2 * np.pi / 6, rel=1e-3)
    assert mass['moon'] < mass['star'] < mass['pentagon'] < mass['cube']
    # The circle collides as a 64-gon prism of the full thickness (2 x 0.858), the block as a 2 x 2 x 2 cube.
    assert mass['circle'] == pytest.approx(2 * 32 * np.sin(2 * np.pi / 64) * 1.716 / 8, rel=1e-3)
    assert mass['triangle'] < mass['pentagon'] < mass['circle'] < mass['cube']
    # The heart collides as two convex halves, of the same thickness, split at its axis.
    assert mass['triangle'] < mass['heart'] < mass['pentagon']


@pytest.mark.parametrize('shape', PUSH_SHAPES)
def test_every_shape_moves_like_a_body_compiled_with_its_inertia(shape):
    """MuJoCo classes bodies with a centered mass as "simple" when it compiles them and then takes their mass matrix
    for diagonal, which is wrong for a moon, star or pentagon."""
    from fbc.envs.robotics import mujoco_compat
    env = make_target(shape)
    env.reset()

    def text(values):
        return ' '.join(repr(float(v)) for v in np.atleast_1d(values))

    mass, ipos, iquat, inertia = env.shape_inertials[shape]
    alone = mujoco_compat.MjSim(mujoco_compat.load_model_from_xml(
        f'<mujoco><option timestep="{env.sim.model.opt.timestep}"/><worldbody><body name="object0">'
        f'<joint name="object0:joint" type="free" damping="0.01"/><inertial pos="{text(ipos)}" quat="{text(iquat)}" '
        f'mass="{text(mass)}" diaginertia="{text(inertia)}"/></body></worldbody></mujoco>'), nsubsteps=env.sim.nsubsteps)
    turned = np.array([0.7, 0.3, -0.5, 0.4])
    for sim in (env.sim, alone):  # turned, spinning, in the air
        sim.data.set_joint_qpos('object0:joint', np.r_[1.3, 0.75, 1.5, turned / np.linalg.norm(turned)])
        sim.data.set_joint_qvel('object0:joint', [0.1, -0.2, 0.3, 4, -5, 6])
        sim.forward()
    start = env.sim.model.get_joint_qvel_addr('object0:joint')[0]
    np.testing.assert_allclose(backend.mass_matrix(env.sim)[start:start + 6, start:start + 6],
                               backend.mass_matrix(alone), atol=1e-12)
    for _ in range(5):
        env.sim.step()
        alone.step()
    np.testing.assert_allclose(env.sim.data.get_joint_qpos('object0:joint'), alone.data.get_joint_qpos('object0:joint'),
                               atol=1e-9)


def test_other_tasks_keep_plain_blocks():
    env = make('PushMulticolor_2Distractors_Dense-v1')
    env.reset()
    m = env.sim.model
    shape_env = make(PUSH_SHAPE.format(2))
    # A visual mesh and the convex pieces of each mesh shape.
    shape_meshes = sum(1 + len(pieces) for _, pieces in shape_env.shape_objects.values())
    assert env.object_shapes == {} and m.nmesh == shape_env.sim.model.nmesh - shape_meshes
    for name in env.object_names:
        assert np.allclose(m.geom_solref[m.geom_name2id(name)], DEFAULT_SOLREF)


@known_failure('push_shapes_rest')
def test_objects_stay_where_they_are():
    env = make(PUSH_SHAPE.format(4))
    for _ in range(30):
        env.reset()
        start = {name: site(env, name) for name in env.object_names}
        for _ in range(10):
            _, _, _, info = env.step(GRIPPER_OPEN)
            check_step(info)
        for name in env.object_names:
            assert np.linalg.norm(site(env, name) - start[name]) < 0.01, (name, env.object_shapes[name])


def push_to_goal(env, steps):
    """Closed-loop pushing with the closed fingers: from behind object0 (as seen from the goal), toward the goal.
    Goes back behind the object whenever it slips off the pushing line. Yields the info of every step."""
    low, high = env.table_top + 0.045, env.table_top + 0.15
    reach = np.sqrt(2) * env.object_size + 0.03  # fingertips this far behind the center clear every shape
    pushing = False
    for _ in range(steps):
        obj, grip = site(env, 'object0'), site(env, 'robot0:grip')
        u = env.goal[:2] - obj[:2]
        u /= max(np.linalg.norm(u), 1e-6)
        behind = np.append(obj[:2] - u * reach, low)
        to_obj = obj[:2] - grip[:2]
        if pushing and (to_obj @ u < 0 or abs(to_obj @ [-u[1], u[0]]) > 0.015):
            pushing = False  # slipped off the line
        off_line = np.linalg.norm(grip[:2] - behind[:2])
        if pushing:
            target = np.append(obj[:2] + u * 0.05, low)
        elif off_line > 0.01:
            above = behind[:2] if grip[2] > high - 0.03 or off_line < 0.03 else grip[:2]
            target = np.append(above, high)
        else:
            target = behind
            pushing = abs(grip[2] - low) < 0.01
        _, _, _, info = env.step(move_towards(env, target, 1.0))
        check_step(info)
        yield info
        if info['success']:
            return


@pytest.mark.parametrize('yaw,side', [(0.4, 0.015), (2.0, -0.015)])
@pytest.mark.parametrize('shape', PUSH_SHAPES)
def test_pushing_a_shape_equals_pushing_a_block_built_as_it(shape, yaw, side, monkeypatch):
    """The blocks have the geoms of all shapes, and a reset switches one of them on and sets the inertia. In contact
    with the table, the fingers and another block they must move as if they had been built with that shape."""
    env = make_target(shape, num_distractors=1)
    env.reset()
    # At rest a block touches the table to within float32 rounding of its mesh (+-1e-9 m), and whether MuJoCo counts
    # that as contact can differ between the two models (it did for the heart). 1e-8 m into the table they agree.
    height = {name: site(env, name)[2] - 1e-8 for name in env.object_names}

    def put(name, x, y, angle):
        env.sim.data.set_joint_qpos(f'{name}:joint',
                                    [x, y, height[name], np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        env.sim.data.set_joint_qvel(f'{name}:joint', np.zeros(6))
        env.sim.forward()

    # Lower the fingers with the blocks out of the way, then put object0 in front of them, off the pushing line so
    # that it turns, and object1 behind it.
    put('object0', 1.5, 1.05, 0)
    put('object1', 1.5, 0.45, 0)
    for _ in range(30):
        env.step(move_towards(env, np.array([1.15, 0.75, env.table_top + 0.04]), 1.0))
    x, y = site(env, 'robot0:grip')[:2]
    put('object0', x + 0.09, y + side, yaw)
    put('object1', x + 0.22, y + side, 1.0)
    direct = built_directly(env, monkeypatch)

    start = {name: site(env, name) for name in env.object_names}
    for step in range(25):
        for e in (env, direct):
            e.step(np.array([0.2, 0, 0, 0]))
        np.testing.assert_allclose(env.sim.get_state().qpos, direct.sim.get_state().qpos, rtol=0, atol=1e-9,
                                   err_msg=f'step {step}, {env.object_shapes}')
    moved = {name: np.linalg.norm(site(env, name) - start[name]) for name in env.object_names}
    assert moved['object0'] > 0.05 and moved['object1'] > 0.01, moved


@pytest.mark.parametrize('shape', PUSH_SHAPES)
def test_every_shape_rests_and_can_be_pushed(shape):
    env = make_target(shape)
    pushed, own_geoms = 0, set()
    for _ in range(4):
        env.reset()
        assert env.object_shapes == {'object0': shape}
        start = site(env, 'object0')
        for _ in range(5):
            _, _, _, info = env.step(GRIPPER_OPEN)
        assert 'table0' in info['object_contacts'] and not info['lifted']
        assert np.linalg.norm(site(env, 'object0') - start) < 0.005
        for info in push_to_goal(env, 200):
            own_geoms |= object_contacts(env)
            assert not (info['grasped'] or info['held'])
        pushed += info['success']
    assert pushed >= 2, f"{pushed} of 4 pushes reach the goal"
    # Only the pieces of its own shape ever touch anything: not the hidden shapes, not the drawn mesh.
    prefix = f'object0:{shape}'
    assert own_geoms and all(name.startswith(prefix) for name in own_geoms)
    assert (prefix in own_geoms) == (shape not in MESH_SHAPE_NAMES)


@pytest.mark.parametrize('shape', PUSH_SHAPES)
def test_a_shape_fits_between_the_fingers(shape):
    """Turned any way, also a triangle, whose center is not in the middle of its width."""
    env = make_target(shape)
    env.reset()
    data, model = env.sim.data, env.sim.model
    left, right = (model.geom_name2id(name) for name in env.FINGERS)

    def set_opening(q):
        for side in 'lr':
            data.set_joint_qpos(f'robot0:{side}_gripper_finger_joint', q)
        env.sim.forward()

    def put(yaw, position):
        data.set_joint_qpos('object0:joint', np.r_[position, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        env.sim.forward()

    tried = 0
    for yaw in np.radians(np.arange(0, 360, 15)):
        set_opening(0.03)
        gap = env._grasp_geometry()['finger_gap']
        between = (data.geom_xpos[left] + data.geom_xpos[right]) / 2
        axis = data.geom_xpos[left] - data.geom_xpos[right]
        axis /= np.linalg.norm(axis)
        put(yaw, between)
        along = (collision_points(env, 'object0') - between) @ axis
        width = np.ptp(along)
        if width > 0.1:
            continue  # wider than the gripper opens
        tried += 1
        middle = between - axis * (along.max() + along.min()) / 2
        set_opening(0.03 + (width - gap) / 2)
        put(yaw, middle)
        geometry = env._grasp_geometry()
        assert geometry['object_width'] == pytest.approx(width, abs=2e-3)
        assert geometry['grasp_center_offset'] == pytest.approx(0, abs=1e-3)
        assert geometry['grasped_geometric'], np.degrees(yaw)
        put(yaw, middle + 0.015 * axis)
        assert not env._grasp_geometry()['grasped_geometric']
    assert tried >= 4


def test_random_actions_never_make_an_episode_unstable():
    env = make(PUSH_SHAPE.format(4))
    env.action_space.seed(0)
    for _ in range(10):
        env.reset()
        for _ in range(200):
            _, _, done, info = env.step(env.action_space.sample())
            assert not info['unstable'] and not done


@pytest.mark.parametrize('same_color,same_shape', [(2, 1), (0, 2), (3, 0)])
def test_level(same_color, same_shape):
    env = make(LEVEL.format('Push', same_color, same_shape, 3, ''))
    for _ in range(10):
        env.reset()
        pairs = push_objects(env)
        assert len(set(pairs)) == len(pairs)
        assert level_counts(pairs) == (same_color, same_shape, 3 - same_color - same_shape)
    _, _, _, info = env.step(GRIPPER_OPEN)
    assert (info['same_color_distractors'], info['same_shape_distractors']) == (same_color, same_shape)


@pytest.mark.parametrize('split', ['Train', 'Val'])
def test_split(split):
    env = make(f'PushMulticolorShape_4Distractors_Dense_{split}-v1')
    for _ in range(30):
        env.reset()
        pairs = push_objects(env)
        assert (pairs[0] in HELDOUT) == (split == 'Val')
        if split == 'Train':
            assert not set(pairs) & HELDOUT


@pytest.mark.parametrize('name', [
    PUSH_SHAPE.format(4), 'PushMulticolorShape_4Distractors_Dense_Train-v1',
    'PushMulticolorShape_4Distractors_Dense_Val-v1', 'PushMulticolorShapeC0S4_4Distractors_Dense-v1',
    'PushMulticolorShapeC4S0_4Distractors_Dense_Train-v1', 'PushMulticolorShapeC2S2_4Distractors_Dense_Val-v1'])
def test_no_spheres(name):
    env = make(name)
    assert env.EXCLUDED_SHAPES == ('sphere',)
    shapes = {MULTISHAPE_NAMES[s] for _, s in env.target_pairs} | {MULTISHAPE_NAMES[s] for _, s in env.object_pairs}
    assert shapes == set(PUSH_SHAPES)
    for _ in range(10):
        env.reset()
        assert all(MULTISHAPE_NAMES[s] in PUSH_SHAPES for _, s in push_objects(env))
    # Reach keeps them.
    assert 'sphere' in {MULTISHAPE_NAMES[s] for _, s in make(name.replace('Push', 'Reach')).target_pairs}


def test_errors():
    for kwargs, message in (({'split': 'test'}, 'Invalid split'), ({'same_color': 1}, 'both same_color'),
                            ({'same_color': 2, 'same_shape': 1}, 'num_distractors')):
        with pytest.raises(ValueError, match=message):
            gym.make(PUSH_SHAPE.format(2), **kwargs)
    with pytest.raises(ValueError, match='only supported by MulticolorShape'):
        gym.make('PushMulticolor_2Distractors_Dense-v1', split='train')
    with pytest.raises(gym.error.Error):
        gym.make('PickMulticolorShape_2Distractors_Dense-v1')
    # There are no instructions to pick up shapes.
    with pytest.raises(ValueError, match='MulticolorShape'):
        gym.make('PickMulticolor_2Distractors_Dense-v1', task='MulticolorShape')


def test_pickling_keeps_level_and_split():
    env = gym.make(LEVEL.format('Push', 1, 1, 3, '_Train'), zero_object_velocities=False).unwrapped
    clone = pickle.loads(pickle.dumps(env))
    assert (clone.same_color, clone.same_shape, clone.split, clone.zero_object_velocities) == (1, 1, 'train', False)
    for seed in range(3):
        obs, obs_clone = (scenarios.reset(e, seed) for e in (env, clone))
        assert push_objects(env) == push_objects(clone) and env.instruction == clone.instruction
        np.testing.assert_array_equal(obs['observation'], obs_clone['observation'])
