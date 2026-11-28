"""Fetch robot base environments on MuJoCo 4 (multi_object_fetch.sim).

Ported from fetch-block-construction's robot_env.py, fetch_env.py, utils.py and rotations.py (gym robotics, MIT),
which ran on mujoco_py: the same control (mocap-welded gripper, 20 substeps per step), observations and rewards.
"""
import copy
import os

import gym
import numpy as np
from gym import spaces
from gym.utils import seeding

from multi_object_fetch.sim import MjSim, load_model_from_path

_EPS4 = np.finfo(np.float64).eps * 4.0


def mat2euler(mat):
    """Rotation matrix to Euler angles (gym robotics' rotations.mat2euler)."""
    mat = np.asarray(mat, dtype=np.float64)
    assert mat.shape[-2:] == (3, 3), "Invalid shape matrix {}".format(mat)
    cy = np.sqrt(mat[..., 2, 2] * mat[..., 2, 2] + mat[..., 1, 2] * mat[..., 1, 2])
    condition = cy > _EPS4
    euler = np.empty(mat.shape[:-1], dtype=np.float64)
    euler[..., 2] = np.where(condition, -np.arctan2(mat[..., 0, 1], mat[..., 0, 0]),
                             -np.arctan2(-mat[..., 1, 0], mat[..., 1, 1]))
    euler[..., 1] = np.where(condition, -np.arctan2(-mat[..., 0, 2], cy), -np.arctan2(-mat[..., 0, 2], cy))
    euler[..., 0] = np.where(condition, -np.arctan2(mat[..., 1, 2], mat[..., 2, 2]), 0.0)
    return euler


def goal_distance(goal_a, goal_b):
    assert goal_a.shape == goal_b.shape
    return np.linalg.norm(goal_a - goal_b, axis=-1)


def ctrl_set_action(sim, action):
    """Position actuators get a target relative to the current qpos; others get the action (after the mocap part)."""
    if sim.model.nmocap > 0:
        _, action = np.split(action, (sim.model.nmocap * 7,))
    for i in range(action.shape[0]):
        if sim.model.actuator_biastype[i] == 0:
            sim.data.ctrl[i] = action[i]
        else:
            idx = sim.model.jnt_qposadr[sim.model.actuator_trnid[i, 0]]
            sim.data.ctrl[i] = sim.data.qpos[idx] + action[i]


def mocap_set_action(sim, action):
    """Move each mocap body by the action's position and quaternion deltas, from the pose of the body it is welded
    to; the weld constraint then pulls that body after it."""
    if sim.model.nmocap > 0:
        action, _ = np.split(action, (sim.model.nmocap * 7,))
        action = action.reshape(sim.model.nmocap, 7)
        reset_mocap2body_xpos(sim)
        sim.data.mocap_pos[:] = sim.data.mocap_pos + action[:, :3]
        sim.data.mocap_quat[:] = sim.data.mocap_quat + action[:, 3:]


def reset_mocap_welds(sim):
    """Weld each mocap body to its body with no offset. MuJoCo 4 weld data: anchor (0:3), relative position (3:6),
    relative quaternion (6:10), torque scale (10); MuJoCo 2.1's was the relative position and quaternion (0:7)."""
    import mujoco
    if sim.model.nmocap > 0:
        for i in range(sim.model.neq):
            if sim.model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
                sim.model.eq_data[i, 3:10] = [0., 0., 0., 1., 0., 0., 0.]
    sim.forward()


def reset_mocap2body_xpos(sim):
    """Put each mocap body at the pose of the body it is welded to."""
    import mujoco
    m, d = sim.model, sim.data
    for eq_type, obj1, obj2 in zip(m.eq_type, m.eq_obj1id, m.eq_obj2id):
        if eq_type != mujoco.mjtEq.mjEQ_WELD:
            continue
        mocap = m.body_mocapid[obj1]
        body = obj2
        if mocap == -1:
            mocap, body = m.body_mocapid[obj2], obj1
        assert mocap != -1
        d.mocap_pos[mocap][:] = d.xpos[body]
        d.mocap_quat[mocap][:] = d.xquat[body]


class RobotEnv(gym.Env):
    """Goal-based robot env on a MuJoCo model (old gym API: reset() -> obs, step() -> obs, reward, done, info)."""

    def __init__(self, model_path, initial_qpos, n_actions, n_substeps, render_size):
        if not os.path.exists(model_path):
            raise IOError('File {} does not exist'.format(model_path))
        model = load_model_from_path(model_path, compile_colliding=self._compile_colliding)
        self.sim = MjSim(model, nsubsteps=n_substeps)

        # Hide the mocap bodies' geoms.
        for body, mocap in enumerate(self.sim.model.body_mocapid):
            if mocap != -1:
                for geom, geom_body in enumerate(self.sim.model.geom_bodyid):
                    if geom_body == body:
                        self.sim.model.geom_rgba[geom, 3] = 0

        self.viewer = None
        self.metadata = {
            'render.modes': ['rgb_array'],
            'video.frames_per_second': int(np.round(1.0 / self.dt))
        }

        self.seed()
        self._env_setup(initial_qpos=initial_qpos)
        self.initial_state = copy.deepcopy(self.sim.get_state())

        self.goal = self._sample_goal()
        obs = self._get_obs()
        self.action_space = spaces.Box(-1., 1., shape=(n_actions,), dtype='float32')
        if "dict" in self.obs_type:
            self.observation_space = spaces.Dict(dict(
                desired_goal=spaces.Box(-np.inf, np.inf, shape=obs['achieved_goal'].shape, dtype='float32'),
                achieved_goal=spaces.Box(-np.inf, np.inf, shape=obs['achieved_goal'].shape, dtype='float32'),
                observation=spaces.Box(-np.inf, np.inf, shape=obs['observation'].shape, dtype='float32'),
            ))
        elif self.obs_type == "np":
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype='float32')
        else:
            raise ValueError("Obs_type not recognized")
        self.render_size = render_size

    @staticmethod
    def _compile_colliding(geom_name):
        """Non-colliding geoms the env may switch on at runtime (see sim.load_model_from_path)."""
        return False

    @property
    def dt(self):
        return self.sim.model.opt.timestep * self.sim.nsubsteps

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._set_action(action)
        self.sim.step()
        self._step_callback()
        obs = self._get_obs()
        done = False
        if "image" in self.obs_type:
            reward = self.compute_reward_image()
            info = {'is_success': reward < .05}
        elif "state" in self.obs_type:
            info = {'is_success': self._is_success(obs['achieved_goal'], self.goal)}
            reward = self.compute_reward(obs['achieved_goal'], self.goal, info)
        else:
            raise ValueError("Obs_type not recognized")
        return obs, reward, done, info

    def reset(self):
        did_reset_sim = False
        while not did_reset_sim:
            did_reset_sim = self._reset_sim()
        self.goal = self._sample_goal().copy()
        return self._get_obs()

    def close(self):
        self.sim.close()

    def render(self, mode='rgb_array', size=None):
        self._render_callback()
        size = size or self.render_size
        return self.sim.render(size, size, camera_name="external_camera_0")[::-1, :, :]

    # Extension methods.
    def _reset_sim(self):
        self.sim.set_state(self.initial_state)
        self.sim.forward()
        return True

    def _get_obs(self):
        raise NotImplementedError()

    def _set_action(self, action):
        raise NotImplementedError()

    def _is_success(self, achieved_goal, desired_goal):
        raise NotImplementedError()

    def _sample_goal(self):
        raise NotImplementedError()

    def _env_setup(self, initial_qpos):
        pass

    def _render_callback(self):
        pass

    def _step_callback(self):
        pass


class FetchEnv(RobotEnv):
    """Superclass for the Fetch environments (gym robotics' FetchEnv)."""

    def __init__(self, model_path, n_substeps, gripper_extra_height, block_gripper, has_object, target_in_the_air,
                 target_offset, obj_range, target_range, distance_threshold, initial_qpos, reward_type, obs_type,
                 render_size):
        self.gripper_extra_height = gripper_extra_height
        self.block_gripper = block_gripper
        self.has_object = has_object
        self.target_in_the_air = target_in_the_air
        self.target_offset = target_offset
        self.obj_range = obj_range
        self.target_range = target_range
        self.distance_threshold = distance_threshold
        self.reward_type = reward_type
        self.grayscale = True
        self.normalize_img = True
        self.obs_type = obs_type
        self.render_size = render_size
        super().__init__(model_path=model_path, n_substeps=n_substeps, n_actions=4, initial_qpos=initial_qpos,
                         render_size=render_size)

    def compute_reward(self, achieved_goal, goal, info):
        d = goal_distance(achieved_goal, goal)
        if self.reward_type == 'sparse':
            return -(d > self.distance_threshold).astype(np.float32)
        elif self.reward_type == "dense":
            return -d
        raise NotImplementedError

    def compute_reward_image(self):
        grip_pos = self.sim.data.get_site_xpos('robot0:grip')
        achieved_goal = (grip_pos.copy() if not self.has_object
                         else np.squeeze(self.sim.data.get_site_xpos('object0').copy()))
        d = np.linalg.norm(achieved_goal - self.goal.copy())
        return -(d > self.distance_threshold).astype(np.float32) if self.reward_type == 'sparse' else -d

    def _step_callback(self):
        if self.block_gripper:
            self.sim.data.set_joint_qpos('robot0:l_gripper_finger_joint', 0.)
            self.sim.data.set_joint_qpos('robot0:r_gripper_finger_joint', 0.)
            self.sim.forward()

    def set_goal(self, goal):
        self.goal = goal

    def _set_action(self, action):
        assert action.shape == (4,)
        action = action.copy()
        pos_ctrl, gripper_ctrl = action[:3], action[3]
        pos_ctrl *= 0.05  # Limit the maximum change in position.
        rot_ctrl = [1., 0., 1., 0.]  # Fixed rotation of the end effector, as a quaternion.
        gripper_ctrl = np.array([gripper_ctrl, gripper_ctrl])
        if self.block_gripper:
            gripper_ctrl = np.zeros_like(gripper_ctrl)
        action = np.concatenate([pos_ctrl, rot_ctrl, gripper_ctrl])
        ctrl_set_action(self.sim, action)
        mocap_set_action(self.sim, action)

    def _robot_qpos_qvel(self):
        """Positions and velocities of the robot's joints (those named robot*), in joint order."""
        if not hasattr(self, "_robot_adr"):
            m = self.sim.model
            joints = [j for j, name in enumerate(m.joint_names) if name and name.startswith('robot')]
            self._robot_adr = (m.jnt_qposadr[joints], m.jnt_dofadr[joints])
        qposadr, dofadr = self._robot_adr
        return self.sim.data.qpos[qposadr].copy(), self.sim.data.qvel[dofadr].copy()

    def _get_obs(self):
        grip_pos = self.sim.data.get_site_xpos('robot0:grip').copy()
        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        grip_velp = self.sim.data.get_site_xvelp('robot0:grip') * dt
        robot_qpos, robot_qvel = self._robot_qpos_qvel()
        if self.has_object:
            object_pos = self.sim.data.get_site_xpos('object0').copy()
            object_rot = mat2euler(self.sim.data.get_site_xmat('object0'))
            object_velp = self.sim.data.get_site_xvelp('object0') * dt
            object_velr = self.sim.data.get_site_xvelr('object0') * dt
            object_rel_pos = object_pos - grip_pos
            object_velp -= grip_velp
        else:
            object_pos = object_rot = object_velp = object_velr = object_rel_pos = np.zeros(0)
        gripper_state = robot_qpos[-2:]
        gripper_vel = robot_qvel[-2:] * dt
        achieved_goal = grip_pos.copy() if not self.has_object else np.squeeze(object_pos.copy())
        robot_state = np.concatenate([grip_pos, gripper_state, grip_velp, gripper_vel])

        if self.obs_type in ('dictimage', 'np'):
            image_obs = self.render(mode='rgb_array', size=self.render_size)
            if self.grayscale:
                from PIL import Image
                image_obs = np.array(Image.fromarray(image_obs).convert('L')).flatten()
            if self.normalize_img:
                image_obs = image_obs / 255.0
            obs = np.concatenate([robot_state.copy(), image_obs.copy()])
            if self.obs_type == 'np':
                return obs.copy()
            return {'observation': obs.copy(), 'achieved_goal': achieved_goal.copy(),
                    'desired_goal': self.goal.copy(), 'robot_state': robot_state.copy(),
                    'image_observation': image_obs.copy()}
        if self.obs_type == 'dictstate':
            obs = np.concatenate([robot_state.copy(), object_pos.copy(), object_rot.copy(), object_velp.copy(),
                                  object_velr.copy(), object_rel_pos.copy()])
            return {'observation': obs.copy(), 'achieved_goal': achieved_goal.copy(),
                    'desired_goal': self.goal.copy(), 'robot_state': robot_state.copy()}
        raise ValueError("Obs_type not recognized")

    def _render_callback(self):
        # Visualize target.
        sites_offset = (self.sim.data.site_xpos - self.sim.model.site_pos).copy()
        site_id = self.sim.model.site_name2id('target0')
        self.sim.model.site_pos[site_id] = self.goal - sites_offset[0]
        self.sim.forward()

    def _reset_sim(self):
        self.sim.set_state(self.initial_state)
        if self.has_object:
            object_xpos = self.initial_gripper_xpos[:2]
            while np.linalg.norm(object_xpos - self.initial_gripper_xpos[:2]) < 0.1:
                object_xpos = self.initial_gripper_xpos[:2] + self.np_random.uniform(-self.obj_range, self.obj_range,
                                                                                     size=2)
            object_qpos = self.sim.data.get_joint_qpos('object0:joint')
            object_qpos[:2] = object_xpos
            self.sim.data.set_joint_qpos('object0:joint', object_qpos)
        self.sim.forward()
        return True

    def _sample_goal(self):
        if self.has_object:
            goal = self.initial_gripper_xpos[:3] + self.np_random.uniform(-self.target_range, self.target_range, size=3)
            goal += self.target_offset
            goal[2] = self.height_offset
            if self.target_in_the_air and self.np_random.uniform() < 0.5:
                goal[2] += self.np_random.uniform(0, 0.45)
        else:
            goal = self.initial_gripper_xpos[:3] + self.np_random.uniform(-0.15, 0.15, size=3)
        return goal.copy()

    def _is_success(self, achieved_goal, desired_goal):
        return (goal_distance(achieved_goal, desired_goal) < self.distance_threshold).astype(np.float32)

    def _env_setup(self, initial_qpos):
        for name, value in initial_qpos.items():
            self.sim.data.set_joint_qpos(name, value)
        reset_mocap_welds(self.sim)
        self.sim.forward()

        # Move the end effector into position.
        gripper_target = (np.array([-0.498, 0.005, -0.431 + self.gripper_extra_height])
                          + self.sim.data.get_site_xpos('robot0:grip'))
        gripper_rotation = np.array([1., 0., 1., 0.])
        self.sim.data.set_mocap_pos('robot0:mocap', gripper_target)
        self.sim.data.set_mocap_quat('robot0:mocap', gripper_rotation)
        for _ in range(10):
            self.sim.step()

        # Extract information for sampling goals.
        self.initial_gripper_xpos = self.sim.data.get_site_xpos('robot0:grip').copy()
        if self.has_object:
            self.height_offset = self.sim.data.get_site_xpos('object0')[2]
