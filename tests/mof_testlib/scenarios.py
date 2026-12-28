"""Environment factories, open-loop action scripts and scripted controllers."""
import numpy as np

from mof_testlib import backend, bootstrap, tolerances  # noqa: F401
import gym

ENVIRONMENTS = ("Reach", "Push", "Pick")
TASKS = ("Red", "Reddest", "Odd", "OddGroups")
STACK_TASKS = ("Onto1", "Onto1Fixed", "Onto2", "Onto2Fixed")

# Layout of the "observation" vector (fetch_env.FetchEnv._get_obs): the robot, then
# object0 only (Push and Pick).
OBS_ROBOT = 10   # grip_pos(3), gripper_state(2), grip_velp(3), gripper_vel(2)
OBJ_POS = slice(OBS_ROBOT, OBS_ROBOT + 3)
OBJ_ROT = slice(OBS_ROBOT + 3, OBS_ROBOT + 6)  # Euler angles
OBJECT_HALF_SIZE = 0.045


def env_id(environment, task="Red", num_distractors=2, reward_type="Dense"):
    """A task with a split suffix ("MulticolorShape_Train") names that split's env."""
    task, _, split = task.partition("_")
    return f"{environment}{task}_{num_distractors}Distractors_{reward_type}{'_' + split if split else ''}-v1"


# The port starts Push and Pick blocks at rest after a reset by default; 2.1's environments kept
# the velocities of the stored state, and the goldens were recorded with them.
PARITY_KWARGS = {} if backend.IS_REFERENCE else {"zero_object_velocities": False}

# Constructor arguments that 2.1's environments have not; the probes leave them out of what they record.
PORT_ARGUMENTS = {*PARITY_KWARGS, "split", "heldout_pairs", "same_color", "same_shape", "color_vocab", "color_split"}


def parity_info(info):
    """``info`` without the keys that 2.1 has not."""
    return {key: value for key, value in info.items() if key not in tolerances.PORT_INFO_KEYS}


def make(environment, task="Red", num_distractors=2, reward_type="Dense", /, **kwargs):
    """gym.make, so the TimeLimit wrapper and registered kwargs are exercised.

    Extra keyword arguments override the registered ones (gym passes them to the env),
    including ``task`` and ``num_distractors``: the id's own are positional only.
    Push and Pick get ``PARITY_KWARGS`` unless the caller sets them.
    """
    if environment != "Reach":
        kwargs = {**PARITY_KWARGS, **kwargs}
    return gym.make(env_id(environment, task, num_distractors, reward_type), **kwargs)


def make_unwrapped(environment, task="Red", num_distractors=2, reward_type="Dense", /, **kwargs):
    return make(environment, task, num_distractors, reward_type, **kwargs).unwrapped


def reset(env, seed):
    env.seed(seed)
    return env.reset()


# --------------------------------------------------------------------------------------
# Open-loop action scripts. Each returns an (n, 4) float array.
# --------------------------------------------------------------------------------------

def script_zero(n=20):
    return np.zeros((n, 4))


def script_axes(steps=5):
    actions = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            a = np.zeros(4)
            a[axis] = sign
            actions += [a] * steps
    return np.array(actions)


def script_gripper():
    open_, close = np.array([0, 0, 0, 1.0]), np.array([0, 0, 0, -1.0])
    return np.array([open_] * 5 + [close] * 8 + [open_] * 5 + [np.array([0, 0, 0, 0.3])] * 3)


def script_table_press():
    down = np.array([0, 0, -1.0, -1.0])
    side = np.array([0.5, -0.5, -1.0, -1.0])
    return np.array([down] * 10 + [side] * 6 + [np.array([0, 0, 1.0, 1.0])] * 4)


def script_random(seed, n=40, scale=1.0):
    rng = np.random.RandomState(seed)
    return rng.uniform(-scale, scale, size=(n, 4))


def script_out_of_range(seed=0, n=10):
    """Actions outside [-1, 1]; the env clips them."""
    rng = np.random.RandomState(seed)
    return rng.uniform(-3.0, 3.0, size=(n, 4))


# --------------------------------------------------------------------------------------
# Closed-loop controllers. They see the observation only (plus the goal in it).
# --------------------------------------------------------------------------------------

GAIN = 10.0
OPEN, CLOSE = 1.0, -1.0


def grip_pos(obs):
    return np.asarray(obs["observation"][0:3])


def object_pos(obs):
    return np.asarray(obs["observation"][OBJ_POS])


def goal_pos(obs):
    return np.asarray(obs["desired_goal"])


def _move(current, target, gripper):
    action = np.zeros(4)
    action[:3] = np.clip(GAIN * (np.asarray(target) - current), -1.0, 1.0)
    action[3] = gripper
    return action


class Controller:
    phase = "start"

    def __init__(self):
        self.timer = 0

    def _next(self, phase):
        self.phase = phase
        self.timer = 0


class ReachController(Controller):
    """Move the grip straight to the goal."""

    phase = "reach"

    def __call__(self, obs):
        return _move(grip_pos(obs), goal_pos(obs), 0.0)


class PushController(Controller):
    """Go behind the block (seen from the goal), lower, push it through the goal; back off
    and approach again when the block slides off the pushing line."""

    phase = "behind"
    SAFE_Z_ABOVE = 0.1
    STANDOFF = OBJECT_HALF_SIZE + 0.035

    def __call__(self, obs):
        self.timer += 1
        g, b, goal = grip_pos(obs), object_pos(obs), goal_pos(obs)
        d = goal[:2] - b[:2]
        dist = np.linalg.norm(d)
        u = d / dist if dist > 1e-6 else np.array([1.0, 0.0])
        behind = b[:2] - u * self.STANDOFF
        safe_z = b[2] + self.SAFE_Z_ABOVE
        push_z = b[2] - 0.01
        if self.phase == "behind":
            target = np.array([behind[0], behind[1], safe_z])
            if np.linalg.norm(target[:2] - g[:2]) < 0.01 or self.timer > 25:
                self._next("lower")
            return _move(g, target, 0.0)
        if self.phase == "lower":
            target = np.array([behind[0], behind[1], push_z])
            if abs(target[2] - g[2]) < 0.008 or self.timer > 20:
                self._next("push")
            return _move(g, target, 0.0)
        if self.phase == "push":
            # Aim at a point inside the block on the block-goal line: pushes the block
            # along the line and pulls the gripper back onto it.
            # The push gets shallower, so slower, as the block nears the goal.
            rel = g[:2] - b[:2]
            along = rel @ u
            off_line = abs(rel[0] * u[1] - rel[1] * u[0])
            if dist < 0.012:
                self._next("retreat")
            elif off_line > 0.04 or along > -0.02 or self.timer > 60:
                self._next("lift")
            depth = np.clip(dist, 0.005, 0.03)
            target = np.array([*(b[:2] - u * (self.STANDOFF - depth)), push_z])
            return _move(g, target, 0.0) * np.array([0.5, 0.5, 1.0, 1.0])
        if self.phase == "retreat":
            target = np.array([*(g[:2] - u * 0.01), safe_z])
            return _move(g, target, 0.0)
        if self.phase == "lift":
            target = np.array([g[0], g[1], safe_z])
            if abs(target[2] - g[2]) < 0.01 or self.timer > 15:
                self._next("behind")
            return _move(g, target, 0.0)
        raise AssertionError(self.phase)


class PickController(Controller):
    """Grasp object0 from above, carry it to the goal (on the table or in the air), hold."""

    phase = "above"
    SAFE_Z_ABOVE = 0.12

    def __init__(self):
        super().__init__()
        self.safe_z = None

    def __call__(self, obs):
        self.timer += 1
        g, b, goal = grip_pos(obs), object_pos(obs), goal_pos(obs)
        if self.safe_z is None:
            self.safe_z = max(b[2], goal[2]) + self.SAFE_Z_ABOVE
        if self.phase == "above":
            target = np.array([b[0], b[1], self.safe_z])
            if np.linalg.norm(target - g) < 0.01 or self.timer > 25:
                self._next("descend")
            return _move(g, target, OPEN)
        if self.phase == "descend":
            if np.linalg.norm(b - g) < 0.006 or self.timer > 20:
                self._next("grasp")
            return _move(g, b, OPEN)
        if self.phase == "grasp":
            if self.timer > 6:
                self._next("lift")
            return _move(g, g, CLOSE)
        if self.phase == "lift":
            target = np.array([g[0], g[1], self.safe_z])
            if abs(target[2] - g[2]) < 0.01 or self.timer > 20:
                self._next("carry")
            return _move(g, target, CLOSE)
        if self.phase == "carry":
            target = goal - (b - g)
            target[2] = max(target[2], g[2]) if np.linalg.norm((goal - b)[:2]) > 0.02 else target[2]
            if np.linalg.norm(goal - b) < 0.01 or self.timer > 40:
                self._next("hold")
            return _move(g, target, CLOSE)
        if self.phase == "hold":
            return _move(g, goal - (b - g), CLOSE)
        raise AssertionError(self.phase)


CONTROLLERS = {"Reach": ReachController, "Push": PushController, "Pick": PickController}


def run_controller(env, obs, max_steps, record_states=None, render_size=None, on_step=None):
    """Run the scripted controller for the env's kind on an unwrapped env.

    ``record_states`` is an optional callback ``(step_index, obs, action, phase)`` called
    before each env.step, ``on_step`` one ``(reward, info)`` after it. With ``render_size``
    the env renders after every step, as datasets/generate.py does (rendering moves the
    Reach target site, see probes).
    """
    controller = CONTROLLERS[kind_of(env)]()
    trace = {"reward": [], "is_success": [], "success": [], "achieved_goal": [], "grip": [], "action": []}
    for t in range(max_steps):
        action = controller(obs)
        if record_states is not None:
            record_states(t, obs, action, controller.phase)
        obs, reward, done, info = env.step(action)
        if on_step is not None:
            on_step(reward, info)
        if render_size is not None:
            env.render(mode="rgb_array", size=render_size)
        trace["reward"].append(float(reward))
        trace["is_success"].append(bool(info["is_success"]))
        trace["success"].append(bool(info["success"]))
        trace["achieved_goal"].append(np.array(obs["achieved_goal"]))
        trace["grip"].append(grip_pos(obs))
        trace["action"].append(action)
    return obs, {k: np.array(v) for k, v in trace.items()}


# --------------------------------------------------------------------------------------
# Waypoint plans (as in the dev branch's tests/test_metrics_info.py): the gripper moves
# toward each (position, gripper command, steps) waypoint in turn.
# --------------------------------------------------------------------------------------

def move_towards(env, pos, gripper):
    grip = env.sim.data.get_site_xpos("robot0:grip")
    return np.append(np.clip((np.asarray(pos) - grip) / 0.05, -1, 1), gripper)


def stack_plan(obj, goal):
    """Grasp object0, carry it above the goal, lower it onto the base, let go, back off."""
    above = goal + [0, 0, 0.08]
    approach = obj + [0, 0, max(0.1, goal[2] - obj[2])]
    lift = obj + [0, 0, max(0.2, above[2] - obj[2])]
    return [(approach, 1.0, 15), (obj, 1.0, 15), (obj, -1.0, 8), (lift, -1.0, 15),
            (above, -1.0, 30), (goal, -1.0, 20), (goal, 1.0, 10), (above, 1.0, 15)]


def plan_actions(env, plan):
    """The actions that take an unwrapped env through ``plan``, each computed when it is
    due (after the previous step)."""
    for pos, gripper, steps in plan:
        for _ in range(steps):
            yield move_towards(env, pos, gripper)


def kind_of(env):
    """'Reach', 'Push' or 'Pick' for an unwrapped env."""
    if not env.has_object:
        return "Reach"
    return "Push" if env.block_gripper else "Pick"
