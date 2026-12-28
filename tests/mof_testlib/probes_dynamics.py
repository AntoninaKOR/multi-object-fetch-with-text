"""Probes for time integration: env construction, reset, single steps, rollouts, full tasks."""
import json

import gym
import numpy as np

from mof_testlib import backend, goldens, scenarios
from mof_testlib.goldens import KeyResult, Tol
from mof_testlib.registry import register, register_inputs
from fbc.envs.robotics import rotations

RENDER_SIZE = (16, 16)  # rendering moves the target0 site to the goal (FetchEnv._render_callback)


def _obs_dict(obs):
    return {k: np.array(v) for k, v in obs.items()}


def _site_pos(sim):
    return backend.model_field(sim, "site_pos")


# --------------------------------------------------------------------------------------
# Construction and reset
# --------------------------------------------------------------------------------------

INITS = {
    "reach_red_n0": ("Reach", "Red", 0),
    "reach_red_n2": ("Reach", "Red", 2),
    "reach_reddest_n3": ("Reach", "Reddest", 3),
    "reach_odd_n2": ("Reach", "Odd", 2),
    "reach_oddgroups_n4": ("Reach", "OddGroups", 4),
    "push_red_n0": ("Push", "Red", 0),
    "push_odd_n3": ("Push", "Odd", 3),
    "pick_red_n2": ("Pick", "Red", 2),
    "pick_reddest_n4": ("Pick", "Reddest", 4),
    "pick_oddgroups_n4": ("Pick", "OddGroups", 4),
    "reach_multicolor_n2": ("Reach", "Multicolor", 2),
    "push_multicolor_n3": ("Push", "Multicolor", 3),
    "pick_multicolor_n4": ("Pick", "Multicolor", 4),
    "reach_shape_n0": ("Reach", "MulticolorShape", 0),
    "reach_shape_n4": ("Reach", "MulticolorShape", 4),
    "reach_shape_train_n1": ("Reach", "MulticolorShape_Train", 1),
    "reach_shape_val_n4": ("Reach", "MulticolorShape_Val", 4),
    "stack_onto1_n0": ("Stack", "Onto1", 0),
    "stack_onto1fixed_n2": ("Stack", "Onto1Fixed", 2),
    "stack_onto2_n1": ("Stack", "Onto2", 1),
    "stack_onto2fixed_n4": ("Stack", "Onto2Fixed", 4),
}

# Model fields that the tasks of the dev branch set at every reset: shapes (site type,
# twist, visibility), mesh bodies that follow their sites, welded tower blocks.
EPISODE_MODEL_FIELDS = ("site_type", "site_quat", "site_group", "site_rgba", "geom_group", "geom_rgba",
                        "body_pos", "body_quat")


def _optional(value):
    return None if value is None else np.array(value)


def episode_state(env):
    """What a reset chose besides the physics state: the instruction, the instructed
    colour / shape, and the model fields it set; with the world poses that follow."""
    sim = env.sim
    out = {
        "instruction": np.array(env.instruction),
        "target_color": np.array(env.target_color),
        "target_shape": np.array(env.target_shape),
        "mesh_shapes": np.array(json.dumps(getattr(env, "mesh_shapes", {}), sort_keys=True)),
        "model": {f: backend.model_field(sim, f) for f in EPISODE_MODEL_FIELDS},
        "site_xpos": backend.data_field(sim, "site_xpos"),
        "site_xmat": backend.data_field(sim, "site_xmat"),
        "body_xpos": backend.data_field(sim, "xpos"),
        "body_xquat": backend.data_field(sim, "xquat"),
    }
    if hasattr(env, "base_color"):
        out["base_color"] = np.array(env.base_color)
        out["base_start_xy"] = np.array(env.base_start_xy)
    return out


def init_state(environment, task, num_distractors):
    env = scenarios.make_unwrapped(environment, task, num_distractors)
    sim = env.sim
    out = {
        "construct": {
            "initial_gripper_xpos": np.array(env.initial_gripper_xpos),
            "height_offset": np.array(env.height_offset),
            "table_size": _optional(getattr(env, "table_size", None)),
            # (the goal sampled here is not recorded: the constructor seeds with None)
            "initial_state_qpos": np.array(env.initial_state.qpos),
            "initial_state_qvel": np.array(env.initial_state.qvel),
            "initial_state_time": np.array(env.initial_state.time),
            "full_state": backend.get_full_state(sim),
            "weld_relpose": backend.weld_relpose(sim),
        }
    }
    for seed in (0, 1, 2):
        obs = scenarios.reset(env, seed)
        out[f"reset{seed}"] = {
            "obs": _obs_dict(obs),
            "goal": np.array(env.goal),
            "full_state": backend.get_full_state(sim),
            "site_pos": _site_pos(sim),
            # Colours come from the env's RNG only, and so does what the RNG yields next.
            "colors": {"site_rgba": backend.model_field(sim, "site_rgba"),
                       "geom_rgba": backend.model_field(sim, "geom_rgba")},
            "episode": episode_state(env),
            "rng_next": np.array(env.np_random.randint(2 ** 31)),
        }
    return out


for _name, _args in INITS.items():
    register(f"init_{_name}", "init", lambda a=_args: init_state(*a))


# --------------------------------------------------------------------------------------
# Single steps from recorded states
# --------------------------------------------------------------------------------------

STEP_SOURCES = {
    # name: (environment, task, num_distractors, kind, seed, steps, every)
    "reach": ("Reach", "Red", 2, "controller", 0, 30, 3),
    "push": ("Push", "Red", 1, "controller", 1, 90, 6),
    "pick": ("Pick", "Red", 1, "controller", 0, 60, 4),
    "pick_random": ("Pick", "Odd", 3, "random", 4, 30, 3),
    "stack": ("Stack", "Onto2", 1, "stack_plan", 1, 128, 4),
    "stack_fixed": ("Stack", "Onto1Fixed", 2, "stack_plan", 2, 128, 4),
}


def _make_source_env(source):
    environment, task, num_distractors, *_ = STEP_SOURCES[source]
    return scenarios.make_unwrapped(environment, task, num_distractors)


def generate_step_states(source):
    """Reference only: states visited by a real episode, captured before env.step."""
    _, _, _, kind, seed, steps, every = STEP_SOURCES[source]
    env = _make_source_env(source)
    obs = scenarios.reset(env, seed)
    env.render(mode="rgb_array", size=RENDER_SIZE)
    captured = {}

    def capture(t, obs, action, phase):
        if t % every == 0:
            captured[f"s{len(captured):03d}"] = {
                "state": backend.get_full_state(env.sim),
                "site_pos": _site_pos(env.sim),
                "body_pos": backend.model_field(env.sim, "body_pos"),  # welded blocks move with it
                "goal": np.array(env.goal),
                "action": np.array(action, dtype=float),
                "phase": np.array(phase),
                "t": np.array(t),
            }

    if kind == "controller":
        scenarios.run_controller(env, obs, steps, record_states=capture, render_size=RENDER_SIZE)
        return {"states": captured}
    if kind == "stack_plan":   # the whole plan (steps = its length, 128)
        phase = "plan"
        actions = scenarios.plan_actions(env, scenarios.stack_plan(env.sim.data.get_site_xpos("object0").copy(),
                                                                   env.goal.copy()))
    else:
        phase = "random"
        actions = scenarios.script_random(seed, steps)
    for t, action in enumerate(actions):
        capture(t, obs, action, phase)
        obs, _, _, _ = env.step(action)
        env.render(mode="rgb_array", size=RENDER_SIZE)
    return {"states": captured}


def _unflatten_states(flat):
    """Rebuild {sNNN: {state: {...}, goal, action, ...}} from a flat inputs golden."""
    states = {}
    for key, value in flat.items():
        parts = key.split(goldens.SEP)
        if parts[0] != "states":
            continue
        node = states.setdefault(parts[1], {})
        for p in parts[2:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return dict(sorted(states.items()))


def _inject(env, rec):
    m, _ = backend.raw(env.sim)
    m.site_pos[:] = rec["site_pos"]
    m.body_pos[:] = rec["body_pos"]
    backend.inject_state(env.sim, rec["state"])
    env.goal = np.array(rec["goal"])


def step_raw(source):
    """One mj_step (one substep) from each recorded state, outside the env logic."""
    states = _unflatten_states(goldens.load(f"inputs__step_{source}"))
    env = _make_source_env(source)
    sim = env.sim
    out = {}
    for key, rec in states.items():
        _inject(env, rec)
        pre = backend.contact_summary(sim)
        backend.step_raw(sim, 1)
        out[key] = {
            "qpos": backend.data_field(sim, "qpos"),
            "qvel": backend.data_field(sim, "qvel"),
            "qacc": backend.data_field(sim, "qacc"),
            "contacts": pre,
            "ncon": np.array(backend.raw(sim)[1].ncon),
        }
    return out


def step_env(source):
    """One env.step (20 substeps, observation, reward, success) from each recorded state."""
    states = _unflatten_states(goldens.load(f"inputs__step_{source}"))
    env = _make_source_env(source)
    scenarios.reset(env, 0)  # step() reports the episode's instructed colour, set by reset()
    out = {}
    for key, rec in states.items():
        _inject(env, rec)
        obs, reward, done, info = env.step(np.array(rec["action"]))
        out[key] = {
            "obs": _obs_dict(obs),
            "reward": np.array(reward, dtype=float),
            "done": np.array(done),
            "is_success": np.array(bool(info["is_success"])),
            "success": np.array(bool(info["success"])),
            "full_state": backend.get_full_state(env.sim),
        }
    return out


# The init golden with 2.1's height_offset of each Stack source's env. The env measures it at construction,
# and blocks rest higher in native and standard physics.
HEIGHT_OFFSET_GOLDENS = {"stack": "init_stack_onto2_n1", "stack_fixed": "init_stack_onto1fixed_n2"}


def rewards(source):
    """The Shaped and LiftRamp rewards, and the state they are computed from, in each recorded state. No
    physics step, so they match 2.1 in every physics mode."""
    states = _unflatten_states(goldens.load(f"inputs__step_{source}"))
    env = _make_source_env(source)
    env.height_offset = float(goldens.load(HEIGHT_OFFSET_GOLDENS[source])["construct/height_offset"])
    out = {}
    for key, rec in states.items():
        _inject(env, rec)
        out[key] = {"state": env._shaped_state(), "shaped": env.shaped_reward(), "lift_ramp": env.lift_ramp_reward()}
    return out


def _split_object_rotation(flat):
    """Replace object0's Euler angles in each observation by a rotation matrix.

    Euler angles jump by up to 2*pi between nearly equal rotations (wrap-around, gimbal
    flips); as matrices they compare smoothly. Reach observations have no object.
    """
    out = {}
    for key, value in flat.items():
        if not key.endswith("observation") or value.dtype.kind != "f" or value.shape[-1] <= scenarios.OBJ_ROT.stop:
            out[key] = value
            continue
        keep = np.ones(value.shape[-1], dtype=bool)
        keep[scenarios.OBJ_ROT] = False
        out[key] = value[..., keep]
        out[key + "_object_rotmat"] = rotations.euler2mat(value[..., scenarios.OBJ_ROT])
    return out


def compare_observations(actual, golden, policy):
    return goldens.compare(_split_object_rotation(actual), _split_object_rotation(golden), policy)


for _src in STEP_SOURCES:
    register_inputs(f"step_{_src}", lambda s=_src: generate_step_states(s))
    register(f"step_raw_{_src}", "step", lambda s=_src: step_raw(s))
    register(f"step_env_{_src}", "env_step", lambda s=_src: step_env(s), compare=compare_observations)
for _src in HEIGHT_OFFSET_GOLDENS:
    register(f"rewards_{_src}", "kinematics", lambda s=_src: rewards(s))


# --------------------------------------------------------------------------------------
# Open-loop rollouts
# --------------------------------------------------------------------------------------

ROLLOUTS = {
    # name: (category, environment, task, num_distractors, seed, actions)
    "reach_axes": ("rollout", "Reach", "Red", 2, 1, scenarios.script_axes),
    "reach_out_of_range": ("rollout", "Reach", "Reddest", 2, 3, scenarios.script_out_of_range),
    "pick_zero": ("rollout_contact", "Pick", "Red", 2, 0, scenarios.script_zero),
    "pick_gripper": ("rollout_contact", "Pick", "Red", 0, 2, scenarios.script_gripper),
    "pick_table_press": ("rollout_contact", "Pick", "Red", 0, 0, scenarios.script_table_press),
    "pick_random": ("rollout_contact", "Pick", "Red", 2, 5, lambda: scenarios.script_random(5, 40)),
    "push_random": ("rollout_contact", "Push", "Red", 1, 1, lambda: scenarios.script_random(6, 30)),
    "shape_reach_axes": ("rollout", "Reach", "MulticolorShape", 2, 0, scenarios.script_axes),
    "multicolor_push_random": ("rollout_contact", "Push", "Multicolor", 2, 3, lambda: scenarios.script_random(7, 30)),
    "stack_random": ("rollout_contact", "Stack", "Onto1", 1, 2, lambda: scenarios.script_random(8, 40)),
    "stack_fixed_random": ("rollout_contact", "Stack", "Onto2Fixed", 0, 4, lambda: scenarios.script_random(9, 40)),
}


def rollout(name):
    _, environment, task, num_distractors, seed, actions_fn = ROLLOUTS[name]
    env = scenarios.make_unwrapped(environment, task, num_distractors)
    obs = scenarios.reset(env, seed)
    trace = {"observation": [obs["observation"]], "achieved_goal": [obs["achieved_goal"]],
             "reward": [], "is_success": [], "success": []}
    for action in actions_fn():
        obs, reward, _, info = env.step(np.array(action, dtype=float))
        trace["observation"].append(obs["observation"])
        trace["achieved_goal"].append(obs["achieved_goal"])
        trace["reward"].append(float(reward))
        trace["is_success"].append(bool(info["is_success"]))
        trace["success"].append(bool(info["success"]))
    out = {k: np.array(v) for k, v in trace.items()}
    out["final_state"] = backend.get_full_state(env.sim)
    return out


for _name, (_cat, *_rest) in ROLLOUTS.items():
    register(f"rollout_{_name}", _cat, lambda n=_name: rollout(n), compare=compare_observations)


# --------------------------------------------------------------------------------------
# Closed-loop tasks with the scripted controllers
# --------------------------------------------------------------------------------------

TASKS = {
    # name: (environment, task, num_distractors, reward_type, seed, render each step)
    "reach_red_n2_s0": ("Reach", "Red", 2, "Dense", 0, True),
    "reach_reddest_n3_s1": ("Reach", "Reddest", 3, "Sparse", 1, True),
    "reach_red_n2_s0_norender": ("Reach", "Red", 2, "Dense", 0, False),
    "push_red_n1_s1": ("Push", "Red", 1, "Dense", 1, True),
    "push_red_n1_s5": ("Push", "Red", 1, "Dense", 5, True),
    "push_odd_n2_s1": ("Push", "Odd", 2, "Sparse", 1, True),
    "push_reddest_n4_s1": ("Push", "Reddest", 4, "Dense", 1, True),
    "pick_red_n1_s0": ("Pick", "Red", 1, "Dense", 0, True),
    "pick_red_n1_s1": ("Pick", "Red", 1, "Dense", 1, True),
    "pick_red_n1_s2": ("Pick", "Red", 1, "Sparse", 2, True),
    "pick_reddest_n3_s0": ("Pick", "Reddest", 3, "Dense", 0, True),
    "pick_oddgroups_n4_s0": ("Pick", "OddGroups", 4, "Sparse", 0, True),
    "pick_red_n1_s0_norender": ("Pick", "Red", 1, "Dense", 0, False),
    "reach_multicolor_n2_s0": ("Reach", "Multicolor", 2, "Dense", 0, True),
    "push_multicolor_n2_s1": ("Push", "Multicolor", 2, "Dense", 1, True),
    "pick_multicolor_n3_s0": ("Pick", "Multicolor", 3, "Sparse", 0, True),
    "reach_shape_n4_s0": ("Reach", "MulticolorShape", 4, "Sparse", 0, True),
    "reach_shape_val_n2_s1": ("Reach", "MulticolorShape_Val", 2, "Dense", 1, False),
}


def task(name):
    environment, task_name, num_distractors, reward_type, seed, render = TASKS[name]
    env = scenarios.make_unwrapped(environment, task_name, num_distractors, reward_type)
    obs = scenarios.reset(env, seed)
    steps = gym.spec(scenarios.env_id(environment, task_name, num_distractors, reward_type)).max_episode_steps
    final_obs, trace = scenarios.run_controller(env, obs, steps,
                                                render_size=RENDER_SIZE if render else None)
    success = trace["success"]
    first = np.nonzero(success)[0]
    achieved = np.array(final_obs["achieved_goal"])
    return {
        "goal": np.array(env.goal),
        "reward": trace["reward"],
        "is_success": trace["is_success"],
        "success": success,
        "final_success": np.array(bool(success[-1])),
        "final_is_success": np.array(bool(trace["is_success"][-1])),
        "final_reward": np.array(trace["reward"][-1]),
        "first_success_step": np.array(int(first[0]) if len(first) else -1),
        "final_achieved_goal": achieved,
        "final_error": np.array(np.linalg.norm(achieved - np.array(env.goal))),
        "grip": trace["grip"],
    }


TASK_TOL = {
    "goal": 2e-3,                # goals depend on the gripper start pose and blocks, i.e. on physics
    "final_achieved_goal": 5e-3,  # metres
    "final_reward": 0.02,
    "first_success_step": 5,     # env steps
    "reward_agreement": 0.95,    # fraction of steps whose rewards agree within reward_atol
    "reward_atol": 0.02,
}


def compare_task(actual, golden, policy):
    """Outcome-level comparison: the same task result, not the same trajectory."""
    if policy.default.exact:
        return goldens.compare(actual, golden, policy)
    results = []
    for key in ("final_success", "final_is_success"):
        results.append(goldens.compare_key(key, actual[key], golden[key], goldens.EXACT))
    for key in ("goal", "final_achieved_goal", "final_reward"):
        results.append(goldens.compare_key(key, actual[key], golden[key], Tol(atol=TASK_TOL[key])))
    a, g = int(actual["first_success_step"]), int(golden["first_success_step"])
    ok = (a == -1) == (g == -1) and abs(a - g) <= TASK_TOL["first_success_step"]
    results.append(KeyResult("first_success_step", Tol(atol=TASK_TOL["first_success_step"]), ok,
                             float(abs(a - g)), 0.0, "" if ok else f"actual {a} vs golden {g}"))
    ra, rg = actual["reward"], golden["reward"]
    agree = float(np.mean(np.abs(ra - rg) <= TASK_TOL["reward_atol"])) if ra.shape == rg.shape else 0.0
    ok = agree >= TASK_TOL["reward_agreement"]
    results.append(KeyResult("reward_agreement", Tol(atol=1 - TASK_TOL["reward_agreement"]), ok,
                             1.0 - agree, 0.0, "" if ok else f"rewards agree on {agree:.1%} of steps"))
    return results


for _name in TASKS:
    register(f"task_{_name}", "task", lambda n=_name: task(n), compare=compare_task)
