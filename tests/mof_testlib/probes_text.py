"""Probes for what the dev branch adds: language (instructions, the embedding cache,
token streaming, the frame overlay), the Multicolor / MulticolorShape / Stack tasks, and
the per-step metrics in ``info``."""
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import gym
import numpy as np
from gym import spaces

from mof_testlib import backend, goldens, probes_pure, probes_render, scenarios
from mof_testlib.goldens import KeyResult, Tol
from mof_testlib.registry import register
from fbc.envs.robotics import fetch_env
import multi_object_fetch.language
from multi_object_fetch import env as mof_env
from multi_object_fetch.assets.generate_multi_camera_xml import generate_multi_camera_xml
from multi_object_fetch.language import LanguageWrapper
from multi_object_fetch.language import instructions as ins
from multi_object_fetch.utils.viz import overlay_language


def _outcome(fn):
    """("ok", value) or (exception type name, None)."""
    try:
        return "ok", fn()
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__, None


def _status(fn):
    return np.array(_outcome(fn)[0])


def _json(obj):
    """JSON text of a dict that may hold numpy scalars."""
    return json.dumps(obj, sort_keys=True, default=lambda value: value.item())


# --------------------------------------------------------------------------------------
# Instructions and the embedding cache (no simulation)
# --------------------------------------------------------------------------------------

BUILD_CASES = {
    "reach_red": ("Reach", "Red", {}),
    "push_oddgroups": ("Push", "OddGroups", {}),
    "pick_multicolor_blue": ("Pick", "Multicolor", {"color_name": "blue"}),
    "reach_shape_red_star": ("Reach", "MulticolorShape", {"color_name": "red", "shape_name": "star"}),
    "push_shape_green_cube": ("Push", "MulticolorShape", {"color_name": "green", "shape_name": "cube"}),
    "stack_onto2fixed": ("Stack", "Onto2Fixed", {"color_name": "orange", "base_color_name": "thistle"}),
    "stack_same_color": ("Stack", "Onto1", {"color_name": "red", "base_color_name": "red"}),
    # errors
    "multicolor_no_color": ("Reach", "Multicolor", {}),
    "multicolor_bad_color": ("Reach", "Multicolor", {"color_name": "purple"}),
    "shape_bad_shape": ("Reach", "MulticolorShape", {"color_name": "red", "shape_name": "cone"}),
    "shape_no_color": ("Reach", "MulticolorShape", {"shape_name": "star"}),
    "stack_bad_task": ("Stack", "Red", {"color_name": "red", "base_color_name": "blue"}),
    "stack_no_base": ("Stack", "Onto1", {"color_name": "red"}),
    "bad_environment": ("Slide", "Red", {}),
    "bad_task": ("Reach", "Blue", {}),
    "stack_task_for_pick": ("Pick", "Onto1", {}),
}


def instruction_set():
    out = {name: {"status": np.array(status), "text": np.array(text if text is not None else "")}
           for name, (environment, task, kw) in BUILD_CASES.items()
           for status, text in [_outcome(lambda e=environment, t=task, k=kw: ins.build_instruction(e, t, **k))]}
    keys = sorted(ins.INSTRUCTIONS, key=repr)
    return {
        "build": out,
        "names": {"colors": np.array(ins.COLOR_NAMES), "shapes": np.array(ins.SHAPE_NAMES),
                  "mesh_shapes": np.array(ins.MESH_SHAPE_NAMES), "multishapes": np.array(ins.MULTISHAPE_NAMES),
                  "stack_tasks": np.array(ins.STACK_TASKS),
                  "heldout": np.array(ins.MULTICOLORSHAPE_HELDOUT)},
        "table": {"keys": np.array([json.dumps(k) for k in keys]),
                  "sentences": np.array([ins.INSTRUCTIONS[k] for k in keys])},
        "package_exports": np.array(sorted(multi_object_fetch.language.__all__)),
    }


class FakeEnv(gym.Env):
    """A stand-in for the env under LanguageWrapper: no simulation, a scripted instruction
    per episode, the frame ``FRAME``."""

    observation_space = spaces.Dict({"observation": spaces.Box(-np.inf, np.inf, (3,), np.float32)})
    action_space = spaces.Box(-1, 1, (4,), np.float32)
    FRAME = (np.arange(64 * 160 * 3).reshape(64, 160, 3) % 251).astype(np.uint8)

    def __init__(self, instructions=("reach the red object",)):
        self.instructions = list(instructions)
        self.episode = -1
        self.t = 0
        self.instruction = ""

    def reset(self):
        self.episode += 1
        self.instruction = self.instructions[self.episode % len(self.instructions)]
        self.t = 0
        return {"observation": np.zeros(3, np.float32)}

    def step(self, action):
        self.t += 1
        return {"observation": np.full(3, self.t, np.float32)}, 0.0, False, {"t": self.t}

    def render(self, mode="human", **kwargs):
        return self.FRAME.copy() if mode == "rgb_array" else None


def embedding_cache():
    """The cache LanguageWrapper loads: every instruction's token ids, token texts and the
    checksums of its embeddings; and sentences.txt, from which the cache is built."""
    wrapper = LanguageWrapper(FakeEnv())
    sentences = sorted(set(ins.INSTRUCTIONS.values()))
    embeds = [np.asarray(wrapper.embed_cache[s], dtype=np.float64) for s in sentences]
    text_file = Path(ins.__file__).with_name("sentences.txt")
    return {
        "sentences": np.array(sentences),
        "tokens": np.concatenate([np.asarray(wrapper.token_cache[s], dtype=np.int64).reshape(-1) for s in sentences]),
        "num_tokens": np.array([np.size(wrapper.token_cache[s]) for s in sentences]),
        "pieces": np.array(["|".join(wrapper.token_str_cache[s]) for s in sentences]),
        "embed_shape": np.array([e.shape for e in embeds]),
        "embed_sum": np.array([e.sum() for e in embeds]),
        "embed_sumsq": np.array([(e ** 2).sum() for e in embeds]),
        "embed_first": np.array([e.reshape(-1, e.shape[-1])[0, :8] for e in embeds]),
        "cache_keys": np.array(sorted(wrapper.token_cache)),
        "pad": {"token": np.array(int(wrapper.empty_token)), "embed": wrapper.empty_embed.astype(np.float64),
                "embed_size": np.array(wrapper.embed_size)},
        "sentences_txt": np.array([line for line in text_file.read_text().splitlines()]),
    }


def _stream(wrapper, steps, record):
    obs = wrapper.reset()
    rows = [(obs, dict(wrapper._last_info))]
    for _ in range(steps):
        obs, _, _, info = wrapper.step(np.zeros(4))
        rows.append((obs, info))
    for obs, info in rows:
        record["token"].append(int(obs["token"]))
        record["embed_sum"].append(float(np.asarray(obs["token_embed"], np.float64).sum()))
        record["is_read_step"].append(bool(obs["is_read_step"]))
        record["observation"].append(np.asarray(obs["observation"]))
        for key in ("log_language_info", "log_stream_prefix", "log_token_piece", "instruction"):
            record[key].append(info.get(key, "<missing>"))
        record["t"].append(info.get("t", -1))


def _stream_trace(repeat_task_every, episodes):
    """Two or more episodes (instruction per episode in turn), steps per episode given."""
    env = FakeEnv(["push the red object", "reach the blue sphere", "put the red block on the blue block"])
    wrapper = LanguageWrapper(env, repeat_task_every=repeat_task_every)
    record = {k: [] for k in ("token", "embed_sum", "is_read_step", "observation", "log_language_info",
                              "log_stream_prefix", "log_token_piece", "instruction", "t")}
    for steps in episodes:
        _stream(wrapper, steps, record)
    return {k: np.array(v) for k, v in record.items()}


def _write_cache(path, payload):
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def language_wrapper():
    """Token streaming on a stand-in env, and the wrapper's error paths."""
    probe = LanguageWrapper(FakeEnv())
    space = probe.observation_space.spaces
    out = {
        "space": {k: {"shape": np.array(space[k].shape), "dtype": np.array(str(space[k].dtype))}
                  for k in sorted(space)},
        "repeat20": _stream_trace(20, [45, 7, 12]),
        "repeat3": _stream_trace(3, [30]),
        "no_repeat": _stream_trace(0, [25, 5]),
        "embed_size_ignored": np.array(LanguageWrapper(FakeEnv(), embed_size=7).embed_size),
    }

    def stepped(instruction):
        wrapper = LanguageWrapper(FakeEnv([instruction]))
        wrapper.reset()
        return wrapper.step(np.zeros(4))

    class NoInstruction(FakeEnv):
        def reset(self):
            super().reset()
            del self.instruction
            return {"observation": np.zeros(3, np.float32)}

    cache = LanguageWrapper(FakeEnv())
    full = (cache.token_cache, cache.embed_cache, cache.token_str_cache)
    with tempfile.TemporaryDirectory() as tmp:
        def bad_cache(name, payload):
            return _status(lambda: LanguageWrapper(FakeEnv(), embeds_path=_write_cache(Path(tmp) / name, payload)))
        no_pad = tuple({k: v for k, v in d.items() if k != "<pad>"} for d in full)
        two_d_pad = (full[0], {**full[1], "<pad>": np.zeros((2, 512), np.float32)}, full[2])
        out["errors"] = {
            "unknown_sentence": _status(lambda: stepped("fly to the moon")),
            "empty_instruction": _status(lambda: stepped("")),
            "no_instruction_attribute": _status(lambda: LanguageWrapper(NoInstruction()).reset()),
            "missing_cache_file": _status(lambda: LanguageWrapper(FakeEnv(), embeds_path=Path(tmp) / "none.pkl")),
            "cache_without_token_strings": bad_cache("two.pkl", full[:2]),
            "cache_without_pad": bad_cache("nopad.pkl", no_pad),
            "cache_with_2d_pad": bad_cache("pad2d.pkl", two_d_pad),
            "cache_as_given": bad_cache("same.pkl", full),
            "missing_token_strings_for_sentence": bad_cache(
                "nostr.pkl", (full[0], full[1], {"<pad>": full[2]["<pad>"]})),
        }
        partial = LanguageWrapper(FakeEnv(["reach the red object"]), embeds_path=_write_cache(
            Path(tmp) / "nostr2.pkl", (full[0], full[1], {"<pad>": full[2]["<pad>"]})))
        out["errors"]["missing_token_strings_on_reset"] = _status(partial.reset)
    return out


def language_overlay():
    """utils.viz.overlay_language, and LanguageWrapper.render with and without it."""
    frame = FakeEnv.FRAME
    out = {
        "rgb_overlay": overlay_language(frame, "pick up the dark slate gray object", " dark", token=2164),
        "rgb_overlay_no_token": overlay_language(frame, "reach the red object", ""),
        "rgb_overlay_tall_bar": overlay_language(frame, "x", "y", bar_height=64),
        "none_frame": np.array(overlay_language(None, "x") is None),
    }
    wrapper = LanguageWrapper(FakeEnv(["push the red object"]))
    wrapper.reset()
    wrapper.step(np.zeros(4))
    out["rgb_wrapper"] = wrapper.render(mode="rgb_array")
    out["human_mode"] = np.array(repr(wrapper.render(mode="human")))
    plain = LanguageWrapper(FakeEnv(["push the red object"]), visualize=False)
    plain.reset()
    out["plain_equal"] = np.array(np.array_equal(plain.render(mode="rgb_array"), frame))
    out["overlay_below_bar_equal"] = np.array(np.array_equal(out["rgb_overlay"][56:], frame[56:]))
    return out


# --------------------------------------------------------------------------------------
# Scene construction for the new tasks (no simulation)
# --------------------------------------------------------------------------------------

def mesh_assets():
    out = {}
    for shape in ins.MESH_SHAPE_NAMES:
        path = mof_env.MESH_DIR / f"{shape}.stl"
        out[shape] = {"sha256": np.array(hashlib.sha256(path.read_bytes()).hexdigest()),
                      "radius": np.array(mof_env.mesh_radius(path))}
    q1, q2 = mof_env.axis_quat(0, 0.3), mof_env.axis_quat(2, -1.1)
    out["quat"] = {"axis_x": q1, "axis_z": q2, "product": mof_env.quat_mul(q1, q2),
                   "identity": mof_env.quat_mul(np.array([1.0, 0, 0, 0]), q2)}
    out["hidden_group"] = np.array(mof_env.HIDDEN_GROUP)
    return out


# Mesh paths are written into the MJCF as given; relative ones keep the golden portable.
_MESHES = {shape: f"meshes/{shape}.stl" for shape in ("moon", "star", "pentagon")}
XML_TEXT_CASES = {
    "reach_n0_meshes": dict(num_blocks=0, robot="default", task="reach", target_size=0.04, shape_meshes=_MESHES),
    "reach_n4_meshes": dict(num_blocks=4, robot="default", task="reach", target_size=0.04, shape_meshes=_MESHES),
    "reach_n2_one_mesh": dict(num_blocks=2, robot="simplified", task="reach", shape_meshes={"star": "s.stl"}),
    "pick_n3_meshes_ignored": dict(num_blocks=3, robot="default", task="pick_place", shape_meshes=_MESHES),
    "pick_n4_fixed_12": dict(num_blocks=4, robot="default", task="pick_place", target_size=0.04, object_size=0.045,
                             fixed_blocks=(1, 2)),
    "pick_n2_fixed_out_of_range": dict(num_blocks=2, robot="default", task="pick_place", fixed_blocks=(5,)),
    "render_n3_fixed_0": dict(num_blocks=3, robot="default", task="render", fixed_blocks=(0,)),
}


def xml_text():
    out = {}
    for name, kwargs in XML_TEXT_CASES.items():
        status, text = _outcome(lambda kw=kwargs: generate_multi_camera_xml(**kw))
        out[name] = {"status": np.array(status), "xml": np.array(text if text is not None else "")}
    return out


# --------------------------------------------------------------------------------------
# Episodes: what each reset of the new tasks draws
# --------------------------------------------------------------------------------------

EPISODE_ENVS = {
    # name: (environment, task, num_distractors, kwargs)
    "reach_multicolor_n0": ("Reach", "Multicolor", 0, {}),
    "reach_multicolor_n4": ("Reach", "Multicolor", 4, {}),
    "push_multicolor_n2": ("Push", "Multicolor", 2, {}),
    "pick_multicolor_n4": ("Pick", "Multicolor", 4, {}),
    "reach_shape_n1": ("Reach", "MulticolorShape", 1, {}),
    "reach_shape_n4": ("Reach", "MulticolorShape", 4, {}),
    "reach_shape_train_n4": ("Reach", "MulticolorShape_Train", 4, {}),
    "reach_shape_val_n2": ("Reach", "MulticolorShape_Val", 2, {}),
    "reach_shape_custom_val": ("Reach", "MulticolorShape", 2,
                               {"split": "val", "heldout_pairs": [["red", "star"], ["blue", "moon"]]}),
    "stack_onto1_n3": ("Stack", "Onto1", 3, {}),
    "stack_onto2fixed_n0": ("Stack", "Onto2Fixed", 0, {}),
    "pick_red_n2": ("Pick", "Red", 2, {}),
}


def text_episodes():
    """15 resets per env: instruction, instructed colour / shape / base, the episode info
    and what the RNG yields next (pins the order and number of draws)."""
    out = {}
    for name, (environment, task, n, kwargs) in EPISODE_ENVS.items():
        env = scenarios.make_unwrapped(environment, task, n, **kwargs)
        env.seed(21)
        rows = []
        for _ in range(15):
            env.reset()
            info = env.episode_info()
            goal_height = info.pop("goal_height", np.nan)  # from the goal and the settled blocks: physics
            rows.append((env.instruction, _json(info), env.target_color, env.target_shape,
                         getattr(env, "base_color", -2), goal_height))
        out[name] = {
            "instruction": np.array([r[0] for r in rows]),
            "episode_info": np.array([r[1] for r in rows]),
            "phys": {"goal_height": np.array([r[5] for r in rows], dtype=float)},
            "target_color": np.array([r[2] for r in rows]),
            "target_shape": np.array([r[3] for r in rows]),
            "base_color": np.array([r[4] for r in rows]),
            "rng_next": np.array(env.np_random.randint(2 ** 31, size=3)),
            "constructed_instruction": np.array(
                scenarios.make_unwrapped(environment, task, n, **kwargs).instruction),
        }
    return out


def text_errors():
    """Invalid arguments of the new tasks: where (construction or reset) and how they fail."""
    def shape_no_same_color_distractor():
        env = scenarios.make_unwrapped("Reach", "MulticolorShape", 1, split="train",
                                       heldout_pairs=[("red", s) for s in ins.MULTISHAPE_NAMES[1:]])
        env.target_pairs = [(ins.COLOR_NAMES.index("red"), 0)]
        env.seed(0)
        env.reset()

    def shape_too_many_held_out():
        env = scenarios.make_unwrapped("Reach", "MulticolorShape", 4, split="train",
                                       heldout_pairs=[(c, s) for c in ins.COLOR_NAMES for s in ins.MULTISHAPE_NAMES])
        env.seed(0)
        env.reset()

    def reset(*args, **kwargs):
        return lambda: scenarios.make(*args, **kwargs).reset()

    return {
        "shape_split_test": _status(reset("Reach", "MulticolorShape", 2, split="test")),
        "multicolor_split_train": _status(reset("Reach", "Multicolor", 2, split="train")),
        "red_split_val": _status(reset("Reach", "Red", 2, split="val")),
        "shape_unknown_heldout_color": _status(reset("Reach", "MulticolorShape", 2, heldout_pairs=[("cyan", "star")])),
        "shape_no_same_color_distractor": _status(shape_no_same_color_distractor),
        "shape_everything_held_out": _status(shape_too_many_held_out),
        "pick_shape_task": _status(reset("Pick", "Multicolor", 1, task="MulticolorShape")),
        "push_stack_task": _status(reset("Push", "Red", 1, task="Onto1")),
        "stack_red_task": _status(reset("Stack", "Onto1", 1, task="Red")),
        "stack_unknown_reward": _status(lambda: scenarios.make("Stack", "Onto1", 0, reward_type="Shaped")),
        "stack_n5_unregistered": _status(lambda: scenarios.make("Stack", "Onto1", 5)),
        "shape_pick_unregistered": _status(lambda: scenarios.make("Pick", "MulticolorShape", 1)),
        "odd_n1_unregistered": _status(lambda: scenarios.make("Reach", "Odd", 1)),
    }


def unstable_step():
    """A step that raises MujocoException ends the episode: reward 0, the env back in its
    initial state, info without the per-step quantities."""
    out = {}
    own_step = fetch_env.FetchEnv.__dict__.get("step")  # else inherited from RobotEnv

    def explode(self, action):
        raise backend.MujocoException("forced instability")

    for environment, task in (("Reach", "Multicolor"), ("Pick", "Multicolor"), ("Push", "Red"),
                              ("Stack", "Onto2"), ("Reach", "MulticolorShape")):
        env = scenarios.make_unwrapped(environment, task, 2)
        scenarios.reset(env, 3)
        env.step(np.array([0.5, -0.5, 0.2, 1.0]))
        fetch_env.FetchEnv.step = explode
        try:
            obs, reward, done, info = env.step(np.zeros(4))
        finally:
            if own_step is None:
                del fetch_env.FetchEnv.step
            else:
                fetch_env.FetchEnv.step = own_step
        out[f"{environment}_{task}"] = {
            "reward": np.array(reward), "done": np.array(done),
            "info": np.array(_json(info)),
            "phys": {"observation": np.array(obs["observation"]),
                     "qpos": backend.data_field(env.sim, "qpos")},
            "initial_qpos_equal": np.array(np.array_equal(backend.data_field(env.sim, "qpos"),
                                                          np.asarray(env.initial_state.qpos))),
        }
    return out


PORT_ONLY_KWARGS = ("zero_object_velocities",)  # an option the port adds (see test_port.py)


def text_pickling():
    """EzPickle keeps the new constructor arguments (split, held-out pairs, Stack task)."""
    out = {}
    for name, (environment, task, n, kwargs) in {
            "shape_val_custom": ("Reach", "MulticolorShape", 2,
                                 {"split": "val", "heldout_pairs": [("red", "star"), ("blue", "moon")]}),
            "stack_onto2fixed": ("Stack", "Onto2Fixed", 1, {}),
            "push_multicolor": ("Push", "Multicolor", 3, {})}.items():
        env = scenarios.make_unwrapped(environment, task, n, **kwargs)
        clone = pickle.loads(pickle.dumps(env))
        scenarios.reset(env, 5)
        scenarios.reset(clone, 5)
        kwargs = {k: v for k, v in clone._ezpickle_kwargs.items() if k not in PORT_ONLY_KWARGS}
        out[name] = {"args": np.array(repr(clone._ezpickle_args[1:])),
                     "kwargs": np.array(repr(sorted(kwargs.items()))),
                     "same_instruction": np.array(env.instruction == clone.instruction),
                     "instruction": np.array(clone.instruction)}
    return out


def language_env():
    """LanguageWrapper on the real environments, through gym.make: tokens per step, the
    language info, instructions across episodes."""
    out = {}
    for environment, task, n, steps in (("Push", "Multicolor", 2, (30, 12)), ("Reach", "MulticolorShape", 3, (26,)),
                                        ("Stack", "Onto1Fixed", 1, (24,)), ("Pick", "Red", 1, (8,))):
        wrapper = LanguageWrapper(scenarios.make(environment, task, n), repeat_task_every=10)
        wrapper.seed(4)
        wrapper.action_space.seed(4)
        tokens, pieces, prefixes, instructions = [], [], [], []
        for k in steps:
            obs = wrapper.reset()
            tokens.append(int(obs["token"]))
            for _ in range(k):
                obs, _, done, info = wrapper.step(wrapper.action_space.sample())
                tokens.append(int(obs["token"]))
                pieces.append(info["log_token_piece"])
                prefixes.append(info["log_stream_prefix"])
            instructions.append(info["instruction"])
        out[f"{environment}_{task}"] = {
            "tokens": np.array(tokens), "pieces": np.array(pieces), "prefixes": np.array(prefixes),
            "instructions": np.array(instructions),
            "obs_keys": np.array(sorted(obs)),
            "space_keys": np.array(sorted(wrapper.observation_space.spaces)),
        }
    return out


# --------------------------------------------------------------------------------------
# Per-step metrics in info, on scripted episodes
# --------------------------------------------------------------------------------------

def _trace(rows):
    """{key: array over steps} from a list of per-step dicts (lists joined with ",")."""
    keys = sorted(set().union(*rows))
    out = {}
    for key in keys:
        values = [row.get(key, "<missing>") for row in rows]
        values = [",".join(v) if isinstance(v, list) else v for v in values]
        out[key.replace("/", "_")] = np.array(values)
    return out


def info_controller(environment, task, n, reward_type, seed):
    """The scripted Reach / Push / Pick controller; the info of every step."""
    env = scenarios.make_unwrapped(environment, task, n, reward_type)
    obs = scenarios.reset(env, seed)
    controller = scenarios.CONTROLLERS[scenarios.kind_of(env)]()
    steps = gym.spec(scenarios.env_id(environment, task, n, reward_type)).max_episode_steps
    rows = []
    for _ in range(steps):
        obs, reward, done, info = env.step(controller(obs))
        rows.append({**info, "reward": float(reward)})
    return {"info": _trace(rows), "goal": np.array(env.goal)}


def info_stack(task, n, reward_type, seed):
    """The dev tests' scripted stack; per step the info, the reward and every reward type."""
    env = scenarios.make_unwrapped("Stack", task, n, reward_type)
    scenarios.reset(env, seed)
    rows = []

    def on_step(action, obs, reward, done, info):
        rows.append({**info, "reward": float(reward), "done": bool(done),
                     "staged_reward": float(env.staged_reward()), "maniskill_reward": float(env.maniskill_reward()),
                     "goal_x": float(env.goal[0]), "goal_y": float(env.goal[1]), "goal_z": float(env.goal[2])})

    scenarios.follow_plan(env, scenarios.stack_plan(env.sim.data.get_site_xpos("object0").copy(), env.goal.copy()),
                          on_step)
    return {"info": _trace(rows)}


def _move_block(env, name, pos=None, yaw=None):
    qpos = env.sim.data.get_joint_qpos(f"{name}:joint").copy()
    if pos is not None:
        qpos[:3] = pos
    if yaw is not None:
        qpos[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    env.sim.data.set_joint_qpos(f"{name}:joint", qpos)
    env.sim.forward()


def info_stack_events():
    """Stack situations from the dev tests: blocks off the table, the base pushed, knocked
    over, the tower knocked apart, object0 dropped onto the base off-centre."""
    out = {}

    def steps(env, k, action=None):
        rows = []
        for _ in range(k):
            obs, reward, done, info = env.step(np.zeros(4) if action is None else action(env))
            rows.append({**info, "reward": float(reward), "done": bool(done)})
        return _trace(rows)

    for task, name in (("Onto1", "object0"), ("Onto1", "object1"), ("Onto2", "object2"), ("Onto2Fixed", "object0"),
                       ("Onto1", "object2"), ("Onto2", "object3")):
        env = scenarios.make_unwrapped("Stack", task, 1)
        scenarios.reset(env, 0)
        _move_block(env, name, [1.3, 0.25, env.height_offset - 0.2])
        out[f"off_table_{task}_{name}"] = steps(env, 2)

    for task in ("Onto1", "Onto1Fixed", "Onto2Fixed"):
        env = scenarios.make_unwrapped("Stack", task, 0)
        scenarios.reset(env, 0)
        for level, name in enumerate(env.tower_names):
            env._set_object_xy(name, [1.3, 0.65], level)
        env._set_object_xy("object0", [1.3, 0.95])
        env.base_start_xy = np.array([1.3, 0.65])
        side = env.sim.data.get_site_xpos(env.base_name).copy() + [0, -0.12, 0]
        rows = []
        scenarios.follow_plan(env, [(side + [0, 0, 0.1], -1.0, 15), (side, -1.0, 15), (side + [0, 0.17, 0], -1.0, 20)],
                              lambda a, o, r, d, i: rows.append({**i, "reward": float(r), "done": bool(d)}))
        out[f"push_base_{task}"] = _trace(rows)

    env = scenarios.make_unwrapped("Stack", "Onto1", 0)
    scenarios.reset(env, 0)
    _move_block(env, "object1", env.sim.data.get_site_xpos("object1").copy() + [0, 0, 0.05])
    qpos = env.sim.data.get_joint_qpos("object1:joint").copy()
    qpos[3:] = [np.cos(np.pi / 6), np.sin(np.pi / 6), 0, 0]
    env.sim.data.set_joint_qpos("object1:joint", qpos)
    env.sim.forward()
    out["knocked_over"] = steps(env, 25)

    env = scenarios.make_unwrapped("Stack", "Onto2", 0)
    scenarios.reset(env, 0)
    env._set_object_xy("object1", [1.3, 0.65])
    env._set_object_xy("object2", [1.3, 0.85])
    env._set_object_xy("object0", [1.3, 0.85], level=1)
    out["tower_apart"] = steps(env, 25)

    for label, offset in (("corner", (0.4, 0.4)), ("past_edge", (0.6, 0.0))):
        env = scenarios.make_unwrapped("Stack", "Onto1Fixed", 0)
        scenarios.reset(env, 0)
        side = 2 * env.object_size
        env._set_object_xy("object1", [1.3, 0.75])
        env._set_object_xy("object0", [1.3, 1.0])
        base = env.sim.data.get_site_xpos("object1").copy()
        away = base + [0, -0.25, 0.3]
        steps(env, 15, lambda e: scenarios.move_towards(e, away, 0.0))
        _move_block(env, "object0", base + [offset[0] * side, offset[1] * side, side + 0.001])
        out[f"xy_tolerance_{label}"] = steps(env, 25, lambda e: scenarios.move_towards(e, away, 0.0))
    return out


def info_grasp_events():
    """Grasp situations from the dev tests: edge pinch, fingers beside the block, a block
    resting on a distractor, a rotated block, a push with closed fingers."""
    out = {}

    def run(env, plan):
        rows = []
        scenarios.follow_plan(env, plan, lambda a, o, r, d, i: rows.append({**i, "reward": float(r)}))
        return _trace(rows)

    env = scenarios.make_unwrapped("Pick", "Red", 0)
    scenarios.reset(env, 4)
    edge = env.sim.data.get_site_xpos("object0").copy() + [0.045 + 0.02 - 0.005, 0, 0]
    out["edge_pinch"] = run(env, [(edge + [0, 0, 0.1], 1.0, 15), (edge, 1.0, 15), (edge, -1.0, 10),
                                  (edge + [0, 0, 0.15], -1.0, 15)])
    env = scenarios.make_unwrapped("Pick", "Red", 0)
    scenarios.reset(env, 4)
    beside = env.sim.data.get_site_xpos("object0").copy() - [0.12, 0, 0]
    out["beside"] = run(env, [(beside + [0, 0, 0.1], 1.0, 15), (beside, 1.0, 15), (beside, -1.0, 10)])
    env = scenarios.make_unwrapped("Pick", "Red", 1)
    scenarios.reset(env, 0)
    _move_block(env, "object0", env.sim.data.get_site_xpos("object1").copy() + [0, 0, 2 * 0.045 + 0.001])
    out["on_distractor"] = run(env, [(env.sim.data.get_site_xpos("robot0:grip").copy(), 1.0, 10)])
    env = scenarios.make_unwrapped("Pick", "Red", 0)
    scenarios.reset(env, 3)
    _move_block(env, "object0", yaw=np.deg2rad(20))
    obj = env.sim.data.get_site_xpos("object0").copy()
    out["rotated"] = run(env, [(obj + [0, 0, 0.1], 1.0, 15), (obj, 1.0, 15), (obj, -1.0, 8),
                               (obj + [0, 0, 0.15], -1.0, 15)])
    env = scenarios.make_unwrapped("Push", "Red", 0)
    scenarios.reset(env, 0)
    obj, goal = env.sim.data.get_site_xpos("object0").copy(), env.goal.copy()
    u = np.append((goal - obj)[:2] / np.linalg.norm((goal - obj)[:2]), 0)
    behind = obj - u * 0.09
    grip = env.sim.data.get_site_xpos("robot0:grip").copy()
    out["push_closed_fingers"] = run(env, [(grip + [0, 0, 0.15], 1.0, 4), (behind + [0, 0, 0.15], 1.0, 8),
                                           (behind + [0, 0, 0.005], 1.0, 6), (goal + [0, 0, 0.005], 1.0, 20)])
    return out


# Positions, distances and rewards over episodes of 50 to 200 steps with contacts; speeds
# (and the ManiSkill reward, which has 1 - tanh(10 * speed) in it) vary more.
INFO_ATOL = 5e-3
INFO_SPEED_ATOL = 0.03          # m/s
INFO_SPEED_KEYS = ("object_speed", "maniskill_reward")
# The flags are thresholds on contacts and distances: near a threshold a tiny physics
# difference flips one step. On the port they must agree on this fraction of the steps.
INFO_AGREEMENT = 0.95


def compare_info(actual, golden, policy):
    """Numbers within INFO_ATOL; flags, counts and names on INFO_AGREEMENT of the steps."""
    if policy.default.exact:
        return goldens.compare(actual, golden, policy)
    results = []
    for key in sorted(set(actual) | set(golden)):
        if key not in actual or key not in golden:
            results.append(KeyResult(key, Tol(), False, np.inf, np.inf,
                                     "missing in actual" if key not in actual else "not in golden"))
            continue
        a, g = np.asarray(actual[key]), golden[key]
        if a.shape != g.shape:
            results.append(KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}"))
        elif g.dtype.kind == "f":
            speed = key.rsplit(goldens.SEP, 1)[-1] in INFO_SPEED_KEYS
            results.append(goldens.compare_key(key, a, g, Tol(atol=INFO_SPEED_ATOL if speed else INFO_ATOL)))
        else:
            agree = float(np.mean(a == g)) if g.size else 1.0
            ok = agree >= INFO_AGREEMENT
            results.append(KeyResult(key, Tol(atol=1 - INFO_AGREEMENT), ok, 1.0 - agree, 0.0,
                                     "" if ok else f"agree on {agree:.1%} of steps"))
    return results


register("pure_instructions", "pure", instruction_set)
register("pure_embedding_cache", "pure", embedding_cache)
register("pure_language_wrapper", "pure", language_wrapper)
register("pure_mesh_assets", "pure", mesh_assets)
register("pure_xml_text", "pure", xml_text, compare=probes_pure.compare_xml)
register("render_language_overlay", "render", language_overlay, compare=probes_render.compare_render,
         compare_pinned=probes_render.compare_render_pinned)
register("api_text_episodes", "api", text_episodes)
register("api_text_errors", "api", text_errors)
register("api_unstable_step", "api", unstable_step)
register("api_text_pickling", "api", text_pickling)
register("api_language_env", "api", language_env)

INFO_CONTROLLER_RUNS = {
    "reach_multicolor_n2_s0": ("Reach", "Multicolor", 2, "Dense", 0),
    "reach_shape_n4_s1": ("Reach", "MulticolorShape", 4, "Sparse", 1),
    "push_multicolor_n1_s1": ("Push", "Multicolor", 1, "Dense", 1),
    "push_red_n0_s2": ("Push", "Red", 0, "Sparse", 2),
    "pick_multicolor_n2_s0": ("Pick", "Multicolor", 2, "Dense", 0),
    "pick_red_n1_s1": ("Pick", "Red", 1, "Dense", 1),
    "pick_odd_n2_s3": ("Pick", "Odd", 2, "Sparse", 3),
}
for _name, _args in INFO_CONTROLLER_RUNS.items():
    register(f"info_{_name}", "info", lambda a=_args: info_controller(*a), compare=compare_info)
for _task in scenarios.STACK_TASKS:
    register(f"info_stack_{_task.lower()}_n2", "info", lambda t=_task: info_stack(t, 2, "Dense", 1),
             compare=compare_info)
for _reward in ("Sparse", "Staged", "ManiSkill"):
    register(f"info_stack_onto1fixed_n0_{_reward.lower()}", "info",
             lambda r=_reward: info_stack("Onto1Fixed", 0, r, 1), compare=compare_info)
register("info_stack_events", "info", info_stack_events, compare=compare_info)
register("info_grasp_events", "info", info_grasp_events, compare=compare_info)
