"""Probes for what the dev branch adds: language (instructions, the embedding cache,
token streaming, the frame overlay), the Multicolor / MulticolorShape / Stack tasks, and
the per-step metrics in ``info``."""
import hashlib
import json
import pickle
import tempfile
from pathlib import Path
from unittest import mock

import gym
import numpy as np
from PIL import Image
from gym import spaces

from mof_testlib import backend, goldens, probes_pure, probes_render, scenarios
from mof_testlib.goldens import KeyResult, Tol
from mof_testlib.probes_api import _outcome as _status      # exception type name or "ok", as an array
from mof_testlib.probes_pure import _outcome                # ("ok", value) or (exception type name, None)
from mof_testlib.registry import register
from fbc.envs.robotics import fetch_env
import multi_object_fetch.language
from multi_object_fetch import env as mof_env
from multi_object_fetch.language import LanguageWrapper
from multi_object_fetch.language import instructions as ins
from multi_object_fetch.utils.viz import overlay_language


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
    "multicolor_bad_color": ("Reach", "Multicolor", {"color_name": "cerulean"}),  # in no vocabulary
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

    full = (probe.token_cache, probe.embed_cache, probe.token_str_cache)
    with tempfile.TemporaryDirectory() as tmp:
        def bad_cache(name, payload):
            return _status(lambda: LanguageWrapper(FakeEnv(), embeds_path=_write_cache(Path(tmp) / name, payload)))
        no_pad = tuple({k: v for k, v in d.items() if k != "<pad>"} for d in full)
        two_d_pad = (full[0], {**full[1], "<pad>": np.zeros((2, 512), np.float32)}, full[2])
        pad_strings_only = (full[0], full[1], {"<pad>": full[2]["<pad>"]})
        out["errors"] = {
            "unknown_sentence": _status(lambda: stepped("fly to the moon")),
            "empty_instruction": _status(lambda: stepped("")),
            "no_instruction_attribute": _status(lambda: LanguageWrapper(NoInstruction()).reset()),
            "missing_cache_file": _status(lambda: LanguageWrapper(FakeEnv(), embeds_path=Path(tmp) / "none.pkl")),
            "cache_without_token_strings": bad_cache("two.pkl", full[:2]),
            "cache_without_pad": bad_cache("nopad.pkl", no_pad),
            "cache_with_2d_pad": bad_cache("pad2d.pkl", two_d_pad),
            "cache_as_given": bad_cache("same.pkl", full),
            "missing_token_strings_for_sentence": bad_cache("nostr.pkl", pad_strings_only),
        }
        partial = LanguageWrapper(FakeEnv(["reach the red object"]),
                                  embeds_path=_write_cache(Path(tmp) / "nostr2.pkl", pad_strings_only))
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


OVERLAY_LINES = ((0, 28), (28, 64))  # the rows of the instruction and of the token stream
OVERLAY_SHIFT = 3                    # pixels the text may start or end (in height) away from the recording's
OVERLAY_WIDTH, OVERLAY_INK = 1.5, 2  # factors between the widths and the numbers of pixels of the text


def _overlay_text(image, bar_height):
    """Per line, where ``image`` has text: (top, bottom, left, right, pixels). Everything else must be
    ``FakeEnv.FRAME`` under the bar, exactly; None if it is not."""
    frame = Image.fromarray(FakeEnv.FRAME).convert("RGBA")
    bar = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    bar.paste((0, 0, 0, 160), (0, 0, frame.size[0], bar_height + 1))
    empty = np.asarray(Image.alpha_composite(frame, bar).convert("RGB")).astype(int)
    if image.shape != empty.shape or (image < empty).any():  # the text is white
        return None
    text = (image != empty).any(axis=-1)
    lines = []
    for first, last in OVERLAY_LINES:
        rows, columns = np.nonzero(text[first:last])
        if not len(rows):
            return None
        lines.append((first + rows.min(), first + rows.max(), columns.min(), columns.max(), len(rows)))
    return np.array(lines)


def compare_overlay(actual, golden, policy):
    """The overlay without its font, which is the machine's: the bar and the frame exactly, the lines of
    text at the same place with a similar size."""
    images = sorted(k for k in golden if k.startswith("rgb") and k in actual)
    results = goldens.compare({k: v for k, v in actual.items() if k not in images},
                              {k: v for k, v in golden.items() if k not in images}, policy)
    for key in images:
        bar_height = 64 if key == "rgb_overlay_tall_bar" else 56
        a, g = _overlay_text(actual[key], bar_height), _overlay_text(golden[key], bar_height)
        ok = a is not None and g is not None
        if ok:
            width_a, width_g = a[:, 3] - a[:, 2], g[:, 3] - g[:, 2]
            ok = bool((np.abs(a[:, :3] - g[:, :3]) <= OVERLAY_SHIFT).all()
                      and (np.maximum(width_a, width_g) <= OVERLAY_WIDTH * np.minimum(width_a, width_g)).all()
                      and (np.maximum(a[:, 4], g[:, 4]) <= OVERLAY_INK * np.minimum(a[:, 4], g[:, 4])).all())
        message = "" if ok else f"text (top, bottom, left, right, pixels) per line {_rows(a)}, golden {_rows(g)}"
        results.append(KeyResult(key, Tol(atol=OVERLAY_SHIFT), ok, message=message))
    return results


def _rows(lines):
    return "not on the bar" if lines is None else lines.tolist()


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
    return probes_pure.xml_outputs(XML_TEXT_CASES.items())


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
        constructed_instruction = env.instruction
        env.seed(21)
        rows = []
        for _ in range(15):
            env.reset()
            info = scenarios.parity_info(env.episode_info())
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
            "constructed_instruction": np.array(constructed_instruction),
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
        "stack_unknown_reward": _status(lambda: scenarios.make("Stack", "Onto1", 0, reward_type="Smooth")),
        "stack_n5_unregistered": _status(lambda: scenarios.make("Stack", "Onto1", 5)),
        "shape_pick_unregistered": _status(lambda: scenarios.make("Pick", "MulticolorShape", 1)),
        "odd_n1_unregistered": _status(lambda: scenarios.make("Reach", "Odd", 1)),
    }


def unstable_step():
    """A step that raises MujocoException ends the episode: reward 0, info without the per-step
    quantities, the env back in its initial state (2.1; the port goes back to the last good step)."""
    out = {}

    def explode(self, action):
        raise backend.MujocoException("forced instability")

    for environment, task in (("Reach", "Multicolor"), ("Pick", "Multicolor"), ("Push", "Red"),
                              ("Stack", "Onto2"), ("Reach", "MulticolorShape")):
        env = scenarios.make_unwrapped(environment, task, 2)
        scenarios.reset(env, 3)
        env.step(np.array([0.5, -0.5, 0.2, 1.0]))
        with mock.patch.object(fetch_env.FetchEnv, "step", explode):
            obs, reward, done, info = env.step(np.zeros(4))
        out[f"{environment}_{task}"] = {
            "reward": np.array(reward), "done": np.array(done),
            "info": np.array(_json(scenarios.parity_info(info))),
            "phys": {"observation": np.array(obs["observation"]),
                     "qpos": backend.data_field(env.sim, "qpos")},
            "initial_qpos_equal": np.array(np.array_equal(backend.data_field(env.sim, "qpos"),
                                                          np.asarray(env.initial_state.qpos))),
        }
    return out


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
        kwargs = {k: v for k, v in clone._ezpickle_kwargs.items() if k not in scenarios.PORT_ARGUMENTS}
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
    rows = [scenarios.parity_info(row) for row in rows]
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
    steps = gym.spec(scenarios.env_id(environment, task, n, reward_type)).max_episode_steps
    rows = []
    scenarios.run_controller(env, obs, steps, on_step=lambda reward, info: rows.append({**info, "reward": float(reward)}))
    return {"info": _trace(rows), "goal": np.array(env.goal)}


def info_stack(task, n, reward_type, seed):
    """The dev tests' scripted stack; per step the info, the reward, and the Staged and
    ManiSkill rewards."""
    env = scenarios.make_unwrapped("Stack", task, n, reward_type)
    scenarios.reset(env, seed)
    rows = []
    for action in scenarios.plan_actions(env, scenarios.stack_plan(env.sim.data.get_site_xpos("object0").copy(),
                                                                    env.goal.copy())):
        _, reward, done, info = env.step(action)
        rows.append({**info, "reward": float(reward), "done": bool(done),
                     "staged_reward": float(env.staged_reward()), "maniskill_reward": float(env.maniskill_reward()),
                     "goal_x": float(env.goal[0]), "goal_y": float(env.goal[1]), "goal_z": float(env.goal[2])})
    return {"info": _trace(rows)}


def _plan_trace(env, plan, with_done=True):
    """The info and reward (and done) of every step through ``plan``."""
    rows = []
    for action in scenarios.plan_actions(env, plan):
        _, reward, done, info = env.step(action)
        rows.append({**info, "reward": float(reward), **({"done": bool(done)} if with_done else {})})
    return _trace(rows)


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
        out[f"push_base_{task}"] = _plan_trace(
            env, [(side + [0, 0, 0.1], -1.0, 15), (side, -1.0, 15), (side + [0, 0.17, 0], -1.0, 20)])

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
        return _plan_trace(env, plan, with_done=False)

    env = scenarios.make_unwrapped("Pick", "Red", 0)
    scenarios.reset(env, 4)
    edge = env.sim.data.get_site_xpos("object0").copy() + [scenarios.OBJECT_HALF_SIZE + 0.02 - 0.005, 0, 0]
    out["edge_pinch"] = run(env, [(edge + [0, 0, 0.1], 1.0, 15), (edge, 1.0, 15), (edge, -1.0, 10),
                                  (edge + [0, 0, 0.15], -1.0, 15)])
    env = scenarios.make_unwrapped("Pick", "Red", 0)
    scenarios.reset(env, 4)
    beside = env.sim.data.get_site_xpos("object0").copy() - [0.12, 0, 0]
    out["beside"] = run(env, [(beside + [0, 0, 0.1], 1.0, 15), (beside, 1.0, 15), (beside, -1.0, 10)])
    env = scenarios.make_unwrapped("Pick", "Red", 1)
    scenarios.reset(env, 0)
    _move_block(env, "object0", env.sim.data.get_site_xpos("object1").copy() + [0, 0, 2 * scenarios.OBJECT_HALF_SIZE + 0.001])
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


# The flags are thresholds on contacts and distances: near a threshold a tiny physics
# difference flips one step. On the port they must agree on this fraction of the steps.
INFO_AGREEMENT = 0.95


def compare_info(actual, golden, policy):
    """Numbers within the policy's tolerances; flags, counts and names on INFO_AGREEMENT of
    the steps."""
    if policy.default.exact:
        return goldens.compare(actual, golden, policy)
    flags = {k for k in set(actual) & set(golden) if golden[k].dtype.kind != "f"}
    results = goldens.compare({k: v for k, v in actual.items() if k not in flags},
                              {k: v for k, v in golden.items() if k not in flags}, policy)
    tol = Tol(atol=1 - INFO_AGREEMENT)
    for key in sorted(flags):
        a, g = np.asarray(actual[key]), golden[key]
        if a.shape != g.shape:
            results.append(KeyResult(key, tol, False, np.inf, np.inf, f"shape {a.shape} != golden {g.shape}"))
            continue
        agree = float(np.mean(a == g)) if g.size else 1.0
        ok = agree >= INFO_AGREEMENT
        results.append(KeyResult(key, tol, ok, 1.0 - agree, 0.0, "" if ok else f"agree on {agree:.1%} of steps"))
    return results


def compare_embedding_cache(actual, golden, policy):
    """Every sentence of 2.1 has the same tokens and embedding; the port has more sentences."""
    if not backend.IS_REFERENCE:
        actual, old = dict(actual), set(golden["sentences"].tolist())
        per_sentence = np.split(actual["tokens"], np.cumsum(actual["num_tokens"])[:-1])
        actual["tokens"] = np.concatenate([t for s, t in zip(actual["sentences"].tolist(), per_sentence) if s in old])
    return goldens.compare_grown(prefixes=["sentences_txt"], cache_keys=[], sentences=[
        "num_tokens", "pieces", "embed_shape", "embed_sum", "embed_sumsq", "embed_first"])(actual, golden, policy)


register("pure_instructions", "pure", instruction_set, compare=goldens.compare_grown(
    prefixes=["names/mesh_shapes", "names/multishapes", "names/heldout"], **{"table/keys": ["table/sentences"]}))
register("pure_embedding_cache", "pure", embedding_cache, compare=compare_embedding_cache)
register("pure_language_wrapper", "pure", language_wrapper)
register("pure_mesh_assets", "pure", mesh_assets, compare=goldens.compare_without("circle/*", "triangle/*", "heart/*"))
register("pure_xml_text", "pure", xml_text, compare=probes_pure.compare_xml)
register("render_language_overlay", "render", language_overlay, compare=compare_overlay)
register("api_text_episodes", "api", text_episodes, compare=goldens.compare_without("reach_shape_*"))
register("api_text_errors", "api", text_errors)
# The port returns to the last good step instead (test_port.py).
register("api_unstable_step", "api", unstable_step,
         compare=goldens.compare_without("*/phys/*", "*/initial_qpos_equal", "Reach_MulticolorShape/*"))
register("api_text_pickling", "api", text_pickling)
register("api_language_env", "api", language_env, compare=goldens.compare_without("Reach_MulticolorShape/*"))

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
for _reward in ("Sparse", "Staged", "ManiSkill", "Shaped", "LiftRamp"):
    register(f"info_stack_onto1fixed_n0_{_reward.lower()}", "info",
             lambda r=_reward: info_stack("Onto1Fixed", 0, r, 1), compare=compare_info)
register("info_stack_events", "info", info_stack_events, compare=compare_info)
register("info_grasp_events", "info", info_grasp_events, compare=compare_info)
