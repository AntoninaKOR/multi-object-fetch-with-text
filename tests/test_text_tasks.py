"""Properties of the dev branch's text tasks that hold under any backend: reproducible
episodes, every registered env usable, the token stream spelling out the instruction,
the instruction set and its embedding cache in step.

The exact values are compared with mujoco-py 2.1 by the golden probes (probes_text)."""
import pathlib
import re

import gym
import numpy as np
import pytest

from mof_testlib import backend, scenarios
from mof_testlib.probes_text import FakeEnv
from multi_object_fetch.language import INSTRUCTIONS, LanguageWrapper
from multi_object_fetch.language import instructions as ins

TEXT_TASKS = ("Multicolor", "MulticolorShape(C[0-4]S[0-4])?", *scenarios.STACK_TASKS)
TEXT_IDS = sorted(s.id for s in gym.envs.registry.all()
                  if s.entry_point.startswith("multi_object_fetch")
                  and re.match(f"[A-Z][a-z]+({'|'.join(TEXT_TASKS)})_", s.id))
LEVEL_IDS = [i for i in TEXT_IDS if "MulticolorShapeC" in i]


def test_the_text_tasks_are_registered():
    shape = [i for i in TEXT_IDS if "MulticolorShape" in i]
    stack = [i for i in TEXT_IDS if i.startswith("Stack")]
    multicolor = [i for i in TEXT_IDS if "Multicolor_" in i]
    assert len(multicolor) == 3 * 5 * 2           # Reach / Push / Pick x 0-4 distractors x Sparse / Dense
    environments = ("Reach",) if backend.IS_REFERENCE else ("Reach", "Push")
    assert len(shape) - len(LEVEL_IDS) == len(environments) * 5 * 2 * 3     # x (all pairs, _Train, _Val)
    if not backend.IS_REFERENCE:                           # with n distractors, C{c}S{s} with c + s <= n
        assert len(LEVEL_IDS) == 2 * (1 + 3 + 6 + 10 + 15) * 2 * 3
    assert len(stack) == 4 * 5 * 6                # 4 tasks x 0-4 distractors x 6 reward types
    assert all(i.startswith(environments) for i in shape)
    steps = {"Reach": 100, "Push": 200, "Pick": 200, "Stack": 100}   # Multicolor(Shape): twice the usual
    for env_id in TEXT_IDS:
        assert gym.spec(env_id).max_episode_steps == steps[re.match("[A-Z][a-z]+", env_id)[0]], env_id


# Of the difficulty levels, every Dense env and a sample of the Sparse ones.
@pytest.mark.parametrize("env_id", [i for i in TEXT_IDS if i not in LEVEL_IDS or "Dense" in i]
                         + [i for i in LEVEL_IDS if "Sparse" in i][::9])
def test_every_text_env_constructs_resets_and_steps(env_id):
    env = gym.make(env_id)
    env.seed(0)
    env.action_space.seed(0)
    obs = env.reset()
    # Not observation_space.contains: like all the package's envs they return float64 in float32
    # boxes, and Push / Pick / Stack add robot_state, which the space leaves out.
    spaces = env.observation_space.spaces
    assert all(np.shape(obs[k]) == spaces[k].shape for k in spaces)
    instruction = env.unwrapped.instruction
    assert instruction in set(INSTRUCTIONS.values())
    for _ in range(3):
        obs, reward, done, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and not done
        assert info["unstable"] is False and isinstance(info["success"], (bool, np.bool_))
        assert info["num_distractors"] == env.unwrapped.num_distractors
    assert env.unwrapped.instruction == instruction  # fixed within an episode
    env.close()


@pytest.mark.parametrize("environment, task, n", [("Reach", "Multicolor", 3), ("Push", "Multicolor", 2),
                                                   ("Pick", "Multicolor", 4), ("Reach", "MulticolorShape", 4),
                                                   ("Reach", "MulticolorShape_Val", 2), ("Stack", "Onto2", 2),
                                                   ("Stack", "Onto1Fixed", 1)])
def test_episodes_are_reproducible_from_the_seed(environment, task, n):
    def episodes(seed):
        env = scenarios.make_unwrapped(environment, task, n)
        env.seed(seed)
        out = []
        for _ in range(4):
            obs = env.reset()
            obs, reward, _, info = env.step(np.array([0.3, -0.2, 0.1, 0.5]))
            out.append((env.instruction, info["target_color"], info["target_shape"], obs["observation"], reward))
        return out

    first, again, other = episodes(7), episodes(7), episodes(8)
    np.testing.assert_equal(first, again)
    assert [e[:3] for e in first] != [e[:3] for e in other]


def test_instructions_vary_between_episodes():
    env = scenarios.make_unwrapped("Push", "Multicolor", 2)
    env.seed(0)
    seen = set()
    for _ in range(30):
        env.reset()
        seen.add(env.instruction)
    assert len(seen) > 8


def test_sentences_file_is_the_instruction_set():
    """scripts/embed_offline.py builds the cache from sentences.txt."""
    path = pathlib.Path(ins.__file__).with_name("sentences.txt")
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    assert len(lines) == len(set(lines))
    assert set(lines) == set(INSTRUCTIONS.values())


@pytest.mark.parametrize("instruction", sorted(set(INSTRUCTIONS.values()))[::23])
def test_the_token_stream_spells_out_the_instruction(instruction):
    wrapper = LanguageWrapper(FakeEnv([instruction]), repeat_task_every=0)
    wrapper.reset()
    pieces = [wrapper._last_info["log_token_piece"]]
    info = wrapper._last_info
    while info["log_stream_prefix"] != instruction and len(pieces) < 40:
        _, _, _, info = wrapper.step(np.zeros(4))
        pieces.append(info["log_token_piece"])
    assert info["log_stream_prefix"] == "".join(pieces) == instruction
    _, _, _, info = wrapper.step(np.zeros(4))  # then padding, for good (no repeat)
    for _ in range(30):
        obs, _, _, info = wrapper.step(np.zeros(4))
        assert info["log_language_info"] == LanguageWrapper.PAD and int(obs["token"]) == int(wrapper.empty_token)
        np.testing.assert_array_equal(obs["token_embed"], wrapper.empty_embed)
    assert info["instruction"] == instruction


def test_the_stream_restarts_at_every_reset():
    wrapper = LanguageWrapper(FakeEnv(["push the red object", "reach the red object"]), repeat_task_every=5)
    wrapper.reset()
    for _ in range(2):
        wrapper.step(np.zeros(4))
    assert wrapper._last_info["log_stream_prefix"] == "push the red"
    wrapper.reset()
    assert wrapper._last_info["log_stream_prefix"] == wrapper._last_info["log_token_piece"] == "reach"
    assert wrapper._last_info["instruction"] == "reach the red object"


def test_the_stream_repeats_after_the_pause():
    instruction = "reach the red object"
    wrapper = LanguageWrapper(FakeEnv([instruction]), repeat_task_every=12)
    wrapper.reset()
    starts = [0]
    for t in range(1, 60):
        _, _, _, info = wrapper.step(np.zeros(4))
        if info["log_language_info"] == instruction and info["log_stream_prefix"] == info["log_token_piece"]:
            starts.append(t)
    assert starts == [0, 12, 24, 36, 48]
