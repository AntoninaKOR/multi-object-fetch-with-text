"""Probes that do not run a simulation: registration, XML generation, colours, CLI parser."""
import contextlib
import io
import json

import numpy as np

from mof_testlib import backend, tolerances
from mof_testlib.goldens import compare, compare_grown
from mof_testlib.registry import register
import gym
from multi_object_fetch import env as mof_env
from multi_object_fetch.assets.generate_multi_camera_xml import generate_multi_camera_xml
from multi_object_fetch.utils.parser import MOFParser

CATEGORY = "pure"


def _outcome(fn):
    """("ok", value) or (exception type name, None)."""
    try:
        return "ok", fn()
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__, None


def registration():
    specs = sorted((s for s in gym.envs.registry.all() if s.entry_point.startswith("multi_object_fetch")),
                   key=lambda s: s.id)
    return {
        "ids": np.array([s.id for s in specs]),
        "entry_points": np.array([s.entry_point for s in specs]),
        "max_episode_steps": np.array([s.max_episode_steps for s in specs]),
        "kwargs": np.array([json.dumps(s._kwargs, sort_keys=True) for s in specs]),
    }


XML_CASES = []
for _task in ("reach", "pick_place", "vbb", "render"):
    for _n in range(0, 9):
        XML_CASES.append((f"{_task}_n{_n}", dict(num_blocks=_n, robot="default", task=_task)))
XML_CASES += [
    ("reach_n3_simplified", dict(num_blocks=3, robot="simplified", task="reach", target_size=0.04)),
    ("pick_n3_simplified", dict(num_blocks=3, robot="simplified", task="pick_place", target_size=0.04,
                                object_size=0.045)),
    ("pick_n2_sizes", dict(num_blocks=2, robot="default", task="pick_place", target_size=0.03, object_size=0.05)),
    ("render_n2_t4", dict(num_blocks=2, robot="default", task="render", num_targets=4)),
    ("render_n7_t9", dict(num_blocks=7, robot="default", task="render", num_targets=9)),
]


def xml_outputs(cases):
    """{name: {status, xml}} for (name, generate_multi_camera_xml kwargs) pairs."""
    out = {}
    for name, kwargs in cases:
        status, text = _outcome(lambda kw=kwargs: generate_multi_camera_xml(**kw))
        out[name] = {"status": np.array(status), "xml": np.array(text if text is not None else "")}
    return out


def xml_generation():
    return xml_outputs(XML_CASES)


def compare_xml(actual, golden, policy):
    """Exact, except for the documented fixes the port makes to the generated MJCF."""
    if not backend.IS_REFERENCE:
        golden = dict(golden)
        for key, value in golden.items():
            if key.endswith("/xml"):
                text = str(value)
                for old, new in tolerances.XML_PORT_FIXES:
                    text = text.replace(old, new)
                golden[key] = np.array(text)
    return compare(actual, golden, policy)


class _Colors(mof_env.ColorsMixin):
    pass


def colours():
    mixin = _Colors()
    colors = mixin.colors
    from colormath.color_conversions import convert_color
    from colormath.color_objects import LabColor, sRGBColor
    labs = [convert_color(sRGBColor(*c), LabColor) for c in colors]
    pairwise = np.array([[mixin.delta_e_cie2000(a, b) for b in labs] for a in labs])
    to_red = np.array([mixin.delta_e_2000_to_red(c) for c in colors])
    return {
        "colors": colors,
        "delta_e_pairwise": pairwise,
        "delta_e_to_red": to_red,
        "reddest_order": np.argsort(to_red, kind="stable"),
    }


PARSER_CASES = {
    "defaults": [],
    "pick_odd": ["--environment", "Pick", "--task", "Odd", "--num_distractors", "3", "--reward_type", "Sparse"],
    "bad_environment": ["--environment", "Slide"],
    "bad_task": ["--task", "Blue"],
    "bad_number": ["--num_distractors", "two"],
    "stack_onto2fixed_maniskill": ["--environment", "Stack", "--task", "Onto2Fixed", "--reward_type", "ManiSkill"],
    "reach_multicolorshape_staged": ["--task", "MulticolorShape", "--reward_type", "Staged", "--num_distractors", "4"],
    "push_multicolor": ["--environment", "Push", "--task", "Multicolor"],
    "bad_reward": ["--reward_type", "Smooth"],
    "bad_stack_task": ["--environment", "Stack", "--task", "Onto3"],
}


def _parse_or_exit(argv):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return "ok", vars(MOFParser().parse_args(argv))
    except SystemExit as exc:
        return f"SystemExit({exc.code})", None


def parser_cases():
    out = {}
    for name, argv in PARSER_CASES.items():
        status, args = _parse_or_exit(argv)
        out[name] = {"status": np.array(status),
                     "args": np.array(json.dumps(args, sort_keys=True) if args is not None else "")}
    return out


register("pure_registration", CATEGORY, registration,
         compare=compare_grown(ids=["entry_points", "max_episode_steps", "kwargs"]))
register("pure_xml", CATEGORY, xml_generation, compare=compare_xml)
register("pure_colors", CATEGORY, colours)
register("pure_parser", CATEGORY, parser_cases)
