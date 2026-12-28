"""Closed-set task instructions for multi-object Fetch."""

from typing import Dict, Optional, Tuple

# Must stay aligned with ColorsMixin.colors index order in env.py.
COLOR_NAMES = (
    "green",
    "dark slate gray",
    "saddle brown",
    "midnight blue",
    "dark green",
    "dark khaki",
    "turquoise",
    "red",
    "orange",
    "yellow",
    "violet red",
    "blue",
    "spring green",
    "thistle",
    "magenta",
    "dodger blue",
)

# The 24-color palette (color_vocab="24color"; Multicolor and MulticolorShape): 7 color terms, each dark, plain and
# light (21 colors, RGB in ColorsMixin.COLORS24, jittered so that "dark" / "light" are no exact offset), then three
# colors named by new words (COLORS24_HARD), for a harder test. Index order = COLORS24 rows.
COLORS24_TERMS = ("red", "orange", "yellow", "green", "turquoise", "blue", "purple")
COLORS24_HARD = ("pink", "gray", "tan")
COLORS24_NAMES = tuple(f"{adjective} {term}".strip() for term in COLORS24_TERMS
                       for adjective in ("dark", "", "light")) + COLORS24_HARD
COLOR_VOCABS = {"classic": COLOR_NAMES, "24color": COLORS24_NAMES}
# color_split (24-color palette). "train": every object has one of COLORS24_TRAIN: three terms with all three
# shades, a (dark, plain) pair, a (plain, light) pair, one dark only and one light only. "val": the target has one of
# COLORS24_VAL, each an unseen (adjective, term) combination of words seen in training; the others any of the 21.
# "hard": the target has one of COLORS24_HARD; the others any other of the 24. None: any of the 21.
COLORS24_VAL = ("light orange", "dark purple", "turquoise", "light turquoise", "dark yellow", "yellow")
COLORS24_TRAIN = tuple(name for name in COLORS24_NAMES[:21] if name not in COLORS24_VAL)
COLOR_SPLITS = ("train", "val", "hard")
# Every color name an instruction may use.
ALL_COLOR_NAMES = tuple(dict.fromkeys(COLOR_NAMES + COLORS24_NAMES))

# Must stay aligned with ColorsMixin.shape_geoms index order in env.py.
SHAPE_NAMES = ("sphere", "cube")
# Shapes rendered from meshes (multi_object_fetch/assets/meshes/<name>.stl): the Language Table blocks, then prisms
# in their style (scripts/make_prism_meshes.py). New shapes go at the end, so earlier held-out pairs stay the same.
MESH_SHAPE_NAMES = ("moon", "star", "pentagon", "circle", "triangle", "heart")
# MulticolorShape: the primitive shapes, then the mesh shapes.
MULTISHAPE_NAMES = SHAPE_NAMES + MESH_SHAPE_NAMES
# Environments with a MulticolorShape task: shapes as Reach sites, or as objects to push.
MULTICOLORSHAPE_ENVIRONMENTS = ("Reach", "Push")
# MulticolorShape (color name, shape name) pairs kept out of training (split="train") and used as targets for
# validation (split="val"): 4 of the 16 colors per shape, shifting by 4 colors per shape, so with 8 shapes every
# color is held out for exactly 2 shapes and still appears in training with 6.
MULTICOLORSHAPE_HELDOUT = tuple(
    (COLOR_NAMES[(4 * s + k) % len(COLOR_NAMES)], shape)
    for s, shape in enumerate(MULTISHAPE_NAMES)
    for k in range(4)
)

_ACTION = {
    "Reach": "reach",
    "Push": "push",
    "Pick": "pick up",
}

_TARGET = {
    "Red": "the red object",
    "Reddest": "the reddest object",
    "Odd": "the odd one out",
    "OddGroups": "the odd one out",
}

# Stack tasks name the block to move and the block to put it on (for Onto2, the top block of the tower).
STACK_TASKS = ("Onto1", "Onto1Fixed", "Onto2", "Onto2Fixed")


def build_instruction(
    environment: str, task: str, color_name: Optional[str] = None, shape_name: Optional[str] = None,
    base_color_name: Optional[str] = None,
) -> str:
    """Return the canonical English instruction for an environment/task pair.

    For Multicolor, pass ``color_name`` (from COLOR_NAMES, or from COLORS24_NAMES) chosen for this episode.
    For MulticolorShape, also pass ``shape_name`` (from MULTISHAPE_NAMES).
    For Stack, also pass ``base_color_name``, the color of the block to stack onto.
    """
    if environment == "Stack":
        if task not in STACK_TASKS:
            raise ValueError(f"Unknown task: {task}")
        for name in (color_name, base_color_name):
            if name not in COLOR_NAMES:
                raise ValueError(f"Unknown color name: {name}")
        return f"put the {color_name} block on the {base_color_name} block"
    if environment not in _ACTION:
        raise ValueError(f"Unknown environment: {environment}")
    if task == "MulticolorShape":
        if color_name not in ALL_COLOR_NAMES:
            raise ValueError(f"Unknown color name: {color_name}")
        if shape_name not in MULTISHAPE_NAMES:
            raise ValueError(f"Unknown shape name: {shape_name}")
        return f"{_ACTION[environment]} the {color_name} {shape_name}"
    if task == "Multicolor":
        if color_name is None:
            raise ValueError("Multicolor requires color_name")
        if color_name not in ALL_COLOR_NAMES:
            raise ValueError(f"Unknown color name: {color_name}")
        return f"{_ACTION[environment]} the {color_name} object"
    if task not in _TARGET:
        raise ValueError(f"Unknown task: {task}")
    return f"{_ACTION[environment]} {_TARGET[task]}"


INSTRUCTIONS: Dict[Tuple[str, ...], str] = {
    (environment, task): build_instruction(environment, task)
    for environment in _ACTION
    for task in _TARGET
}

# Episode-varying Multicolor utterances for all environments.
INSTRUCTIONS.update(
    {
        (environment, "Multicolor", color_name): build_instruction(
            environment, "Multicolor", color_name=color_name
        )
        for environment in _ACTION
        for color_name in COLOR_NAMES
    }
)

# Episode-varying Stack utterances: every ordered pair of distinct colors.
INSTRUCTIONS.update(
    {
        ("Stack", task, color_name, base_color_name): build_instruction(
            "Stack", task, color_name=color_name, base_color_name=base_color_name
        )
        for task in STACK_TASKS
        for color_name in COLOR_NAMES
        for base_color_name in COLOR_NAMES
        if color_name != base_color_name
    }
)

INSTRUCTIONS.update(
    {
        (environment, "MulticolorShape", color_name, shape_name): build_instruction(
            environment, "MulticolorShape", color_name=color_name, shape_name=shape_name
        )
        for environment in MULTICOLORSHAPE_ENVIRONMENTS
        for color_name in COLOR_NAMES
        for shape_name in MULTISHAPE_NAMES
    }
)

# 24-color names that are not classic names (the others' sentences are above), same key layout.
_NEW_COLORS24_NAMES = tuple(name for name in COLORS24_NAMES if name not in COLOR_NAMES)
INSTRUCTIONS.update(
    {
        (environment, "Multicolor", color_name): build_instruction(environment, "Multicolor", color_name=color_name)
        for environment in _ACTION
        for color_name in _NEW_COLORS24_NAMES
    }
)
INSTRUCTIONS.update(
    {
        (environment, "MulticolorShape", color_name, shape_name): build_instruction(
            environment, "MulticolorShape", color_name=color_name, shape_name=shape_name
        )
        for environment in MULTICOLORSHAPE_ENVIRONMENTS
        for color_name in _NEW_COLORS24_NAMES
        for shape_name in MULTISHAPE_NAMES
    }
)
