"""Record what the original MulticolorShape code registers and draws, for test_prism_reference.py: branch
``heart-shape`` (prism-shapes 9baa935 with the heart shape added and the sphere taken out of Push; before that,
``prism-shapes-selected-object`` b552086, whose Reach info the port's own tests cover).

That branch differs from the port in the robot's joint limits: MuJoCo 4 enforces the ranges of the Fetch arm joints,
which MuJoCo 2.1 did not and fbc switches off. Recorded with them off, as in fbc, its scenes equal the port's exactly.
So give the joints of its ``fetch_block_construction`` ``limited="false"`` in a copy of that package::

    <joint armature="1" damping="50" frictionloss="0" stiffness="0" limited="false">  (assets/fetch/shared.xml)

and run, with an empty HOME (the branch caches the assets there)::

    HOME=<empty folder> PYTHONPATH=<checkout of that branch>:<folder of the copy> python tests/record_prism_reference.py

Records with the MuJoCo version of the environment; the committed data were recorded with mujoco 4.1.0, the version
the port runs on.
"""
import pathlib
import sys

sys.path.insert(1, str(pathlib.Path(__file__).resolve().parent))

import gym  # noqa: E402
import multi_object_fetch  # noqa: E402
import multi_object_fetch.env as mof_env  # noqa: E402
from mof_testlib import goldens, prism_scenes  # noqa: E402


def main():
    under_test = pathlib.Path(__file__).resolve().parent.parent
    if "fbc" in sys.modules or under_test in pathlib.Path(multi_object_fetch.__file__).resolve().parents:
        sys.exit(f"{multi_object_fetch.__file__} is the port: record the original code (see the docstring)")
    model = gym.make(prism_scenes.SCENE_IDS[0]).unwrapped.sim.model
    if model.jnt_limited[model.joint_name2id("robot0:torso_lift_joint")]:
        sys.exit("the arm joints are limited: see the docstring")
    goldens.save("prism/registry", prism_scenes.registry())
    goldens.save("prism/scenes", {env_id: prism_scenes.scenes(env_id) for env_id in prism_scenes.SCENE_IDS})


if __name__ == "__main__":
    main()
