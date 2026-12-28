"""Record what branch ``prism-shapes-selected-object`` (b552086) registers and draws, for test_prism_reference.py.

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
    if "fbc" in sys.modules or not hasattr(mof_env, "select_object"):
        sys.exit(f"{multi_object_fetch.__file__} is not branch prism-shapes-selected-object")
    model = gym.make(prism_scenes.SCENE_IDS[0]).unwrapped.sim.model
    if model.jnt_limited[model.joint_name2id("robot0:torso_lift_joint")]:
        sys.exit("the arm joints are limited: see the docstring")
    goldens.save("prism/registry", prism_scenes.registry())
    goldens.save("prism/scenes", {env_id: prism_scenes.scenes(env_id) for env_id in prism_scenes.SCENE_IDS})


if __name__ == "__main__":
    main()
