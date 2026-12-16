"""Select which copies of ``multi_object_fetch`` and ``fetch_block_construction`` are under test.

``MOF_PACKAGE_ROOT`` names a directory that contains the ``multi_object_fetch`` package
(the mujoco-py 2.1 reference or the port). It defaults to the repository that holds
this test suite. ``FBC_PACKAGE_ROOT``, if set, does the same for
``fetch_block_construction``; otherwise the installed one is used.

``HOME`` is redirected to a temporary directory before anything is imported: the
environments copy their assets to ``~/.cache/multi_object_fetch``, and the tests must
neither read a stale copy nor leave one behind.
"""
import atexit
import os
import pathlib
import shutil
import sys
import tempfile
import warnings

TESTS_DIR = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
PACKAGE_ROOT = pathlib.Path(os.environ.get("MOF_PACKAGE_ROOT", REPO_ROOT)).resolve()
FBC_ROOT = os.environ.get("FBC_PACKAGE_ROOT")
FBC_ROOT = pathlib.Path(FBC_ROOT).resolve() if FBC_ROOT else None

HOME = pathlib.Path(tempfile.mkdtemp(prefix="mof-tests-home-"))
os.environ["HOME"] = str(HOME)
atexit.register(shutil.rmtree, HOME, ignore_errors=True)
CACHE_DIR = HOME / ".cache" / "multi_object_fetch"

# gym 0.17 and old numpy idioms emit deprecation noise that hides real output.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Box bound precision lowered.*")

for _position, _path in enumerate(p for p in (PACKAGE_ROOT, FBC_ROOT, TESTS_DIR) if p is not None):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(_position, str(_path))

import fetch_block_construction  # noqa: E402
import multi_object_fetch  # noqa: E402  (registers the gym envs)


def _check_origin(module, root, variable):
    origin = pathlib.Path(module.__file__).resolve()
    if root is not None and root not in origin.parents:
        raise RuntimeError(f"{module.__name__} was imported from {origin}, not from {variable}={root}")
    return origin.parent


MOF_DIR = _check_origin(multi_object_fetch, PACKAGE_ROOT, "MOF_PACKAGE_ROOT")
FBC_DIR = _check_origin(fetch_block_construction, FBC_ROOT, "FBC_PACKAGE_ROOT")


def subprocess_env():
    """Environment for a child Python that must see the same packages and HOME."""
    env = dict(os.environ)
    paths = [str(p) for p in (PACKAGE_ROOT, FBC_ROOT) if p is not None]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env
