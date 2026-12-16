import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from mof_testlib import backend, registry  # noqa: E402

registry.load_all()


def pytest_report_header(config):
    from mof_testlib.bootstrap import FBC_DIR, MOF_DIR
    return [f"multi_object_fetch under test: {MOF_DIR}", f"fetch_block_construction under test: {FBC_DIR}",
            f"simulator backend: {backend.BACKEND}"]
