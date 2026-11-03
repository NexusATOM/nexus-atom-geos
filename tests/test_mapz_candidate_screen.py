"""Safety screening is independent of numerical acceptance."""

import runpy
from pathlib import Path

SCREEN = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/research/screen_mapz_candidates.py")
)["screen"]


def test_screen_accepts_pure_jax_and_rejects_io_and_callbacks():
    safe = """import jax.numpy as jnp
def checked_compute(x):
    return jnp.maximum(x, 0)
"""
    assert SCREEN(safe)[0]
    for unsafe in (
        "import os\n",
        "def checked_compute(x):\n    open('/tmp/file')\n",
        "import jax\ndef checked_compute(x):\n    jax.debug.print('{}', x)\n",
        "def checked_compute(x):\n    return eval(x)\n",
    ):
        assert not SCREEN(unsafe)[0]


def test_syntax_errors_reach_isolated_evaluator_as_candidate_feedback():
    assert SCREEN("def checked_compute(:\n")[0]


def test_screen_allows_discarding_local_name_but_not_attribute_or_module_delete():
    assert SCREEN("def checked_compute(x):\n    del x\n    return 0\n")[0]
    assert not SCREEN("def checked_compute(x):\n    del x.item\n    return 0\n")[0]
    assert not SCREEN("del x\n")[0]
