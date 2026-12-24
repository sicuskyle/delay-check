import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"


@pytest.mark.parametrize("already_set, expected", [(None, "1"), ("3", "3")])
def test_one_blas_thread_unless_the_user_set_it(already_set, expected):
    # In a process of its own: here numpy is already loaded.
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    env.pop("OPENBLAS_NUM_THREADS", None)
    if already_set:
        env["OPENBLAS_NUM_THREADS"] = already_set
    code = (
        "import sys, delay_check, os; assert 'numpy' not in sys.modules; "
        "print(os.environ['OPENBLAS_NUM_THREADS'])"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.stdout.strip() == expected, result.stderr
