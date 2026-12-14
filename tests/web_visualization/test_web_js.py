"""Run the browser-side display tests with Node when it is installed."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_display_modules():
    tests = sorted(str(path) for path in Path(__file__).parent.glob("test_*.mjs"))
    result = subprocess.run(["node", "--test", *tests], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
