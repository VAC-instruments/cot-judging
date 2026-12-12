"""Run the folder's smoke test under pytest."""
import subprocess
import sys
from pathlib import Path


def test_smoke():
    here = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "smoke_test.py"], cwd=here, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
