"""The project's basic check. Work joins the current version only if nothing here stops passing.

python scripts/check.py          everything
python scripts/check.py "tests"
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*cmd: str, cwd: str = ".", **env: str) -> None:
    """Run one command in the project and fail the check if it fails."""
    exe = shutil.which(cmd[0]) or cmd[0]
    full_env = {**os.environ, "PYTHONUTF8": "1", **env}
    subprocess.run([exe, *cmd[1:]], cwd=ROOT / cwd, env=full_env, check=True)  # noqa: S603


def tests() -> None:
    run("uv", "run", "--quiet", "--with", "pytest-xdist", "pytest", "-q", "-n", "4")


CHECKS = {"tests": tests}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        try:
            CHECKS[name]()
        except (subprocess.SubprocessError, OSError) as error:
            sys.exit(f"check failed: {name}: {error}")
        print(f"check passed: {name}", flush=True)  # noqa: T201
