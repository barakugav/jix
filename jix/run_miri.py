import os
import subprocess
import sys
from pathlib import Path

proptest_env = {
    "PROPTEST_DISABLE_FAILURE_PERSISTENCE": "true",
    "PROPTEST_CASES": "4",
}
miri_flags = [
    "-Zmiri-tree-borrows",
    *(f"-Zmiri-env-forward={k}" for k in proptest_env),
    os.environ.get("MIRIFLAGS", ""),
]
subprocess.check_call(
    ["cargo", "+nightly", "miri", "test", *sys.argv[1:]],
    env={**proptest_env, **os.environ, "MIRIFLAGS": " ".join(miri_flags).strip()},
    cwd=Path(__file__).parent.resolve(),
)
