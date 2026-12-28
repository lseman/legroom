import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="requires a full device")
@pytest.mark.parametrize("command", ["compress", "expand", "audit-cache", "savings"])
def test_stdout_failure_reported_before_shutdown(command, tmp_path):
    args = ["--savings-db", str(tmp_path / "empty.db")] if command == "savings" else []
    with Path("/dev/full").open("wb") as full:
        result = subprocess.run(
            [sys.executable, "-m", "legroom", command, *args],
            input=b"[]", stdout=full, stderr=subprocess.PIPE, check=False,
        )
    assert result.returncode == 1
    assert b"Error:" in result.stderr
    assert b"Exception ignored" not in result.stderr
