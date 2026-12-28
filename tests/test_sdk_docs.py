import json
import subprocess
import sys
import tomllib
from pathlib import Path


def test_documented_sdk_module_serves_example():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    module = project["scripts"]["legroom-sdk"].split(":")[0]
    guide = (root / "docs/cli.md").read_text(encoding="utf-8")
    assert f"python -m {module}" in guide
    example = guide.split("### SDK worker", 1)[1].split("```json\n", 1)[1].split("```", 1)[0]
    request = json.loads(example)
    result = subprocess.run(
        [sys.executable, "-m", module], input=example, text=True,
        capture_output=True, timeout=30, check=True,
    )
    response = json.loads(result.stdout)
    assert response["ok"] and response["id"] == request["id"]
    assert "stats.metadata.messages" in guide
    assert response["stats"]["metadata"]["messages"] == request["messages"]
