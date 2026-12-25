#!/usr/bin/env python3
"""Explicit JSON-over-stdio model replay; never selected by a fixture itself."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legroom._json import strict_loads  # noqa: E402
from legroom.analysis.model_replay import (  # noqa: E402
    ModelAnswerRunner,
    ModelReplayConfig,
)
from legroom.analysis.task_replay import TaskReplayRequest, TaskRunResult  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True, help="API base including /v1, without /chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--require-evidence-control", action="store_true",
                        help="Require a usable question-only control that does not answer correctly")
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument("--token-limit-field", choices=("max_completion_tokens", "max_tokens"),
                        default="max_completion_tokens")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024:
            raise ValueError("replay request exceeds capture limit")
        document = strict_loads(raw)
        if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
                or document["schema_version"] != 1 or not isinstance(document.get("fixture"), str)
                or not isinstance(document.get("task"), dict)):
            raise ValueError("invalid replay envelope")
        for name in ("original_messages", "compressed_messages"):
            messages = document.get(name)
            if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
                raise ValueError("replay messages must be arrays of objects")
        config = ModelReplayConfig(
            api_base=args.api_base, model=args.model, api_key=os.environ.get(args.api_key_env),
            timeout_seconds=args.timeout, max_completion_tokens=args.max_completion_tokens,
            token_limit_field=args.token_limit_field, require_evidence_control=args.require_evidence_control,
        )
        request = TaskReplayRequest(1, document["fixture"], str(document.get("description", "")),
                                    document["original_messages"], document["compressed_messages"], document["task"])
        result = ModelAnswerRunner(config).run(request)
    except (ValueError, TypeError, RecursionError):
        result = TaskRunResult(0.0, False, {"runner_error": "invalid_replay_input_or_configuration"})
    json.dump(asdict(result), sys.stdout, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
