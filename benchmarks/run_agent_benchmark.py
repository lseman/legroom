"""Execute independent original/compressed agent trajectories with an explicit runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legroom import CompressConfig, compress_planned, evaluate_agent_tasks  # noqa: E402
from legroom.analysis.evaluation import EvaluationSuite  # noqa: E402
from legroom.analysis.task_replay import SubprocessTaskRunner  # noqa: E402
from legroom.integration.provider_cache import CachePricing  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument(
        "--runner-command", required=True, help="Standalone agent runner, split without a shell"
    )
    parser.add_argument("--runner-cwd", type=Path)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument(
        "--input-price", type=float, required=True, help="Price per million uncached input tokens"
    )
    parser.add_argument("--cached-input-price", type=float, required=True)
    parser.add_argument("--target-budget", type=int)
    parser.add_argument("--preparation-cost", type=float, default=0.0)
    args = parser.parse_args()
    if args.target_budget is not None and args.target_budget <= 0:
        parser.error("target-budget must be a positive integer")
    try:
        suite = EvaluationSuite.load(args.suite)
        if not suite.fixtures or any(not fixture.task for fixture in suite.fixtures):
            parser.error(
                "agent evaluation requires a nonempty suite with task metadata for every fixture"
            )
        runner = SubprocessTaskRunner(
            shlex.split(args.runner_command), timeout_seconds=args.timeout, cwd=args.runner_cwd
        )
        pricing = CachePricing(uncached_input=args.input_price, cache_read=args.cached_input_price)
        # An external runner has no access to this process's retrieval store.
        # Keep originals inline rather than emitting unusable retrieval markers.
        config = CompressConfig(ccr_enabled=False, read_lifecycle_enabled=False)
        report = evaluate_agent_tasks(
            suite.fixtures,
            runner=runner,
            repeat=args.repeat,
            preparation_cost=args.preparation_cost,
            prepare=lambda messages: compress_planned(
                messages,
                pricing=pricing,
                model=args.model,
                config=config,
                target_budget=args.target_budget,
                compression_cost=args.preparation_cost,
            ),
        ).to_dict()
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    report["configuration"] = {
        "suite": suite.name,
        "model": args.model,
        "repeat": args.repeat,
        "input_price": args.input_price,
        "cached_input_price": args.cached_input_price,
        "target_budget": args.target_budget,
        "preparation_cost": args.preparation_cost,
        "cache_assumption": "cold; Python callers may supply an observed warm prefix",
        "runner_command_sha256": hashlib.sha256(args.runner_command.encode()).hexdigest(),
        "fixtures_sha256": hashlib.sha256(
            json.dumps(
                [
                    {
                        "name": fixture.name,
                        "description": fixture.description,
                        "messages": fixture.messages,
                        "task": fixture.task,
                    }
                    for fixture in suite.fixtures
                ],
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest(),
        "legroom_source_sha256": hashlib.sha256(
            b"".join(
                path.relative_to(PROJECT_ROOT).as_posix().encode()
                + b"\0"
                + path.read_bytes()
                + b"\0"
                for path in sorted((PROJECT_ROOT / "legroom").rglob("*.py"))
            )
        ).hexdigest(),
        "python_version": sys.version.split()[0],
        "tiktoken_version": version("tiktoken"),
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
