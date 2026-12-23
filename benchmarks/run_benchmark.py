"""Run Legroom's versioned evaluation suite."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legroom.analysis.budget_evaluation import run_budget_sweep  # noqa: E402
from legroom.analysis.evaluation import (  # noqa: E402
    CompositeTaskEvaluator,
    DeclaredChecksEvaluator,
    EvaluationSuite,
    ExpectedTermsEvaluator,
    format_markdown,
)
from legroom.analysis.external_compressor import (  # noqa: E402
    ExternalCompressorError,
    SubprocessCompressor,
)
from legroom.analysis.task_replay import SubprocessTaskRunner, TaskRunnerEvaluator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", action="store_true", help="Compare with installed headroom-ai offline")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--suite", type=Path, default=PROJECT_ROOT / "benchmarks" / "suite-v1.json")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--budget-fractions",
        help="Comma-separated fractions of original context tokens to retain, e.g. 0.25,0.5,0.75",
    )
    parser.add_argument(
        "--strategies",
        help="Comma-separated strategy names; defaults to every strategy in the suite",
    )
    parser.add_argument(
        "--task-runner-command",
        help=(
            "Explicit JSON-over-stdio task runner command. The command is split "
            "without invoking a shell and produces task_verified evidence."
        ),
    )
    parser.add_argument("--external-compressor-command", action="append", default=[], metavar="NAME=COMMAND",
                        help="Explicit JSON-over-stdio compressor baseline; repeat for multiple named commands")
    parser.add_argument("--external-compressor-timeout", type=float, default=300.0)
    parser.add_argument("--external-compressor-cwd", type=Path)
    parser.add_argument("--task-runner-timeout", type=float, default=300.0)
    parser.add_argument("--task-runner-cwd", type=Path)
    args = parser.parse_args()
    strategy_names = (
        tuple(name.strip() for name in args.strategies.split(",") if name.strip())
        if args.strategies
        else None
    )
    evaluator = None
    if args.task_runner_command:
        command = shlex.split(args.task_runner_command)
        runner = SubprocessTaskRunner(
            command,
            timeout_seconds=args.task_runner_timeout,
            cwd=args.task_runner_cwd,
        )
        evaluator = CompositeTaskEvaluator(
            (
                ExpectedTermsEvaluator(),
                DeclaredChecksEvaluator(),
                TaskRunnerEvaluator(runner),
            )
        )
    suite = EvaluationSuite.load(args.suite, evaluator=evaluator)
    if args.headroom:
        from legroom.analysis.headroom_benchmark import HeadroomBaseline

        if args.budget_fractions is not None or "headroom" in suite.strategies:
            parser.error("--headroom requires an unbudgeted suite without a headroom strategy")
        os.environ["HEADROOM_OFFLINE"] = "1"
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        try:
            suite.strategies["headroom"] = HeadroomBaseline()
        except ImportError as exc:
            parser.error(f"Install headroom-ai to use --headroom ({exc})")
        if strategy_names is None:
            strategy_names = ("legroom", "headroom")
    external_compressors = {}
    reserved = set(suite.strategies) | {"identity", "legroom_budget", "recent_budget", "head_tail_budget"}
    for definition in args.external_compressor_command:
        name, separator, command = definition.partition("=")
        if not separator or not name.replace("-", "_").isidentifier() or name in reserved or name in external_compressors:
            parser.error("external compressor requires a unique non-reserved NAME=COMMAND")
        try:
            external_compressors[name] = SubprocessCompressor(
                shlex.split(command), timeout_seconds=args.external_compressor_timeout, cwd=args.external_compressor_cwd,
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.budget_fractions is not None:
        try:
            fractions = tuple(float(value.strip()) for value in args.budget_fractions.split(","))
            reports = run_budget_sweep(
                suite, model=args.model, repeat=args.repeat,
                retained_fractions=fractions, strategy_names=strategy_names,
                additional_strategies=external_compressors,
            )
        except (ValueError, ExternalCompressorError) as exc:
            parser.error(str(exc))
        if args.as_json:
            print(json.dumps({"schema_version": 1, "budget_sweep": [report.to_dict() for report in reports]}, indent=2, sort_keys=True))
        else:
            print("\n\n".join(
                f"Retained-token target: {report.metadata['retained_fraction']:.0%}\n\n{format_markdown(report)}"
                for report in reports
            ))
    else:
        suite.strategies.update(external_compressors)
        try:
            report = suite.run(model=args.model, repeat=args.repeat, strategy_names=strategy_names)
        except ExternalCompressorError as exc:
            parser.error(str(exc))
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True) if args.as_json else format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
