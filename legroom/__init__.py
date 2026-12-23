"""Legroom — Context compression proxy for LLMs."""

from ._version import __version__
from .analysis.agent_evaluation import AgentEvaluationReport, AgentTrial, evaluate_agent_tasks
from .analysis.cache_audit import CacheAudit, CacheFinding, audit_cache
from .analysis.calibration import CalibrationStats, CompressionCalibration, CompressionOutcome

# Analysis utilities
from .analysis.cross_turn_dedup import DedupBlock, dedup_blocks
from .analysis.planner import PlannerEstimate, compress_planned
from .analysis.query_relevance import extract_query_terms, latest_query_terms, query_relevance
from .analysis.read_lifecycle import (
    ReadLifecycleConfig,
    ReadLifecycleResult,
    ReadState,
    classify_reads,
)
from .analysis.task_replay import (
    SubprocessTaskRunner,
    TaskReplayRequest,
    TaskRunner,
    TaskRunnerEvaluator,
    TaskRunnerProtocolError,
    TaskRunResult,
)

# CCR
from .ccr.compression_store import CompressionStore
from .ccr.marker_resolution import create_resolution_prompt, parse_markers, resolve_marker
from .ccr.tool_injection import (
    CCRToolInjector,
    create_ccr_tool_definition,
    create_system_instructions,
)

# Compression
from .compressors import (
    CodeCompressor,
    CompressInput,
    CompressionCache,
    CompressOutput,
    ContentDetector,
    ContentRouter,
    CSVCompressor,
    JsonCanonicalizer,
    JsonCanonicalizeResult,
    LLMSummarizer,
    LLMSummaryResult,
    LogCompressor,
    LosslessResult,
    MLTextCompressor,
    SearchCompressor,
    SemanticDedup,
    SemanticDedupResult,
    SeqNormalizeResult,
    SequentialNumberNormalizer,
    SmartCrusher,
    SmartCrusherConfig,
    TextCompressor,
    ToolSchemaCanonicalizer,
    ToolSchemaCanonicalizeResult,
    ToolSchemaCompressor,
    ToolSchemaCompressResult,
    WhitespaceCanonicalizer,
    compact_lossless,
    expand_diff,
    expand_records,
    expand_table,
    route_embedded_json,
)

# Proxy and dashboard
from .proxy import LegroomProxy, ProxyState, RequestEvent, get_dashboard_html

# Pipeline
from .runtime.compress import compress
from .runtime.config import CompressConfig, CompressResult
from .runtime.pipeline import TransformPipeline

__all__ = [
    "AgentEvaluationReport",
    "AgentTrial",
    "CCRToolInjector",
    "CSVCompressor",
    "CacheAudit",
    "CacheFinding",
    "CalibrationStats",
    "CodeCompressor",
    "CompressConfig",
    "CompressInput",
    "CompressOutput",
    "CompressResult",
    "CompressionCache",
    "CompressionCalibration",
    "CompressionOutcome",
    "CompressionStore",
    "ContentDetector",
    "ContentRouter",
    "DedupBlock",
    "JsonCanonicalizeResult",
    "JsonCanonicalizer",
    "LLMSummarizer",
    "LLMSummaryResult",
    "LegroomProxy",
    "LogCompressor",
    "LosslessResult",
    "MLTextCompressor",
    "PlannerEstimate",
    "ProxyState",
    "ReadLifecycleConfig",
    "ReadLifecycleResult",
    "ReadState",
    "RequestEvent",
    "SearchCompressor",
    "SemanticDedup",
    "SemanticDedupResult",
    "SeqNormalizeResult",
    "SequentialNumberNormalizer",
    "SmartCrusher",
    "SmartCrusherConfig",
    "SubprocessTaskRunner",
    "TaskReplayRequest",
    "TaskRunResult",
    "TaskRunner",
    "TaskRunnerEvaluator",
    "TaskRunnerProtocolError",
    "TextCompressor",
    "ToolSchemaCanonicalizeResult",
    "ToolSchemaCanonicalizer",
    "ToolSchemaCompressResult",
    "ToolSchemaCompressor",
    "TransformPipeline",
    "WhitespaceCanonicalizer",
    "__version__",
    "audit_cache",
    "classify_reads",
    "compact_lossless",
    "compress",
    "compress_planned",
    "create_ccr_tool_definition",
    "create_resolution_prompt",
    "create_system_instructions",
    "dedup_blocks",
    "evaluate_agent_tasks",
    "expand_diff",
    "expand_records",
    "expand_table",
    "extract_query_terms",
    "get_dashboard_html",
    "latest_query_terms",
    "parse_markers",
    "query_relevance",
    "resolve_marker",
    "route_embedded_json",
]
