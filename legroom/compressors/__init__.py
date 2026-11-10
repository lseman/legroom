"""Compressors — per-content-type compression strategies and routing."""

from .adaptive_sizer import compute_optimal_k, count_unique_simhash
from .code_compressor import CodeCompressor
from .compressor_registry import CompressInput, CompressOutput
from .content_detector import ContentDetector
from .content_router import CompressionCache, ContentRouter
from .csv_compressor import CSVCompressor, expand_table
from .git_diff_compressor import GitDiffCompressor, expand_diff
from .html_compressor import HTMLCompressor
from .json_canonicalizer import JsonCanonicalizer, JsonCanonicalizeResult
from .kv_cache_fingerprinter import KVCacheFingerprint, KVCacheFingerprinter
from .llm_summarizer import LLMSummarizer, LLMSummaryResult
from .log_compressor import LogCompressor
from .lossless_compaction import LosslessResult, compact_lossless
from .markdown_compressor import MarkdownCompressor
from .ml_compressor import MLTextCompressor
from .recursive_json import route_embedded_json
from .search_compressor import SearchCompressor
from .semantic_dedup import SemanticDedup, SemanticDedupResult
from .sequential_normalizer import SeqNormalizeResult, SequentialNumberNormalizer
from .smart_crusher import SmartCrusher, SmartCrusherConfig, expand_records
from .text_compressor import TextCompressor
from .token_boundary_aligner import TokenBoundaryAligner, TokenBoundaryAlignResult
from .token_normalizer import TokenNormalizationResult, TokenNormalizer
from .tool_schema_canonicalizer import ToolSchemaCanonicalizer, ToolSchemaCanonicalizeResult
from .tool_schema_compressor import ToolSchemaCompressor, ToolSchemaCompressResult
from .whitespace_canonicalizer import WhitespaceCanonicalizer
from .yaml_compressor import YAMLCompressor

__all__ = [
    "CSVCompressor",
    "CodeCompressor",
    "CompressInput",
    "CompressOutput",
    "CompressionCache",
    "ContentDetector",
    "ContentRouter",
    "GitDiffCompressor",
    "HTMLCompressor",
    "JsonCanonicalizeResult",
    "JsonCanonicalizer",
    "KVCacheFingerprint",
    "KVCacheFingerprinter",
    "LLMSummarizer",
    "LLMSummaryResult",
    "LogCompressor",
    "LosslessResult",
    "MLTextCompressor",
    "MarkdownCompressor",
    "SearchCompressor",
    "SemanticDedup",
    "SemanticDedupResult",
    "SeqNormalizeResult",
    "SequentialNumberNormalizer",
    "SmartCrusher",
    "SmartCrusherConfig",
    "TextCompressor",
    "TokenBoundaryAlignResult",
    "TokenBoundaryAligner",
    "TokenNormalizationResult",
    "TokenNormalizer",
    "ToolSchemaCanonicalizeResult",
    "ToolSchemaCanonicalizer",
    "ToolSchemaCompressResult",
    "ToolSchemaCompressor",
    "WhitespaceCanonicalizer",
    "YAMLCompressor",
    "compact_lossless",
    "compute_optimal_k",
    "count_unique_simhash",
    "expand_diff",
    "expand_records",
    "expand_table",
    "route_embedded_json",
]
