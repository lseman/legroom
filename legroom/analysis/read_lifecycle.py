"""Read Lifecycle — track file tool operations and compress stale/superseded reads.

A Read becomes STALE when its file is subsequently edited — the content
in context is factually wrong. A Read becomes SUPERSEDED when the same file
is re-Read — the content is redundant. Both are provably safe to replace.

Real-world data from headroom's audit-reads shows:
- 67% stale (file edited after Read)
- 12% superseded (file re-Read later)
- Only 20% are fresh (untouched)

This module replaces stale/superseded Read outputs with compact markers
that include CCR hashes for retrieval.

Read Maturation (not yet implemented): holds fresh Reads out of the cache
while the file is active, then matures them to markers once the file has
been quiet for `quiesce_turns`. This gives an additional 10-15% savings
because the verbatim form never enters the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .query_relevance import has_query_evidence

logger = logging.getLogger(__name__)

# Tool names that produce Read outputs
_READ_TOOL_NAMES = frozenset({"Read", "read", "read_file"})

# Tool names that mutate files (make previous Reads stale)
_MUTATING_TOOL_NAMES = frozenset(
    {
        "Edit",
        "edit",
        "edit_file",
        "Write",
        "write",
        "write_file",
        "MultiEdit",
        "NotebookEdit",
        "apply_patch",
    }
)


class ReadState(StrEnum):
    """Lifecycle state of a Read output."""

    FRESH = "fresh"
    STALE = "stale"
    SUPERSEDED = "superseded"


@dataclass
class FileOperation:
    """A single file operation observed in the conversation."""

    msg_index: int
    tool_call_id: str
    tool_name: str
    file_path: str
    operation: str  # "read" | "edit" | "write"
    content_size: int = 0
    read_offset: int | None = None
    read_limit: int | None = None
    completed_at: int | None = None


@dataclass
class ReadClassification:
    """Classification of a single Read output."""

    msg_index: int
    tool_call_id: str
    file_path: str
    state: ReadState
    content_size: int = 0


@dataclass
class ReadLifecycleConfig:
    """Configuration for Read Lifecycle management."""

    enabled: bool = True
    compress_stale: bool = True
    compress_superseded: bool = True
    min_size_bytes: int = 50  # Skip replacing tiny outputs
    protect_recent: int = 0  # Never compress a Read in the last N messages
    query_terms: frozenset[str] = frozenset()  # Keep matching completed evidence exact
    replace_reads: bool = True  # Classify without rewriting when False


@dataclass
class ReadLifecycleResult:
    """Output of lifecycle management pass."""

    messages: list[dict[str, Any]]
    reads_total: int = 0
    reads_stale: int = 0
    reads_superseded: int = 0
    reads_fresh: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    transforms_applied: list[str] = field(default_factory=list)
    ccr_hashes: list[str] = field(default_factory=list)
    fresh_tool_call_ids: set[str] = field(default_factory=set)
    warnings: tuple[str, ...] = ()


def classify_reads(
    messages: list[dict[str, Any]],
    config: ReadLifecycleConfig,
    compression_store: Any | None = None,
) -> ReadLifecycleResult:
    """Apply read lifecycle management to messages.

    Scans for tool calls (Read, Edit, Write), tracks file operations,
    classifies reads as fresh/stale/superseded, and replaces stale content
    with compact markers.

    Args:
        messages: Conversation messages.
        config: Lifecycle configuration.
        compression_store: Optional CCR store for persisting original content.

    Returns:
        ReadLifecycleResult with replaced messages and stats.
    """
    if not config.enabled or not messages:
        return ReadLifecycleResult(messages=messages)

    # Phase 1: Build tool metadata
    tool_metadata = _build_tool_metadata(messages)

    # Phase 2: Build file operation index
    file_ops = _build_file_operation_index(messages, tool_metadata)

    # Phase 3: Classify each Read. Results inside the protected tail are never
    # eligible for compression, regardless of stale/superseded status — the
    # model may need their exact content (e.g. as `old_string` for an edit)
    # on the very next turn.
    protected_from = len(messages) - config.protect_recent if config.protect_recent > 0 else None
    classifications = _classify_reads(file_ops, config, protected_from)

    if not classifications:
        return ReadLifecycleResult(
            messages=messages,
            reads_total=0,
        )

    # Phase 4: Apply replacements
    return _apply_lifecycle(messages, classifications, config, compression_store)


def _parse_file_arguments(raw: Any) -> Any:
    """Ambiguous JSON cannot establish a file operation's path or range."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate tool argument key")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON constant: {value}")

    try:
        return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, TypeError, RecursionError):
        return None


def _file_parameters(arguments: Any) -> tuple[str | None, int | None, int | None]:
    """Ignore unsupported paths/ranges rather than inventing full-file coverage."""
    if not isinstance(arguments, dict):
        return None, None, None
    file_path, alias_path = arguments.get("file_path"), arguments.get("path")
    if isinstance(file_path, str) and file_path and isinstance(alias_path, str) and alias_path and file_path != alias_path:
        return None, None, None
    path = file_path or alias_path
    path = path if isinstance(path, str) and path else None
    offset, limit = arguments.get("offset"), arguments.get("limit")
    if offset is not None and (not isinstance(offset, int) or isinstance(offset, bool) or offset < 0):
        return None, None, None
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0):
        return None, None, None
    return path, offset, limit


def _build_tool_metadata(
    messages: list[dict[str, Any]],
) -> dict[str, tuple[str, str | None, int | None, int | None]]:
    """Build tool_call_id → (tool_name, file_path, offset, limit) mapping.

    Handles both OpenAI and Anthropic message formats.
    """
    metadata: dict[str, tuple[str, str | None, int | None, int | None]] = {}

    for msg in messages:
        if msg.get("type") == "function_call":
            call_id, name = msg.get("call_id"), msg.get("name")
            if isinstance(call_id, str) and call_id and isinstance(name, str) and name:
                arguments = _parse_file_arguments(msg.get("arguments", "{}"))
                metadata[call_id] = (name, *_file_parameters(arguments))
            continue
        if msg.get("role") != "assistant":
            continue

        # OpenAI format: tool_calls array
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            tool_calls = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id", "")
            func = tc.get("function")
            if not isinstance(func, dict):
                continue
            name = func.get("name", "")
            if not isinstance(tc_id, str) or not tc_id or not isinstance(name, str) or not name:
                continue

            args = _parse_file_arguments(func.get("arguments", "{}"))
            file_path, offset, limit = _file_parameters(args)

            metadata[tc_id] = (name, file_path, offset, limit)

        # Anthropic format: content blocks with type=tool_use
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            tc_id = block.get("id", "")
            name = block.get("name", "")
            if not isinstance(tc_id, str) or not tc_id or not isinstance(name, str) or not name:
                continue
            file_path, offset, limit = _file_parameters(block.get("input"))

            metadata[tc_id] = (name, file_path, offset, limit)

    return metadata


def _failed_tool_call_ids(messages: list[dict[str, Any]]) -> set[str]:
    """Honor explicit tool-result failures without interpreting result prose."""
    failed: set[str] = set()
    for message in messages:
        if message.get("is_error") is True:
            key = (message.get("call_id") if message.get("type") == "function_call_output"
                   else message.get("tool_call_id") if message.get("role") == "tool" else None)
            if isinstance(key, str) and key:
                failed.add(key)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error") is True:
                    key = block.get("tool_use_id")
                    if isinstance(key, str) and key:
                        failed.add(key)
    return failed


def _completed_tool_call_positions(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Locate unambiguous results; repeated result IDs do not prove coverage."""
    positions: dict[str, int] = {}
    duplicates: set[str] = set()

    def remember(key: Any, index: int) -> None:
        if isinstance(key, str) and key:
            if key in positions:
                duplicates.add(key)
            positions.setdefault(key, index)

    for index, message in enumerate(messages):
        key = (message.get("call_id") if message.get("type") == "function_call_output"
               else message.get("tool_call_id") if message.get("role") == "tool" else None)
        remember(key, index)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    remember(block.get("tool_use_id"), index)
    for key in duplicates:
        positions.pop(key, None)
    return positions


def _build_file_operation_index(
    messages: list[dict[str, Any]],
    tool_metadata: dict[str, tuple[str, str | None, int | None, int | None]],
) -> dict[str, list[FileOperation]]:
    """Build file_path → [FileOperation] index in a single pass."""
    file_ops: dict[str, list[FileOperation]] = defaultdict(list)
    failed = _failed_tool_call_ids(messages)
    completed = _completed_tool_call_positions(messages)
    call_positions = _tool_call_message_indices(messages, unique_only=True)

    for tc_id, (name, file_path, offset, limit) in tool_metadata.items():
        if not file_path or tc_id in failed or tc_id not in completed:
            continue

        if name in _READ_TOOL_NAMES:
            operation = "read"
        elif name in _MUTATING_TOOL_NAMES:
            operation = "edit"
        else:
            continue

        # Find the message index containing this tool_call
        msg_idx = call_positions.get(tc_id)
        if msg_idx is None or completed[tc_id] <= msg_idx:
            continue

        file_ops[file_path].append(
            FileOperation(
                msg_index=msg_idx,
                tool_call_id=tc_id,
                tool_name=name,
                file_path=file_path,
                operation=operation,
                read_offset=offset if operation == "read" else None,
                read_limit=limit if operation == "read" else None,
                completed_at=completed[tc_id],
            )
        )

    return dict(file_ops)


def _tool_call_message_indices(
    messages: list[dict[str, Any]], *, unique_only: bool = False,
) -> dict[str, int]:
    """Index calls across formats; optionally exclude ambiguous reused IDs."""
    positions: dict[str, int] = {}
    duplicates: set[str] = set()

    def remember(identifier: Any, index: int) -> None:
        if isinstance(identifier, str) and identifier:
            if identifier in positions:
                duplicates.add(identifier)
            positions.setdefault(identifier, index)

    for index, message in enumerate(messages):
        if message.get("type") == "function_call":
            remember(message.get("call_id"), index)
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, dict):
                    remember(call.get("id"), index)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    remember(block.get("id"), index)
    if unique_only:
        for identifier in duplicates:
            positions.pop(identifier, None)
    return positions


def _find_tool_call_msg_index(messages: list[dict[str, Any]], tool_call_id: str) -> int | None:
    """Find a call's first message index for standalone callers."""
    return _tool_call_message_indices(messages).get(tool_call_id)


def _read_covers(later: FileOperation, earlier: FileOperation) -> bool:
    """Check if `later` read fully covers the line range of `earlier`.

    A full-file read (no offset/limit) covers everything.
    A partial read only covers another partial if its range is a superset.
    """
    # Full-file read supersedes anything
    if later.read_offset is None and later.read_limit is None:
        return True

    # If the earlier was a full-file read, a partial can't cover it
    if earlier.read_offset is None and earlier.read_limit is None:
        return False

    # A partial read without a limit has unknown coverage. Provider/tool
    # defaults are not evidence that it returned an arbitrary 2,000 lines.
    if later.read_limit is None or earlier.read_limit is None:
        return False
    later_start = later.read_offset or 0
    later_end = later_start + later.read_limit
    earlier_start = earlier.read_offset or 0
    earlier_end = earlier_start + earlier.read_limit

    return later_start <= earlier_start and later_end >= earlier_end


class _ReadCoverageIndex:
    """Prefix maximum of interval ends, keyed by compressed interval starts."""

    def __init__(self, reads: list[FileOperation]) -> None:
        self.starts = sorted({op.read_offset or 0 for op in reads if op.read_limit is not None})
        self.ends = [-1] * (len(self.starts) + 1)
        self.has_full = False

    def covers(self, read: FileOperation) -> bool:
        if self.has_full:
            return True
        if read.read_limit is None:
            return False
        start = read.read_offset or 0
        position = bisect_right(self.starts, start)
        end = -1
        while position:
            end = max(end, self.ends[position])
            position -= position & -position
        return end >= start + read.read_limit

    def add(self, read: FileOperation) -> None:
        if read.read_offset is None and read.read_limit is None:
            self.has_full = True
        if read.read_limit is None:
            return
        start = read.read_offset or 0
        end = start + read.read_limit
        position = bisect_left(self.starts, start) + 1
        while position < len(self.ends):
            self.ends[position] = max(self.ends[position], end)
            position += position & -position


def _classify_reads(
    file_ops: dict[str, list[FileOperation]],
    config: ReadLifecycleConfig,
    protected_from: int | None = None,
) -> list[ReadClassification]:
    """Classify reads in O(n log n), preserving input order and recent reads."""
    classifications: list[ReadClassification] = []
    for file_path, ops in file_ops.items():
        reads = [op for op in ops if op.operation == "read"]
        latest_edit = max((op.msg_index for op in ops if op.operation == "edit"), default=-1)
        completion_indices = [op.completed_at if op.completed_at is not None else op.msg_index for op in reads]
        states = [ReadState.FRESH] * len(reads)
        protected = set()
        for index in range(len(reads)):
            if protected_from is not None and completion_indices[index] >= protected_from:
                protected.add(index)
            elif config.compress_stale and latest_edit > completion_indices[index]:
                states[index] = ReadState.STALE

        if config.compress_superseded:
            coverage = _ReadCoverageIndex(reads)
            later_reads = sorted(reads, key=lambda read: read.msg_index, reverse=True)
            next_read = 0
            # A call must start after the earlier result was observed. Overlapping
            # operations have no proven ordering, even if their calls are ordered.
            for index in sorted(range(len(reads)), key=completion_indices.__getitem__, reverse=True):
                while next_read < len(later_reads) and later_reads[next_read].msg_index > completion_indices[index]:
                    coverage.add(later_reads[next_read])
                    next_read += 1
                if index not in protected and states[index] == ReadState.FRESH and coverage.covers(reads[index]):
                    states[index] = ReadState.SUPERSEDED

        classifications.extend(
            ReadClassification(
                msg_index=read.msg_index,
                tool_call_id=read.tool_call_id,
                file_path=file_path,
                state=states[index],
                content_size=read.content_size,
            )
            for index, read in enumerate(reads)
        )
    return classifications


def _protect_query_reads(
    messages: list[dict[str, Any]], classifications: list[ReadClassification], terms: frozenset[str],
) -> None:
    """Keep historical query evidence available before lifecycle replacement."""
    if not terms:
        return
    by_id = {item.tool_call_id: item for item in classifications if item.state != ReadState.FRESH}
    if not by_id:
        return
    query = set(terms)

    def protect(identifier: Any, payload: Any) -> None:
        if not isinstance(identifier, str) or identifier not in by_id:
            return
        if isinstance(payload, list):
            payload = "\n".join(block["text"] for block in payload if isinstance(block, dict)
                                and block.get("type") in ("text", "input_text", "output_text")
                                and isinstance(block.get("text"), str))
        if isinstance(payload, str) and has_query_evidence(payload, query):
            by_id[identifier].state = ReadState.FRESH

    for message in messages:
        if message.get("type") == "function_call_output":
            protect(message.get("call_id"), message.get("output"))
        elif message.get("role") == "tool":
            protect(message.get("tool_call_id"), message.get("content"))
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    protect(block.get("tool_use_id"), block.get("content"))


def _apply_lifecycle(
    messages: list[dict[str, Any]],
    classifications: list[ReadClassification],
    config: ReadLifecycleConfig,
    store: Any | None,
) -> ReadLifecycleResult:
    """Replace stale/superseded Read content with markers."""
    _protect_query_reads(messages, classifications, config.query_terms)
    # Build lookup: tool_call_id → classification (for non-fresh reads)
    replacements: dict[str, ReadClassification] = {
        c.tool_call_id: c for c in classifications if c.state != ReadState.FRESH
    }

    if not replacements or not config.replace_reads:
        counts = {state: sum(item.state == state for item in classifications) for state in ReadState}
        return ReadLifecycleResult(
            messages=messages,
            reads_total=len(classifications),
            reads_fresh=counts[ReadState.FRESH],
            reads_stale=counts[ReadState.STALE],
            reads_superseded=counts[ReadState.SUPERSEDED],
            fresh_tool_call_ids={
                c.tool_call_id for c in classifications if c.state == ReadState.FRESH
            },
        )

    result_messages: list[dict[str, Any]] = []
    transforms: list[str] = []
    ccr_hashes: list[str] = []
    originals: dict[str, str] = {}
    bytes_before = 0
    bytes_after = 0
    counts = {ReadState.FRESH: 0, ReadState.STALE: 0, ReadState.SUPERSEDED: 0}

    for c in classifications:
        counts[c.state] += 1

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        # OpenAI format: role=tool with tool_call_id
        native_output = msg.get("type") == "function_call_output"
        if role == "tool" or native_output:
            payload_field = "output" if native_output else "content"
            payload = msg.get(payload_field)
            tc_id = msg.get("call_id" if native_output else "tool_call_id", "")
            classification = replacements.get(tc_id) if isinstance(tc_id, str) else None
            if classification and isinstance(payload, str):
                replaced, marker, ccr_hash = _replace_content(
                    payload, classification, config, store
                )
                if replaced:
                    result_messages.append({**msg, payload_field: marker})
                    transforms.append(
                        f"read_lifecycle:{classification.state.value}:{classification.file_path}"
                    )
                    if ccr_hash:
                        ccr_hashes.append(ccr_hash)
                        originals[ccr_hash] = payload
                    bytes_before += len(payload.encode("utf-8"))
                    bytes_after += len(marker.encode("utf-8"))
                    continue

        # Anthropic format: content blocks list
        if isinstance(content, list):
            new_blocks, block_replaced = _process_anthropic_blocks(
                content, replacements, transforms, ccr_hashes, config, store, originals
            )
            if block_replaced:
                result_messages.append({**msg, "content": new_blocks})
                continue

        result_messages.append(msg)

    if store is not None and originals:
        try:
            retrievable = all(store.retrieve(key) == original for key, original in originals.items())
        except Exception:  # noqa: BLE001 - custom storage adapters define their own errors
            retrievable = False
        if not retrievable:
            return ReadLifecycleResult(
                messages=messages, reads_total=len(classifications),
                reads_stale=counts[ReadState.STALE], reads_superseded=counts[ReadState.SUPERSEDED],
                reads_fresh=counts[ReadState.FRESH],
                fresh_tool_call_ids={c.tool_call_id for c in classifications if c.state == ReadState.FRESH},
                warnings=("read_lifecycle: originals retained because retrieval could not be verified",),
            )

    return ReadLifecycleResult(
        messages=result_messages,
        reads_total=len(classifications),
        reads_stale=counts[ReadState.STALE],
        reads_superseded=counts[ReadState.SUPERSEDED],
        reads_fresh=counts[ReadState.FRESH],
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        transforms_applied=transforms,
        ccr_hashes=ccr_hashes,
        fresh_tool_call_ids={c.tool_call_id for c in classifications if c.state == ReadState.FRESH},
    )


def _process_anthropic_blocks(
    content_blocks: list[Any],
    replacements: dict[str, ReadClassification],
    transforms: list[str],
    ccr_hashes: list[str],
    config: ReadLifecycleConfig,
    store: Any | None,
    originals: dict[str, str],
) -> tuple[list[Any], bool]:
    """Process Anthropic-format content blocks for lifecycle replacement."""
    new_blocks = []
    any_replaced = False

    for block in content_blocks:
        if not isinstance(block, dict) or block.get("type") != "tool_result":
            new_blocks.append(block)
            continue

        tc_id = block.get("tool_use_id", "")
        classification = replacements.get(tc_id)
        tool_content = block.get("content", "")

        if classification and isinstance(tool_content, str):
            replaced, marker, ccr_hash = _replace_content(
                tool_content, classification, config, store
            )
            if replaced:
                new_blocks.append({**block, "content": marker})
                transforms.append(
                    f"read_lifecycle:{classification.state.value}:{classification.file_path}"
                )
                if ccr_hash:
                    ccr_hashes.append(ccr_hash)
                    originals[ccr_hash] = tool_content
                any_replaced = True
                continue

        new_blocks.append(block)

    return new_blocks, any_replaced


def _replace_content(
    content: str,
    classification: ReadClassification,
    config: ReadLifecycleConfig,
    store: Any | None,
) -> tuple[bool, str, str | None]:
    """Replace Read content with a lifecycle marker."""
    content_bytes = len(content.encode("utf-8"))

    # Skip tiny outputs
    if content_bytes < config.min_size_bytes:
        return False, content, None

    # Best-effort CCR persistence. Hash length must match CompressionStore's
    # own default (16 chars) so the key quoted to the model always matches
    # the key actually stored, whether or not a store is wired in.
    ccr_hash: str | None = hashlib.sha256(content.encode()).hexdigest()[:16]
    if store is not None:
        try:
            ccr_hash = store.store(
                original=content,
                compressed="",
                tool_name="Read",
                tool_call_id=classification.tool_call_id,
                compression_strategy=f"read_lifecycle:{classification.state.value}",
                explicit_hash=ccr_hash,
            )
            if not isinstance(ccr_hash, str) or not ccr_hash or any(ch not in "0123456789abcdef" for ch in ccr_hash):
                raise ValueError("retrieval stores must return a non-empty lowercase hexadecimal hash")
        except Exception as exc:  # noqa: BLE001 - storage adapters may raise custom errors
            logger.warning("CCR storage failed; preserving original read content: %s", exc)
            return False, content, None

    if store is None:
        ccr_hash = None
    retrieval = f" Retrieve original: hash={ccr_hash}" if ccr_hash else ""
    file_display = classification.file_path or "unknown"

    if classification.state == ReadState.STALE:
        marker = (
            f"[Read content stale: {file_display} was modified after this read — "
            f"re-read for current content.{retrieval}]"
        )
    else:
        marker = (
            f"[Read content superseded: {file_display} was re-read later — "
            f"re-read if needed.{retrieval}]"
        )

    return True, marker, ccr_hash
