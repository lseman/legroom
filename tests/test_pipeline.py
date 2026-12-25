"""Tests for pipeline and compression."""

import json

from legroom import (
    CompressConfig,
    ContentRouter,
    TransformPipeline,
    compress,
)
from legroom.compressors.content_router import CompressionCache

# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


def test_detect_json():
    """Content detector should identify JSON."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    assert detector.detect('{"key": "value"}') == "json"
    assert detector.detect("[1, 2, 3]") == "json"


def test_detect_code():
    """Content detector should identify code."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    assert detector.detect("def foo():\n    pass") == "code"
    assert detector.detect("class Bar:\n    pass") == "code"


def test_detect_log():
    """Content detector should identify logs."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    assert detector.detect("2024-01-01T00:00:00Z INFO Hello") == "log"


def test_detect_search():
    """Content detector should identify search results."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    assert detector.detect("src/main.py:10:import os") == "search"


def test_detect_mixed():
    """Content detector should identify mixed content."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    mixed = "Here is some text:\n\n```python\ndef foo():\n    pass\n```\n\nAnd some logs:\n2024-01-01 INFO Hello"
    sections = detector.detect_sections(mixed)
    assert len(sections) > 0


def test_split_mixed():
    """Content detector should split mixed content into sections."""
    from legroom.compressors.content_detector import ContentDetector

    detector = ContentDetector()
    mixed = "code1\ncode2\nlog line"
    sections = detector.detect_sections(mixed)
    assert len(sections) >= 1


def test_compress_with_pipeline():
    """Full pipeline should compress messages."""
    messages = [
        {"role": "user", "content": "Test message"},
        {"role": "assistant", "content": "Response"},
    ]
    pipeline = TransformPipeline()
    result = pipeline.apply(messages)
    assert result.tokens_before > 0


def test_compress_high_level():
    """High-level compress() should work."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "World"},
    ]
    result = compress(messages)
    assert result.messages == messages
    assert result.tokens_saved == 0


def test_compress_protect_recent():
    """Recent messages should be preserved by pipeline."""
    messages = [
        {"role": "user", "content": "Old"},
        {"role": "assistant", "content": "Old response"},
        {"role": "user", "content": "New"},
        {"role": "assistant", "content": "New response"},
    ]
    pipeline = TransformPipeline()
    result = pipeline.apply(messages, config=CompressConfig(protect_recent=2))
    assert result.messages[-1]["content"] == "New response"


def test_compress_no_user_messages():
    """Messages without user role should pass through."""
    messages = [
        {"role": "assistant", "content": "Just assistant"},
    ]
    result = compress(messages)
    assert len(result.messages) == 1


def test_compress_thinking_stripping():
    """Thinking blocks should be stripped."""
    messages = [
        {"role": "assistant", "content": "<think>Let me think...</think>Answer"},
    ]
    result = compress(
        messages, model="gpt-4o", config=CompressConfig(thinking_compact_enabled=True)
    )
    content = result.messages[0]["content"]
    assert content == "Answer"


def test_cache_aligner():
    """Cache aligner should replace volatile tokens."""
    from legroom.runtime.pipeline import CacheAligner

    aligner = CacheAligner()
    messages = [
        {"role": "assistant", "content": "UUID: 550e8400-e29b-41d4-a716-446655440000"},
    ]
    result = aligner.apply(messages)
    assert "550e8400" not in result[0]["content"]


def test_content_router():
    """Content router should compress JSON."""
    router = ContentRouter()
    json_content = json.dumps([{"id": i} for i in range(50)], indent=2)
    output = router.compress(json_content)
    assert output is not None
    assert output.tokens_saved >= 0


def test_compression_cache():
    """Compression cache should work."""
    cache = CompressionCache(max_size=10)
    cache.put("key1", "value1")
    assert cache.get("key1") == "value1"
    assert cache.get("key2") is None


def test_compress_optimize_false():
    """optimize=False should pass through unchanged."""
    messages = [
        {"role": "user", "content": "Test"},
    ]
    result = compress(messages, config=CompressConfig(optimize=False))
    assert result.messages == messages


def test_compress_inflation_guard():
    """Inflation guard should revert if compression increases tokens."""
    messages = [
        {"role": "user", "content": "Short"},
        {"role": "assistant", "content": "Brief"},
    ]
    pipeline = TransformPipeline()
    result = pipeline.apply(messages)
    assert result.tokens_after <= result.tokens_before


def test_fresh_openai_read_is_byte_faithful_for_edit_old_text():
    """A fresh file Read must remain safe to copy verbatim into an Edit call."""
    file_content = (
        "def render(value):\n"
        "    # spacing and comments are part of the exact edit target\n"
        "    request_id = '550e8400-e29b-41d4-a716-446655440000'\n"
        '    return f"value = {value!r}  id={request_id}"\n'
    ) * 4
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "read-current-file",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "src/render.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "read-current-file",
            "content": file_content,
        },
        {"role": "user", "content": "Edit the return expression using exact old_text."},
    ]

    pipeline = TransformPipeline(cache_align_enabled=True, thinking_compact_enabled=True)
    result = pipeline.apply(messages, config=CompressConfig(protect_recent=0))

    assert result.messages[1]["content"] == file_content
    assert result.messages[1]["content"].encode() == file_content.encode()


def test_fresh_anthropic_read_block_is_byte_faithful():
    """Anthropic tool_result blocks receive the same fresh-read guarantee."""
    file_content = "# exact comment\n\ndef target():\n    return '  keep spaces  '\n" * 4
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "read-anthropic",
                    "name": "Read",
                    "input": {"file_path": "src/target.py"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "read-anthropic",
                    "content": file_content,
                }
            ],
        },
        {"role": "user", "content": "Apply an exact replacement."},
    ]

    result = TransformPipeline(cache_align_enabled=True).apply(messages)

    block = result.messages[1]["content"][0]
    assert block["content"] == file_content


def test_read_byte_faithfulness_is_independent_of_lifecycle_compression():
    """Turning off stale-read compression must not allow generic rewriting."""
    file_content = "# preserve me exactly\nvalue = '550e8400-e29b-41d4-a716-446655440000'\n" * 4
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "read-with-lifecycle-off",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "src/value.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "read-with-lifecycle-off",
            "content": file_content,
        },
    ]

    result = TransformPipeline(cache_align_enabled=True).apply(
        messages, config=CompressConfig(read_lifecycle_enabled=False)
    )

    assert result.messages[1]["content"] == file_content
