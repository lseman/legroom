"""Regression tests for code-aware compression."""

from legroom import CompressConfig, compress
from legroom.compressors.code_compressor import CodeCompressor


def test_long_fenced_string_literal_is_preserved_exactly():
    inner = "x" * 100
    content = f'```python\nvalue = "{inner}"\n```'

    result = CodeCompressor().compress(content)

    assert inner in result.compressed
    assert result.tokens_saved >= 0


def test_prefixed_and_escaped_string_literal_keeps_prefix():
    inner = "path=\\\"quoted\\\"/" + ("z" * 80)
    content = f'```python\nvalue = r"{inner}"\n```'

    result = CodeCompressor().compress(content)

    assert 'r"' in result.compressed
    assert inner in result.compressed


def test_pipeline_does_not_report_compress_phase_failure_for_long_literal():
    inner = "payload" * 30
    messages = [{"role": "tool", "content": f'```python\ndata = "{inner}"\n```'}]

    result = compress(
        messages,
        config=CompressConfig(
            output_shaping=False,
            cache_align_enabled=False,
            cross_turn_dedup_enabled=False,
            read_lifecycle_enabled=False,
            ccr_enabled=False,
        ),
    )

    assert not any("Compression failed" in warning for warning in result.warnings)


def test_python_compaction_preserves_ast_indentation_and_execution():
    import ast

    source = '''def calculate( value ):
    """Exact documentation with an obligation: never round values."""


    total    =    value   +   3
    if   value   >   0:
        total    +=    2
    return    total
'''
    result = CodeCompressor().compress(source)
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(result.compressed))
    assert result.tokens_saved > 0
    namespace = {}
    exec(compile(result.compressed, "compacted-test-fixture", "exec"), namespace)
    assert namespace["calculate"](4) == 9
    assert namespace["calculate"](-1) == 2
    assert "never round values" in namespace["calculate"].__doc__


def test_repeated_statements_comments_and_multiline_literals_survive():
    import ast

    source = '''def build():
    # Never remove repeated operations: their count is meaningful.
    items = []
    items.append("value#literal")
    items.append("value#literal")
    items.append("value#literal")
    items.append("value#literal")
    items.append("value#literal")
    message = """first line


last line with significant spaces   """
    return items, message
'''
    result = CodeCompressor().compress(source)
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(result.compressed))
    namespace = {}
    exec(compile(result.compressed, "repeated-statements-fixture", "exec"), namespace)
    items, message = namespace["build"]()
    assert items == ["value#literal"] * 5
    assert message == "first line\n\n\nlast line with significant spaces   "
    assert "# Never remove repeated operations" in result.compressed
    assert "last line with significant spaces   " in result.compressed
    assert "first line\n\n\nlast line" in result.compressed


def test_unsupported_or_incomplete_source_passes_through():
    cases = [
        "def incomplete(\n", "const value = `a   b`;\n",
        "```javascript\nconst value = 'exact   string';\n```",
        "```python\ndef incomplete(\n",
    ]
    for content in cases:
        assert CodeCompressor().compress(content).compressed == content


def test_fence_delimiters_and_surrounding_prose_preserved_without_language_leak():
    source = 'Before.\n\n````python title="example"\nvalue    =    "exact literal"\n````\n\nAfter.'
    result = CodeCompressor().compress(source)
    assert result.compressed.startswith('Before.\n\n````python title="example"\n')
    assert result.compressed.endswith('````\n\nAfter.')
    assert '\npythonAfter' not in result.compressed
    assert '"exact literal"' in result.compressed


def test_type_directives_are_preserved_and_validated():
    source = 'value    =    []  # type: list[int]\n# type: ignore[assignment]\n'
    result = CodeCompressor().compress(source)
    assert "# type: list[int]" in result.compressed
    assert "# type: ignore[assignment]" in result.compressed


def test_pipeline_does_not_strip_reasoning_tags_inside_tool_source_literals():
    import ast

    source = 'def evidence():\n    return "<think>exact audit value</think>"\n'
    result = compress([
        {"role": "tool", "tool_call_id": "history", "content": source},
        {"role": "user", "content": "Review the function."},
    ], config=CompressConfig(protect_recent=0, cross_turn_dedup_enabled=False))
    assert "<think>exact audit value</think>" in result.messages[0]["content"]
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(result.messages[0]["content"]))


def test_thinking_compactor_only_removes_leading_assistant_reasoning():
    from legroom.runtime.pipeline import ThinkingCompactor

    messages = [
        {"role": "tool", "content": "<think>literal tool evidence</think>"},
        {"role": "user", "content": "<think>literal request</think>"},
        {"role": "assistant", "content": "Example: <think>literal documentation</think>"},
        {"role": "assistant", "content": "<think>private reasoning</think>\nFinal answer."},
    ]
    result = ThinkingCompactor().apply(messages)
    assert result[:3] == messages[:3]
    assert result[-1]["content"] == "Final answer."


def test_versioned_source_fixture_has_same_executable_behavior_after_pipeline():
    import json
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "benchmarks/fixtures/python_source_evidence.json").read_text())
    result = compress(fixture["messages"])
    before, after = {}, {}
    exec(compile(fixture["messages"][2]["content"], "original-fixture", "exec"), before)
    exec(compile(result.messages[2]["content"], "compressed-fixture", "exec"), after)
    for value in (-5, 0, 7):
        assert before["build_invoice"](value) == after["build_invoice"](value)
    assert result.tokens_saved > 0


def test_pipeline_preserves_literal_terminal_escapes_inside_source_strings():
    import ast

    source = 'def evidence():\n    return "\x1b[31mExact value\x1b[0m"\n'
    result = compress([
        {"role": "tool", "tool_call_id": "history", "content": source},
        {"role": "user", "content": "Review the function."},
    ], config=CompressConfig(protect_recent=0, cross_turn_dedup_enabled=False))
    assert ast.dump(ast.parse(result.messages[0]["content"])) == ast.dump(ast.parse(source))
