"""Syntax-checked Python whitespace compaction with exact literal retention."""

from __future__ import annotations

import ast
import io
import re
import tokenize

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# Requiring an exact closing delimiter is conservative: unsupported or
# unterminated fences remain untouched. Capture the delimiters verbatim.
_FENCE = re.compile(
    r"(?P<opening>^[ \t]{0,3}(?P<delimiter>`{3,}|~{3,})(?P<info>[^\n]*)\n)"
    r"(?P<body>.*?)"
    r"(?P<closing>^[ \t]{0,3}(?P=delimiter)[ \t]*(?:\n|$))",
    re.MULTILINE | re.DOTALL,
)
_PYTHON_LANGUAGES = {"python", "py", "python3", "py3"}


class CodeCompressor:
    """Compact Python layout only when the parsed program remains identical.

    Token strings retain literals, docstrings, comments, and directives. Repeated
    statements are executable behavior and are never deduplicated. Unsupported
    languages, mixed prose, and incomplete snippets pass through unchanged.
    AST equality is a syntax/structure check, not a guarantee about source
    positions or tools that introspect the original source formatting.
    """

    def compress(
        self, content: str, source_hint: str = "code", model: str = "gpt-4o",
    ) -> CompressOutput:
        fences = list(_FENCE.finditer(content))
        if fences:
            parts: list[str] = []
            cursor = 0
            for fence in fences:
                parts.append(content[cursor:fence.start()])
                info = fence.group("info").strip().split()
                language = info[0].lower() if info else ""
                body = fence.group("body")
                if language in _PYTHON_LANGUAGES:
                    body = self._compact_python(body)
                parts.extend((fence.group("opening"), body, fence.group("closing")))
                cursor = fence.end()
            parts.append(content[cursor:])
            compressed = "".join(parts)
        elif "```" in content or "~~~" in content or source_hint in {"javascript", "typescript", "rust", "cpp", "c", "java", "shell", "bash"}:
            compressed = content
        else:
            compressed = self._compact_python(content)
        before, after = count_tokens(content, model), count_tokens(compressed, model)
        if after >= before:
            compressed, after = content, before
        return CompressOutput(
            compressed=compressed,
            original_token_count=before,
            compressed_token_count=after,
            strategy="code_compressor",
            metadata={"validation_policy": "python_ast_equivalence", "source_positions_preserved": False},
        )

    @staticmethod
    def _compact_python(content: str) -> str:
        try:
            original = ast.parse(content, type_comments=True)
            tokens = list(tokenize.generate_tokens(io.StringIO(content).readline))
            compacted: list[tuple[int, str]] = []
            for token in tokens:
                # Remove blank physical lines, retaining logical NEWLINEs,
                # comments, indentation tokens, and every token's exact text.
                if token.type == tokenize.NL and (
                    not compacted or compacted[-1][0] in {tokenize.NL, tokenize.NEWLINE}
                ):
                    continue
                compacted.append((token.type, token.string))
            candidate = tokenize.untokenize(compacted)
            parsed = ast.parse(candidate, type_comments=True)
            if ast.dump(parsed, include_attributes=False) != ast.dump(original, include_attributes=False):
                return content
            return candidate
        except (SyntaxError, ValueError, tokenize.TokenError, RecursionError):
            return content
