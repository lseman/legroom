"""Query relevance scoring — biases compression toward what the current turn needs.

Mirrors the shape of ``compressor_registry._compute_salience`` (same style of
plain lexical scoring, no external deps) but scores content against the
*current query* instead of scoring content in isolation. Compressors that are
query-aware can use this to keep items relevant to the live question intact
even when they'd otherwise be summarized away as redundant.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "or", "but",
    "if", "then", "else", "when", "that", "this", "these", "those",
    "it", "its", "i", "you", "he", "she", "we", "they", "me", "him",
    "her", "us", "them", "my", "your", "his", "our", "their", "which",
    "what", "where", "who", "how", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "just", "about",
}

_WORD_RE = re.compile(r"\w+", re.UNICODE)
# Keep punctuation-bearing language names whole. Ordinary word tokenization
# erases their only distinguishing characters and then filters the lone letter.
_LEXICAL_RE = re.compile(r"(?<!\w)(?:c\+\+|[cf]#)(?![\w+#])|\w+", re.UNICODE)
_HAN_KANA_RUN = re.compile(r"[\u3005\u3007\u303b\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\U00020000-\U0002fa1f]+")
_QUOTED_SHORT_TERM = re.compile(
    r"""(["'`])([A-Za-z0-9_]{1,2})\1|\u201c([A-Za-z0-9_]{1,2})\u201d|\u2018([A-Za-z0-9_]{1,2})\u2019"""
)



def lexical_terms(text: str) -> list[str]:
    """Unicode word matching without modifying the source evidence.

    NFC makes canonically equivalent accent encodings match. Case folding
    handles Unicode caseless matching, including multi-character folds.
    This is lexical matching, not translation or language-specific segmentation.
    """
    return _LEXICAL_RE.findall(unicodedata.normalize("NFC", text).casefold())


def _normalized_query_terms(terms: set[str]) -> set[str]:
    return {word for term in terms for word in lexical_terms(term)}


def _matching_terms(words: list[str], terms: set[str]) -> tuple[set[str], int]:
    """Match words plus literal spans in unspaced Han/kana text.

    Script boundaries separate identifiers, without enabling ASCII substrings.
    Native spans require at least two characters; this is not morphological
    segmentation, translation, or fuzzy matching.
    """
    if not terms:
        return set(), 0
    matched = terms.intersection(words)
    count = sum(word in matched for word in words)
    native_words = [word for word in words if not word.isascii() and _HAN_KANA_RUN.search(word)]
    if not native_words:
        return matched, count
    native_terms = {term for term in terms if len(term) >= 2 and _HAN_KANA_RUN.fullmatch(term)}
    for word in native_words:
        fragments = {part for part in _HAN_KANA_RUN.split(word) if part}
        found = terms.intersection(fragments)
        found.update(term for term in native_terms if term in word)
        if found:
            if word not in matched:
                count += 1
            matched.update(found)
    return matched, count


def extract_query_terms(query: str) -> set[str]:
    """Extract lexical query signals, preserving short explicit identifiers.

    Non-stopwords of at least two characters, single Unicode letters, and decimal
    identifiers survive. Single letters retain code/math variable queries.
    Uppercase two-letter
    ASCII words are acronym/code cues even when their lowercase forms are stop
    words. Quoted one/two-character ASCII identifiers also survive filtering.
    Matching remains caseless; source evidence is never rewritten.
    """
    if not query:
        return set()
    original = unicodedata.normalize("NFC", query)
    words = lexical_terms(original)
    terms = {word for word in words
             if (len(word) >= 2 or word.isdecimal() or word.isalpha())
             and word not in _STOPWORDS}
    # Unspaced Han/kana questions can attach prose directly to an exact
    # decimal or Latin identifier. Expose those script-boundary fragments,
    # mirroring source matching without inventing native-language segmentation.
    for word in words:
        if _HAN_KANA_RUN.search(word):
            terms.update(part for part in _HAN_KANA_RUN.split(word)
                         if part and (len(part) >= 2 or part.isdecimal() or part.isalpha())
                         and part not in _STOPWORDS)
    terms.update(
        word.casefold() for word in _WORD_RE.findall(original)
        if len(word) == 2 and word.isascii() and word.isalpha() and word.isupper()
    )
    for match in _QUOTED_SHORT_TERM.finditer(original):
        term = match.group(2) or match.group(3) or match.group(4)
        terms.add(term.casefold())
    return terms


def has_query_evidence(content: str, query_terms: set[str]) -> bool:
    """Match relevance using bounded whole-token batches and early exit."""
    return _has_normalized_query_evidence(content, _normalized_query_terms(query_terms))


def _has_normalized_query_evidence(content: str, terms: set[str]) -> bool:
    if not content or not terms:
        return False
    normalized = unicodedata.normalize("NFC", content).casefold()
    if not any(term in normalized for term in terms):
        return False
    native = not normalized.isascii()
    native_terms = {term for term in terms if len(term) >= 2 and _HAN_KANA_RUN.fullmatch(term)} if native else set()

    def native_match(word: str) -> bool:
        return (not word.isascii() and bool(_HAN_KANA_RUN.search(word)) and (
            any(part in terms for part in _HAN_KANA_RUN.split(word) if part)
            or any(term in word for term in native_terms)
        ))

    start = 0
    batch_size = 65536
    while start < len(normalized):
        end = min(start + batch_size, len(normalized))
        if end < len(normalized):
            # Whitespace cannot bisect a lexical token, including code names.
            boundary = re.search(r"\s", normalized[end:end + batch_size])
            if boundary is None:
                # Minified/whitespace-free input may contain enormous tokens.
                # Stream the remainder rather than split one or allocate all.
                return any(match.group() in terms or native_match(match.group())
                           for match in _LEXICAL_RE.finditer(normalized, start))
            end += boundary.end()
        words = _LEXICAL_RE.findall(normalized[start:end])
        if not terms.isdisjoint(words) or (native and any(native_match(word) for word in words)):
            return True
        start = end
    return False


def occurring_query_terms(content: str, query_terms: set[str]) -> set[str]:
    """Return every normalized term that could match ``content``.

    May include terms that do not match, but never omits one that does.
    """
    normalized = unicodedata.normalize("NFC", content).casefold()
    terms = {term for term in _normalized_query_terms(query_terms) if term in normalized}
    if normalized.isascii():
        # Without native-script text, a match is always a whole word.
        terms = {term for term in terms
                 if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized)}
    return terms


def query_relevance(content: str, query_terms: set[str]) -> float:
    """Score how relevant ``content`` is to a set of query terms, in [0, 1].

    Plain term-overlap scoring: the fraction of query terms that appear
    in the content, weighted slightly by how densely they appear. This is
    deliberately simple (no embeddings, no external calls) so it's cheap
    enough to run per-item in a compression hot path.
    """
    if not query_terms or not content:
        return 0.0

    query_terms = _normalized_query_terms(query_terms)
    content_words = lexical_terms(content)
    if not content_words:
        return 0.0

    matched, match_count = _matching_terms(content_words, query_terms)
    if not matched:
        return 0.0

    coverage = len(matched) / len(query_terms)

    density = min(match_count / len(content_words) * 10, 1.0)

    return min(0.75 * coverage + 0.25 * density, 1.0)


def _is_identifier_term(term: str) -> bool:
    """Query tokens containing decimal digits identify literal evidence."""
    return any(character.isdecimal() for character in term)


def distinguishing_query_terms(contents: Sequence[str], query_terms: set[str]) -> set[str]:
    """Prefer query terms that identify particular records within a document.

    Shared field names should not pin every record when the question names a
    specific entity. Identifiers containing decimal digits remain signals
    even when repeated in most records. Broad queries retain all matching records
    conservatively.
    """
    if not query_terms:
        return set()
    query_terms = _normalized_query_terms(query_terms)
    frequencies: Counter[str] = Counter()
    for content in contents:
        matched, _ = _matching_terms(lexical_terms(content), query_terms)
        frequencies.update(matched)
    distinctive = {term for term, count in frequencies.items()
                   if count <= len(contents) / 2 or _is_identifier_term(term)}
    return distinctive or query_terms


def query_evidence_indices(
    contents: Sequence[str], query_terms: set[str], *, distinguish: bool = True,
) -> set[int]:
    """Locate distinguishing query evidence with one lexical pass per record.

    Equivalent to positive relevance against ``distinguishing_query_terms``.
    Store only matching indices, not tokenized copies of the whole document.
    Downstream passes use ``distinguish=False`` to avoid narrowing protection
    based on frequencies changed by an earlier selection pass.
    """
    terms = _normalized_query_terms(query_terms)
    if not terms:
        return set()
    if not distinguish:
        return {index for index, content in enumerate(contents) if _has_normalized_query_evidence(content, terms)}
    postings: dict[str, list[int]] = {}
    for index, content in enumerate(contents):
        matched, _ = _matching_terms(lexical_terms(content), terms)
        for term in matched:
            postings.setdefault(term, []).append(index)
    distinctive = [indices for term, indices in postings.items()
                   if len(indices) <= len(contents) / 2 or _is_identifier_term(term)]
    selected = (distinctive if distinguish else []) or list(postings.values())
    return {index for indices in selected for index in indices}


_INJECTED_CONTEXT = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


def request_text(message: dict[str, Any]) -> str:
    """Return a user message's own words, without context injected by the client."""
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
    return _INJECTED_CONTEXT.sub("", content).strip() if isinstance(content, str) else ""


def latest_query_terms(messages: list[dict[str, Any]]) -> set[str]:
    """Extract query terms from the most recent user message, if any.

    Looks at the last message with role "user" walking backward, since
    that's the question the current compression pass should stay useful
    for. Returns an empty set (never scores anything as relevant) if
    there's no user message — callers should treat that as "no query
    signal available" and fall back to non-query-aware behavior.
    """
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return extract_query_terms(content)
            if isinstance(content, list):
                text_parts = [
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("type"), str)
                    and block["type"] in {"text", "input_text"}
                    and isinstance(block.get("text"), str)
                ]
                return extract_query_terms(" ".join(text_parts))
            # The current request has no usable textual query. Never reuse an
            # older user's intent for an opaque or unsupported latest message.
            return set()
    return set()
