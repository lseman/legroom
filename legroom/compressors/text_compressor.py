"""Text compressor — sentence-level compression with TF-IDF ranking.

Optimized with:
  1. Per-document IDF scores computed in one pass
  2. Sentence splitting cache to avoid re-splitting identical content
  3. Retained sentence text preserves internal whitespace
  4. Fast dict lookups for IDF scoring

This is the single biggest win for plain-text tool outputs (grep results,
log dumps, file reads) that previously got near-zero compression.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from collections import Counter, OrderedDict
from itertools import chain, groupby, islice
from threading import RLock
from typing import Literal

from ..analysis.query_relevance import lexical_terms, query_evidence_indices
from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Sentence splitting — handles common English abbreviations and edge cases
# ---------------------------------------------------------------------------

# Common abbreviations that should NOT trigger a sentence break.
_ABBREVS = frozenset(
    [
        "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr",
        "vs", "etc",
        "e.g", "i.e", "E.g", "I.e", "U.S", "U.K",
        "Inc", "Ltd", "Corp", "Co", "St", "Ave", "Blvd",
        "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
        "US", "UK", "UN", "NATO", "WHO", "USA",
        "src", "lib", "bin", "etc",
    ]
)

# Match candidate boundaries, including closing quotes/brackets. Western
# boundaries require a following capital/opening delimiter; CJK punctuation
# terminates sentences without requiring whitespace or case.
_SENTENCE_BOUNDARY = re.compile(
    r"""(?P<western>[.!?])(?P<wclose>["'”’»）)\]」』】》〉]*)\s+"""  # noqa: RUF001 — intentional Unicode sentence punctuation
    r"""|(?P<cjk>[。！？])(?P<cclose>["'”’»）)\]」』】》〉]*)[ \t]*"""  # noqa: RUF001 — intentional Unicode sentence punctuation
)
_SENTENCE_OPENERS = frozenset('"\'(（[【“‘«「『')  # noqa: RUF001 — intentional Unicode sentence punctuation

_COMPRESS_SUMMARY = "[{n} sentences omitted]"
_REPEAT_SUMMARY = "... (repeated {n} times)"
# Shorter runs cost about as much as their marker.
_MIN_REPEAT_RUN = 4

# Outcome lines in command output. Rarity ranking alone can discard the one
# line that matters after hundreds of similar progress lines.
_FAILURE = re.compile(
    r"\b(?:errors?|fail(?:ed|ures?)|fatal|panic(?:ked)?|exceptions?|traceback|critical|abort(?:ed)?"
    r"|undefined reference|segmentation fault|core dumped|\d+ passed|exit (?:code|status))\b"
    r"|\w(?:Error|Exception)\b|^E {3}",
    re.IGNORECASE | re.MULTILINE,
)
_NO_FAILURE = re.compile(r"\b(?:0|no|zero|without)\s+(?:errors?|fail(?:ed|ures?)|exceptions?)\b", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")
_MAX_SAME_FAILURE = 3
_MAX_FAILURE_DETAIL = 20

# A following sentence may carry a constraint through a backward reference
# rather than repeating the queried name. This conservative English cue does
# not attempt general coreference or translation.
_BACKWARD_REFERENCE = re.compile(
    r"^[\s\"'\u201c\u2018(]*"
    r"(?:(?:however|but|yet|nevertheless|nonetheless|therefore|instead|otherwise|also)[,\s]+)?"
    r"(?:it|its|they|their|this|that|these|those)\b", re.IGNORECASE,
)

class _SentenceSplitCache:
    """Bound retained Python strings/tuples, with immutable shared values.

    Accounting includes keys, sentence strings, and tuple storage using
    ``sys.getsizeof``. OrderedDict nodes and the lock add bounded overhead.
    Splitting and hashing happen outside the lock so independent callers can
    proceed concurrently. Oversized results bypass admission.
    """

    def __init__(self, max_entries: int = 512, max_bytes: int = 8 * 1024 * 1024) -> None:
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("cache capacities must be nonnegative")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._cache: OrderedDict[str, tuple[tuple[str, ...], int]] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    def split(self, text: str) -> list[str]:
        if not self.max_entries or not self.max_bytes:
            return _split_sentences(text)
        key = hashlib.sha256(text.encode()).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return list(cached[0])
        result = _split_sentences(text)
        immutable = tuple(result)
        size = sys.getsizeof(key) + sys.getsizeof(immutable) + sum(
            sys.getsizeof(sentence) for sentence in immutable
        )
        if size > self.max_bytes:
            return result
        with self._lock:
            # Another caller may have completed the same split meanwhile.
            if key in self._cache:
                self._cache.move_to_end(key)
                return result
            while self._cache and (
                len(self._cache) >= self.max_entries or self._bytes + size > self.max_bytes
            ):
                _, (_, evicted_size) = self._cache.popitem(last=False)
                self._bytes -= evicted_size
            self._cache[key] = (immutable, size)
            self._bytes += size
        return result

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._cache), "retained_bytes": self._bytes,
                    "max_entries": self.max_entries, "max_bytes": self.max_bytes}


_sentence_split_cache = _SentenceSplitCache()


def _split_sentences_cached(text: str) -> list[str]:
    """Split sentences with bounded, thread-safe caching."""
    return _sentence_split_cache.split(text)


def _split_sentences(text: str) -> list[str]:
    """Split Unicode sentence/line boundaries without rewriting evidence."""
    sentences: list[str] = []
    for line in text.splitlines():
        start = 0
        for boundary in _SENTENCE_BOUNDARY.finditer(line):
            western = boundary.group("western") is not None
            end = boundary.end("wclose" if western else "cclose")
            if western:
                following = line[boundary.end():boundary.end() + 1]
                if not following or not (following.isupper() or following in _SENTENCE_OPENERS):
                    continue
                # Limit this abbreviation lookback; repeated abbreviations
                # must not cause quadratic prefix copies on long lines.
                tail = line[max(start, end - 32):end].rstrip('"\'”’»）)]」』】》〉')  # noqa: RUF001 — intentional Unicode sentence punctuation
                words = tail.rsplit(None, 1)
                if words and words[-1].rstrip(".") in _ABBREVS:
                    continue
            sentence = line[start:end].strip()
            if sentence:
                sentences.append(sentence)
            start = boundary.end()
        remainder = line[start:].strip()
        if remainder:
            sentences.append(remainder)
    return sentences


# ---------------------------------------------------------------------------
# TF-IDF-style scoring
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    {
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
)

def _tokenize(sentence: str) -> list[str]:
    """Extract lowercased words from a sentence."""
    return lexical_terms(sentence)


def _compute_idf_fast(
    n_sentences: int,
    all_tokenized: list[list[str]],
) -> dict[str, float]:
    """Compute IDF from this document's sentence frequencies.

    Vocabulary alone cannot identify IDF: documents with the same words can
    distribute those words across sentences differently.
    """
    # Compute document frequency
    doc_freq: Counter = Counter()
    for tokens in all_tokenized:
        unique = set(tokens)
        for w in unique:
            doc_freq[w] += 1

    # Compute IDF for each word
    idf: dict[str, float] = {}
    for w, df in doc_freq.items():
        if w in _STOPWORDS or len(w) < 2:
            idf[w] = 0.0
        else:
            idf[w] = math.log((n_sentences + 1) / (df + 1)) + 1  # smoothing

    return idf


def _score_sentences(
    sentences: list[str],
) -> list[tuple[float, int]]:
    """Score each sentence using pre-computed IDF for speed.

    TF-IDF-style: rare words within the document get higher weight.
    First ~25% of sentences get a position bonus.
    """
    n = len(sentences)
    if n == 0:
        return []

    # Pool repeated strings only when a small sample shows substantial reuse.
    # Keep both vocabulary lifetime and size bounded; diverse documents use
    # the ordinary path without building a second document-wide vocabulary.
    sample = [_tokenize(sentence) for sentence in sentences[:32]]
    sample_words = sum(map(len, sample))
    share_words = n >= 64 and len({word for tokens in sample for word in tokens}) < sample_words / 2
    tokenized = []
    vocabulary: dict[str, str] = {}
    for tokens in chain(sample, (_tokenize(sentence) for sentence in sentences[32:])):
        if share_words:
            if len(vocabulary) + len(tokens) <= 4096:
                tokens = [vocabulary.setdefault(word, word) for word in tokens]
            else:
                tokens = [vocabulary.get(word, word) for word in tokens]
        tokenized.append(tokens)

    # Compute IDF once for the entire document
    idf = _compute_idf_fast(n, tokenized)

    # Pre-compute position bonus factor (same for all sentences in first 25%)
    top_quarter = n * 0.25
    top_quarter_max = max(top_quarter, 1)

    # Score each sentence using fast dict lookups
    scores: list[float] = []
    for i, tokens in enumerate(tokenized):
        if not tokens:
            scores.append(0.0)
            continue

        # TF-IDF sum — direct dict lookup (fast in Python)
        tfidf_sum = 0.0
        for w in tokens:
            tfidf_sum += idf.get(w, 0.0)

        # Normalize by sentence length (avoid bias toward long sentences)
        tfidf_avg = tfidf_sum / len(tokens)

        # Position bonus: first 25% of sentences get a boost
        pos_bonus = 1.0
        if i < top_quarter:
            pos_bonus = 1.0 + 0.5 * (1.0 - i / top_quarter_max)

        # Length bonus: very short sentences (< 5 words) get a small penalty
        length_bonus = 1.0
        if len(tokens) < 5:
            length_bonus = 0.5 + 0.1 * len(tokens)

        score = tfidf_avg * pos_bonus * length_bonus
        scores.append(score)

    return [(s, i) for i, s in enumerate(scores)]


def _select_mmr(
    sentences: list[str], scored: list[tuple[float, int]], protected: set[int], k: int,
) -> set[int]:
    """Bounded lexical MMR: 256 candidates, 64 anchors, 64 greedy choices.

    Uses normalized TF-IDF salience minus a Jaccard redundancy penalty, following
    the relevance/novelty tradeoff in Carbonell & Goldstein (SIGIR 1998). This is
    lexical reranking, not embedding similarity or a duplicate-equivalence test.
    Remaining slots use TF-IDF order; query-protected evidence is never removed.
    """
    selected = set(protected)
    if len(selected) >= k:
        return selected
    pool = list(islice((index for _, index in scored if index not in selected), 256))
    anchors = list(islice((index for _, index in scored if index in selected), 64))
    features = {
        index: set(_tokenize(sentences[index])) - (_STOPWORDS - {"no", "not"})
        for index in {*pool, *anchors}
    }
    maximum = max((score for score, _ in scored), default=1.0) or 1.0
    pool_indices = set(pool)
    salience = {index: score / maximum for score, index in scored if index in pool_indices}
    redundancy = dict.fromkeys(pool, 0.0)

    def update(anchor: int) -> None:
        terms = features[anchor]
        for index in pool:
            if index in selected:
                continue
            other = features[index]
            intersection = len(terms & other)
            union = len(terms) + len(other) - intersection
            similarity = intersection / union if union else 0.0
            redundancy[index] = max(redundancy[index], similarity)

    for anchor in anchors:
        update(anchor)
    for _ in range(min(64, max(0, k - len(selected)), len(pool))):
        candidates = [index for index in pool if index not in selected]
        if not candidates:
            break
        chosen = max(candidates, key=lambda index: (
            0.7 * salience[index] - 0.3 * redundancy[index], salience[index], -index,
        ))
        selected.add(chosen)
        update(chosen)
    for _, index in scored:
        if len(selected) >= k:
            break
        selected.add(index)
    return selected


def _protected_sentence_indices(
    sentences: list[str], query_terms: set[str], *, distinguish: bool = True, preceding_context: bool = False,
    protected_sentences: set[str] | None = None,
) -> set[int]:
    """Shared query and backward-reference protection for sentence/token passes."""
    relevant = query_evidence_indices(sentences, query_terms, distinguish=distinguish)
    if protected_sentences:
        relevant.update(i for i, sentence in enumerate(sentences) if sentence in protected_sentences)
    if relevant or preceding_context:
        for index in range(len(sentences)):
            if ((index == 0 and preceding_context) or index - 1 in relevant) and _BACKWARD_REFERENCE.match(sentences[index]):
                relevant.add(index)
    return relevant


def failure_evidence(content: str) -> set[str]:
    """Return sentences reporting failures, with their indented detail lines.

    Detail lines cover stack frames and compiler notes. Failures differing only
    in digits are pinned a few times, so a flood of them remains compressible.
    """
    if not _FAILURE.search(content):
        return set()
    evidence: set[str] = set()
    seen: Counter[str] = Counter()
    detail = 0
    traceback = False
    for line in content.splitlines():
        if _FAILURE.search(_NO_FAILURE.sub("", line)):
            template = _DIGITS.sub("0", line)
            seen[template] += 1
            pinned = seen[template] <= _MAX_SAME_FAILURE
            detail = _MAX_FAILURE_DETAIL if pinned else 0
            traceback = pinned and line.lstrip().startswith("Traceback ")
        elif line[:1].isspace() and line.strip():
            pinned = detail > 0
            detail -= 1
        else:
            # The exception following a traceback need not be named "...Error".
            pinned = traceback and bool(line.strip())
            detail = 0
            traceback = False
        if pinned:
            evidence.update(_split_sentences(line))
    return evidence


def _collapse_runs(sentences: list[str], keep: set[str]) -> tuple[list[str], list[int]]:
    """Merge long runs of identical adjacent sentences into one entry and a count."""
    merged: list[str] = []
    counts: list[int] = []
    for sentence, run in groupby(sentences):
        length = sum(1 for _ in run)
        if length >= _MIN_REPEAT_RUN and sentence not in keep:
            merged.append(sentence)
            counts.append(length)
        else:
            merged.extend([sentence] * length)
            counts.extend([1] * length)
    return merged, counts


_NUMBER = re.compile(r"([0-9]+)")


def _numbered_step(previous: list[str], current: list[str]) -> tuple[int, ...]:
    """Identify fields advancing by one, with all other text exactly equal."""
    if len(previous) != len(current):
        return ()
    advancing = []
    for index, (old, new) in enumerate(zip(previous, current, strict=True)):
        if old == new:
            continue
        if index % 2 == 0 or max(len(old), len(new)) > 18:
            return ()
        if str(int(old) + 1).zfill(len(old)) != new:
            return ()
        advancing.append(index)
    return tuple(advancing)


def _adaptive_selection(sentences: list[str], relevant: set[int], k: int) -> set[int] | None:
    """Thin predictable numbered runs only for a focused evidence lookup."""
    if len(sentences) < 12 or not relevant or len(relevant) >= k:
        return None
    keep = {0, len(sentences) - 1}
    for index in relevant:
        keep.update(range(max(0, index - 1), min(len(sentences), index + 2)))
    previous = _NUMBER.split(sentences[0])
    last_step: tuple[int, ...] = ()
    for index in range(1, len(sentences)):
        current = _NUMBER.split(sentences[index])
        step = _numbered_step(previous, current)
        # Drop only interior records with the same progression on both sides.
        if not step or step != last_step:
            keep.add(index - 1)
        if len(keep) >= k:
            return None
        previous, last_step = current, step
    return keep


class TextCompressor:
    """Sentence-level text compression with TF-IDF ranking.

    Content below ``min_sentences`` passes through unchanged; summarising
    tiny documents throws away too much.
    ``keep_ratio`` applies across the entire document. An optional explicit
    ``max_sentences`` cap can limit selection; matching query evidence remains
    protected even when it exceeds that cap.
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        min_sentences: int = 3,
        max_sentences: int | None = None,
        selection_strategy: Literal["tfidf", "mmr", "adaptive"] = "tfidf",
    ) -> None:
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        if not isinstance(min_sentences, int) or isinstance(min_sentences, bool) or min_sentences <= 0:
            raise ValueError("min_sentences must be a positive integer")
        if max_sentences is not None and (
            not isinstance(max_sentences, int) or isinstance(max_sentences, bool) or max_sentences <= 0
        ):
            raise ValueError("max_sentences must be a positive integer or None")
        if selection_strategy not in {"tfidf", "mmr", "adaptive"}:
            raise ValueError("selection_strategy must be tfidf, mmr or adaptive")
        self.selection_strategy = selection_strategy
        self.keep_ratio = keep_ratio
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences

    def compress(
        self,
        content: str,
        source_hint: str = "text",
        model: str = "gpt-4o",
        query_terms: set[str] | None = None,
        protected_sentences: set[str] | None = None,
    ) -> CompressOutput:
        """Compress text via sentence-level TF-IDF ranking.

        Returns the original text unchanged if there are fewer than
        ``min_sentences`` sentences (nothing to summarise).
        """
        if self.keep_ratio == 1.0 and self.max_sentences is None:
            tokens = count_tokens(content, model)
            return CompressOutput(content, tokens, tokens, "text_compressor")

        # Split the source directly: spaces and tabs inside retained evidence
        # can be literal values, rather than expendable presentation layout.
        sentences = _split_sentences_cached(content)
        if len(sentences) < self.min_sentences:
            tokens = count_tokens(content, model)
            return CompressOutput(content, tokens, tokens, "text_compressor")

        # Query matches are found before merging runs: repeated evidence must
        # keep its multiplicity, and merging would change term frequencies.
        relevant = _protected_sentence_indices(
            sentences, query_terms or set(), protected_sentences=protected_sentences,
        )
        relevant_text = {sentences[index] for index in relevant}
        merged, counts = _collapse_runs(sentences, relevant_text)
        if len(merged) != len(sentences):
            sentences = merged
            relevant = {i for i, sentence in enumerate(sentences) if sentence in relevant_text}
        n = len(sentences)

        # How many to keep
        k = max(self.min_sentences, int(n * self.keep_ratio))
        if self.max_sentences is not None:
            k = min(k, self.max_sentences)
        k = min(k, n)

        # Query evidence is a retention constraint, not just a ranking bonus.
        # Keep matching sentences even when they exceed the nominal budget.
        # Prefer query terms that distinguish records in this document. A
        # shared field name ("checksum") must not pin every record when the
        # query also names a specific batch. If no term distinguishes records,
        # conservatively retain all matches to the broad query.
        # Reported failures are pinned too. They count toward the budget rather
        # than extending it.
        failures = failure_evidence(content)
        pinned = relevant | {i for i, sentence in enumerate(sentences) if sentence in failures}
        adaptive = None
        if self.selection_strategy == "adaptive":
            adaptive = _adaptive_selection(sentences, relevant, k)
        keep_indices = adaptive | pinned if adaptive is not None else set(pinned)
        if adaptive is None and len(keep_indices) < k:
            scored = _score_sentences(sentences)
            scored.sort(key=lambda x: x[0], reverse=True)
            if self.selection_strategy == "mmr":
                keep_indices = _select_mmr(sentences, scored, pinned, k)
            else:
                for _, idx in scored:
                    if len(keep_indices) >= k:
                        break
                    keep_indices.add(idx)

        if len(keep_indices) == sum(counts):
            tokens = count_tokens(content, model)
            return CompressOutput(
                content, tokens, tokens, "text_compressor",
                metadata={"selection_strategy": self.selection_strategy},
            )

        # Mark each gap where it occurred. A single trailing summary makes
        # unrelated surviving passages appear adjacent in the source.
        output_parts: list[str] = []
        omitted_count = 0
        for i, sentence in enumerate(sentences):
            if i in keep_indices:
                if omitted_count:
                    output_parts.append(_COMPRESS_SUMMARY.format(n=omitted_count))
                    omitted_count = 0
                output_parts.append(sentence)
                if counts[i] > 1:
                    output_parts.append(_REPEAT_SUMMARY.format(n=counts[i]))
            else:
                omitted_count += counts[i]
        if omitted_count:
            output_parts.append(_COMPRESS_SUMMARY.format(n=omitted_count))

        compressed = "\n".join(output_parts)

        tokens_before = count_tokens(content, model)
        tokens_after = count_tokens(compressed, model)
        if tokens_after >= tokens_before:
            compressed = content
            tokens_after = tokens_before

        return CompressOutput(
            compressed=compressed,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="text_compressor",
            metadata={"selection_strategy": self.selection_strategy},
        )
