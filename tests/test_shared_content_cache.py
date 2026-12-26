"""Results reused across compress() calls match uncached compression."""

import json
import random

import pytest

from legroom import CompressConfig, compress
from legroom.analysis.query_relevance import occurring_query_terms
from legroom.runtime.pipeline import TransformPipeline


def _contents() -> list[str]:
    rng = random.Random(5)
    records = [{"id": i, "name": f"user{i}", "note": "café" if i == 4 else "x"} for i in range(30)]
    return [
        json.dumps(records),
        "Report follows. " + json.dumps(records, indent=1) + "\nDone.",
        json.dumps({"payload": json.dumps(records, indent=1)}),
        "\n".join(f"Step {i} loaded module_{rng.randrange(9)} for zephyr." for i in range(60)),
        "\n".join(f"2026-01-02 03:00:{i % 60:02d} INFO job {i} user{i % 7} ok" for i in range(80)),
        "\n".join(f"src/a{i // 20}.py:{i}: value_{i} = zephyr({i})" for i in range(60)),
        "\n".join(f"\x1b[32mok\x1b[0m item {i}" for i in range(40)),
        "\n".join(f"記録{i}は承認番号{i}です。" for i in range(40)),
        "import os\n\n\n\ndef f(x):\n\n\n    return {'zephyr': x}\n\n\n\n" * 8,
    ]


QUERIES = ["", "Find zephyr", "Show user4", "What about user4 and item 7?", "café", "module_3 job 12",
           "unrelated words entirely", "承認番号7", "Is 3 or c++ relevant to user5?"]


@pytest.mark.parametrize("strategy", ["tfidf", "mmr", "adaptive"])
def test_warm_results_equal_cold_results(strategy):
    config = CompressConfig(protect_recent=0, text_selection_strategy=strategy)
    history = [{"role": "assistant", "content": content} for content in _contents()]
    for query in [*QUERIES, *reversed(QUERIES)]:
        messages = [*history, {"role": "user", "content": query}]
        cold = TransformPipeline(
            text_selection_strategy=strategy, thinking_compact_enabled=True,
        ).apply(messages, config=config)
        warm = compress(messages, config=config)
        assert warm.messages == cold.messages, query


def test_unchanged_history_is_not_recompressed(monkeypatch):
    calls = []
    from legroom.compressors.content_router import ContentRouter

    route = ContentRouter.compress
    monkeypatch.setattr(ContentRouter, "compress", lambda self, content, *args, **kwargs: (
        calls.append(content), route(self, content, *args, **kwargs))[1])
    history = [{"role": "assistant", "content": f"Unique cache probe {i}. " * 30} for i in range(4)]
    config = CompressConfig(protect_recent=0)
    compress([*history, {"role": "user", "content": "First question"}], config=config)
    assert calls
    calls.clear()
    compress([*history, {"role": "user", "content": "Another topic"}], config=config)
    assert not [content for content in calls if "cache probe" in content]


def test_settings_do_not_share_results():
    content = "\n".join(f"Entry {i} describes topic_{i} in detail." for i in range(50))
    sizes = {ratio: compress([{"role": "assistant", "content": content}], config=CompressConfig(
        protect_recent=0, text_keep_ratio=ratio)).tokens_after for ratio in (0.2, 0.8)}
    assert sizes[0.2] < sizes[0.8]


def test_occurring_terms_use_whole_words():
    assert occurring_query_terms("tag v17 item 7", {"7", "17", "tag"}) == {"7", "tag"}
    assert occurring_query_terms("uses C++ here", {"c++"}) == {"c++"}
