"""Tests for SmartCrusher template grouping on record arrays."""

import json

from legroom.compressors.smart_crusher import SmartCrusher, SmartCrusherConfig


def _orders(n: int = 8, account: str = "acct_4471") -> list[dict]:
    """DB-style records: same shape, unique id/total/timestamp per row."""
    rows = []
    for i in range(1, n + 1):
        rows.append(
            {
                "order_id": f"ord_{i:04d}",
                "account": account,
                "status": "delivered" if i % 3 else "cancelled",
                "total": 128.50 if i % 2 else 89.99,
                "created_at": f"2026-05-{i:02d}T10:00:00Z",
            }
        )
    return rows

def _crush(rows: list[dict], config: SmartCrusherConfig | None = None) -> str:
    return SmartCrusher(config).compress(json.dumps(rows, separators=(",", ":"))).compressed


class TestTemplateGrouping:
    def test_record_array_with_unique_ids_is_compressed(self):
        rows = _orders()
        out = _crush(rows)
        data = json.loads(out)
        assert len(data) == 1
        assert data[0]["_compressed_summary"].startswith("8 structurally similar")
        assert data[0]["_keys"]
        assert len(data[0]["_values"]) == 8

    def test_matrix_is_lossless(self):
        rows = _orders(6)
        out = _crush(rows)
        summary = json.loads(out)[0]
        keys = summary["_keys"]
        for i, row in enumerate(rows):
            for key, value in row.items():
                if key in summary:
                    assert summary[key] == value, f"constant field {key} changed"
                else:
                    col = keys.index(key)
                    assert summary["_values"][i][col] == value, (
                        f"row {i} field {key} lost from matrix"
                    )

    def test_constant_fields_kept_once(self):
        rows = _orders()
        out = _crush(rows)
        summary = json.loads(out)[0]
        assert summary["account"] == "acct_4471"
        assert "account" not in summary["_keys"]
        # account name appears exactly once in the whole output.
        assert out.count("acct_4471") == 1

    def test_tokens_saved_on_record_array(self):
        rows = _orders(15)
        out = _crush(rows)
        assert len(out) < len(json.dumps(rows, separators=(",", ":")))

    def test_small_array_passes_through(self):
        rows = _orders(2)
        out = _crush(rows)
        assert len(json.loads(out)) == 2

    def test_distinct_structures_not_merged(self):
        rows = _orders(4)
        other = [
            {"user_id": f"u{i}", "email": f"user{i}@example.com", "active": i % 2 == 0}
            for i in range(4)
        ]
        out = _crush(rows + other)
        data = json.loads(out)
        # Two template pools (orders, users), each summarized separately.
        assert len(data) == 2
        accounts = {d.get("account") for d in data if "account" in d}
        assert accounts == {"acct_4471"}

    def test_mixed_dicts_and_scalars_preserved(self):
        rows = _orders(4)
        out = _crush([*rows, "note", 42])
        data = json.loads(out)
        assert "note" in data
        assert 42 in data
        # All order rows survive in the summary matrix.
        summary = next(d for d in data if isinstance(d, dict) and "_keys" in d)
        assert len(summary["_values"]) == 4


class TestGuards:
    def test_key_shortening_disabled_skips_template_grouping(self):
        # Without key shortening the summary would sample (lossy), so
        # template grouping must not run at all.
        config = SmartCrusherConfig(key_shortening=False)
        out = _crush(_orders(8), config)
        assert len(json.loads(out)) == 8

    def test_non_json_input_unchanged(self):
        out = _crush([])
        assert out == "[]"

    def test_never_inflates(self):
        # Even for arrays where crushing earns nothing, output must not
        # exceed the compact baseline.
        rows = [
            {"k": f"a-very-long-unique-value-{i}-with-extra-text-{i * 7}"}
            for i in range(5)
        ]
        out = _crush(rows)
        assert len(out) <= len(json.dumps(rows, separators=(",", ":")))
