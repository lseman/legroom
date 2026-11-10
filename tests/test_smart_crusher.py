"""Tests for SmartCrusher template grouping on record arrays."""

import json

import pytest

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
        assert data[0]["_legroom_records"] == 2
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
        # Distinct schemas remain separate. Small groups may stay literal when
        # a matrix would cost more tokens than their original representation.
        assert len(data) >= 2
        assert _expand_matrix_rows(data) == rows + other
        assert not any("account" in item and "user_id" in item for item in data)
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


def _expand_matrix_rows(encoded):
    """Independent reference reconstruction of the documented matrix format."""
    restored = []
    for value in encoded:
        if not isinstance(value, dict) or "_legroom_records" not in value:
            restored.append(value)
            continue
        fixed = {key: item for key, item in value.items()
                 if key not in {"_legroom_records", "_keys", "_values", "_count", "_compressed_summary"}}
        if "_values" in value:
            for row in value["_values"]:
                restored.append({**fixed, **dict(zip(value["_keys"], row, strict=True))})
        else:
            restored.extend(dict(fixed) for _ in range(value["_count"]))
    return restored


def test_full_nested_values_and_long_strings_round_trip():
    rows = [{
        "id": f"row_{i}",
        "fixed": {f"key_{j}": {"proof": [j, True, None]} for j in range(12)},
        "description": f"prefix-{i}-" + "important full source evidence " * 20,
        "measurements": [{"index": j, "value": i * j} for j in range(20)],
    } for i in range(10)]
    output = _crush(rows)
    assert _expand_matrix_rows(json.loads(output)) == rows
    assert len(output) < len(json.dumps(rows, separators=(",", ":")))


def test_interleaved_schemas_and_scalars_keep_original_record_order():
    rows = [*_orders(4), "separator", {"event": "boundary"}, *_orders(4), 42]
    assert _expand_matrix_rows(json.loads(_crush(rows))) == rows


def test_query_relevant_and_recent_records_stay_in_original_positions():
    rows = _orders(12)
    crusher = SmartCrusher(SmartCrusherConfig(protect_recent=2))
    output = crusher.compress(json.dumps(rows), query_terms={"ord_0005"})
    encoded = json.loads(output.compressed)
    assert rows[4] in encoded
    assert encoded[-2:] == rows[-2:]
    assert _expand_matrix_rows(encoded) == rows


def test_identical_records_preserve_multiplicity_and_nested_constants():
    rows = [{"payload": {"values": list(range(50))}, "status": "ready"}] * 40
    encoded = json.loads(_crush(rows))
    assert encoded[0]["_count"] == 40
    assert _expand_matrix_rows(encoded) == rows


def test_json_value_types_and_missing_fields_remain_distinct():
    rows = [{"value": value, "padding": "constant data " * 15}
            for value in [1, 1.0, True, "1", None, False, 0, 0.0, ""]]
    rows += [{"different": None}] * 3
    restored = _expand_matrix_rows(json.loads(_crush(rows)))
    assert json.dumps(restored, sort_keys=True) == json.dumps(rows, sort_keys=True)


def test_source_metadata_keys_bypass_encoding_without_collision():
    for key in ("_keys", "_values", "_compressed_summary", "_count", "_field_stats", "_varying_samples"):
        rows = [{"id": i, key: "application owned " * 20} for i in range(8)]
        assert json.loads(_crush(rows)) == rows


def test_column_order_is_stable_and_follows_source_schema():
    rows = [{"third": i, "first": i * 2, "second": i * 3, "fixed": "same"} for i in range(20)]
    encoded = json.loads(_crush(rows))
    assert encoded[0]["_keys"] == ["third", "first", "second"]
    assert _crush(rows) == _crush(rows)


def test_unicode_json_never_inflates_when_ascii_escaping_costs_more():
    rows = [{"字": "東京" + str(i)} for i in range(6)]
    content = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    result = SmartCrusher().compress(content)
    assert result.tokens_saved >= 0
    assert _expand_matrix_rows(json.loads(result.compressed)) == rows


def test_document_wide_query_can_factor_records_without_losing_any_evidence():
    rows = [{"account": "acct_4471", "id": i, "details": "full evidence " * 20}
            for i in range(20)]
    result = SmartCrusher().compress(json.dumps(rows), query_terms={"acct_4471"})
    assert result.tokens_saved > 0
    assert _expand_matrix_rows(json.loads(result.compressed)) == rows


def test_pipeline_retains_nested_evidence_with_real_compression():
    from pathlib import Path

    from legroom import compress

    fixture = json.loads((Path(__file__).parents[1] / "benchmarks/fixtures/nested_json_evidence.json").read_text())
    result = compress(fixture["messages"])
    original = json.loads(fixture["messages"][2]["content"])
    reconstructed = _expand_matrix_rows(json.loads(result.messages[2]["content"]))
    assert reconstructed == original
    assert result.tokens_saved > 0


def test_duplicate_json_keys_and_high_precision_numbers_preserve_original_wire_text():
    contents = [
        '[{"id":1,"id":2,"data":"evidence"}]',
        '[{"value":0.12345678901234567890123456789}]',
        '[{"value":1e9999}]',
        '[{"value":1e-9999}]',
        '[{"value":1e9999999999999999999999999999999}]',
    ]
    for content in contents:
        result = SmartCrusher().compress(content)
        assert result.compressed == content
        assert result.tokens_saved == 0


def test_shared_field_names_do_not_hide_specific_query_record():
    from legroom import expand_records
    from legroom.analysis.query_relevance import extract_query_terms

    rows = [{'customer': f'customer_B{index}', 'policy': 'Never rotate without a complete review of all recorded evidence.'} for index in range(30)]
    target = {'customer': 'customer_A7', 'policy': 'Never rotate without a complete review of all recorded evidence.'}
    rows.insert(15, target)
    result = SmartCrusher().compress(
        json.dumps(rows), query_terms=extract_query_terms('Which customer policy belongs to customer_A7?'),
    )
    assert target in json.loads(result.compressed)
    assert json.loads(expand_records(result.compressed)) == rows
    assert result.tokens_saved > 0


def test_shared_query_fields_support_unspaced_identifiers_and_multiple_matches():
    from legroom import expand_records
    from legroom.analysis.query_relevance import extract_query_terms

    rows = [{'customer': f'顧客B{index}は禁止です', 'policy': 'Never rotate before a complete review of all recorded evidence.'} for index in range(30)]
    targets = [{'customer': f'顧客A{index}は禁止です', 'policy': 'Never rotate before a complete review of all recorded evidence.'} for index in [7, 8]]
    rows[10:10] = targets
    result = SmartCrusher().compress(
        json.dumps(rows), query_terms=extract_query_terms('Which customer policy applies to A7 and A8?'),
    )
    encoded = json.loads(result.compressed)
    assert all(target in encoded for target in targets)
    assert json.loads(expand_records(result.compressed)) == rows


def test_broad_record_question_still_allows_lossless_factoring():
    from legroom import expand_records
    from legroom.analysis.query_relevance import extract_query_terms

    rows = _orders(30)
    result = SmartCrusher().compress(json.dumps(rows), query_terms=extract_query_terms('Which account status and total values were recorded?'))
    assert json.loads(expand_records(result.compressed)) == rows
    assert result.tokens_saved > 0
    assert any('_legroom_records' in item for item in json.loads(result.compressed))


def test_natural_query_keeps_literal_record_through_public_pipeline():
    from legroom import CompressConfig, compress, expand_records

    rows = [{'customer': f'customer_B{index}', 'policy': 'Never rotate without a complete review of all recorded evidence.'} for index in range(30)]
    target = {'customer': 'customer_A7', 'policy': 'Never rotate without a complete review of all recorded evidence.'}
    rows.insert(15, target)
    messages = [{'role': 'assistant', 'content': json.dumps(rows)},
                {'role': 'user', 'content': 'Which customer policy belongs to customer_A7?'}]
    for aware in [False, True]:
        result = compress(messages, config=CompressConfig(
            query_aware=aware, protect_recent=0, output_shaping=False,
            cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
        ))
        assert (target in json.loads(result.messages[0]['content'])) is aware
        assert json.loads(expand_records(result.messages[0]['content'])) == rows
        assert result.tokens_saved > 0


@pytest.mark.parametrize('label', ['東京の観測記録', 'Café́ résumé', 'ملاحظات المصدر'])
def test_unicode_record_matrix_saves_tokens_without_ascii_escape_inflation(label):
    from legroom.compressors.smart_crusher import expand_records

    rows = [{'record_id': f'row_{i}', 'category': label,
             'description': f'{label} {i}', 'status': label} for i in range(30)]
    source = json.dumps(rows, ensure_ascii=False, separators=(',', ':'))
    result = SmartCrusher().compress(source)
    assert result.tokens_saved > 0
    assert label in result.compressed
    assert r'\u' not in result.compressed
    assert json.loads(expand_records(result.compressed)) == rows


def test_unpaired_surrogate_json_remains_source_preserving():
    rows = [{'id': i, 'value': '\ud800'} for i in range(10)]
    source = json.dumps(rows, separators=(',', ':'))
    result = SmartCrusher().compress(source)
    assert result.compressed == source
    assert result.tokens_saved == 0


def test_varying_field_detection_matches_canonical_json_comparison():
    import random
    from copy import deepcopy

    random = random.Random(881)
    choices = [None, True, False, 1, 1.0, -0.0, 0.0, "Café", "Cafe\u0301",
               [True, {"value": -0.0}], [1, {"value": 0.0}],
               {"left": 1, "right": [None, "source"]},
               {"right": [None, "source"], "left": 1}]
    for _ in range(300):
        rows = [{f'field{i}': deepcopy(random.choice(choices)) for i in range(8)
                 if random.random() > 0.15} for _ in range(10)]
        constant = deepcopy(random.choice(choices))
        for row in rows:
            row['constant'] = deepcopy(constant)
        keys = dict.fromkeys(key for row in rows for key in row)
        expected = [key for key in keys if len({json.dumps(row[key], sort_keys=True,
                    separators=(',', ':')) for row in rows if key in row}) > 1]
        original = deepcopy(rows)
        assert SmartCrusher()._find_varying_fields(rows) == expected
        assert rows == original


@pytest.mark.parametrize('left,right', [(True, 1), (1, 1.0), (-0.0, 0.0),
                                        ([True], [1]), ({'value': -0.0}, {'value': 0.0})])
def test_varying_fields_keep_json_types_and_signed_zero_distinct(left, right):
    assert SmartCrusher()._find_varying_fields([{'value': left}, {'value': right}]) == ['value']
