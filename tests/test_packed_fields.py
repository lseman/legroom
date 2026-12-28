import pytest

from legroom import expand_diff, expand_table


@pytest.mark.parametrize(("expand", "payload"), [
    (expand_diff, '{"_legroom_diff":1,"dictionary":[],"segments":["a"],"segments":["b"]}'),
    (expand_table, '{"_legroom_table":1,"delimiter":",","header":["a","b"],"rows":[["x","y"]],"rows":[]}'),
    (expand_table, '{"_legroom_table":1,"delimiter":",","header":["a","b"],"fixed":{"0":"a","0":"b"},"rows":[["x"]]}'),
])
def test_reject_duplicate_fields_only_in_packed_documents(expand, payload):
    with pytest.raises(ValueError, match="duplicate"):
        expand(payload)
    plain = '{"text":"a","text":"b"}'
    assert expand(plain) == plain
