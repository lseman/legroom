import pytest

from legroom import expand_diff, expand_records, expand_table


@pytest.mark.parametrize(("expand", "limit"), [
    (expand_diff, "max_segments"),
    (expand_records, "max_records"),
    (expand_table, "max_rows"),
])
@pytest.mark.parametrize("value", [True, 1.5, float("nan"), float("inf"), None, "2"])
def test_expansion_requires_positive_integer_limits(expand, limit, value):
    for name in (limit, "max_output_chars"):
        with pytest.raises(ValueError, match=name):
            expand("plain", **{name: value})
