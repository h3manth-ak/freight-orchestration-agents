import pytest

from freight.parser import rule_extractor


def test_reads_key_value_text():
    assert rule_extractor("origin: US;\n destination : DE ;") == {
        "origin": "US", "destination": "DE"}


def test_unknown_keys_are_kept_for_validation():
    assert rule_extractor("hazmat_un: UN3480") == {"hazmat_un": "UN3480"}


@pytest.mark.parametrize("text", ["origin: US; contains UN3480", "origin: US; origin: DE"])
def test_nothing_is_silently_dropped(text):
    with pytest.raises(ValueError):
        rule_extractor(text)
