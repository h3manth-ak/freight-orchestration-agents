import pytest

from freight.routing import after_router, after_sanctions


def test_only_a_parsed_shipment_is_screened():
    assert after_router({"shipment": {"origin": "US"}}) == "sanctions"
    assert after_router({"shipment": None}) == "human"


@pytest.mark.parametrize("status,target", [("CLEAR", "fanout"), ("REVIEW", "human"),
                                           ("UNKNOWN", "human"), ("DENIED", "blocked")])
def test_only_clear_screening_proceeds(status, target):
    assert after_sanctions({"screening": {"status": status}}) == target
