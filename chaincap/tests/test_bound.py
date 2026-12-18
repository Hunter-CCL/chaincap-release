"""Cost model + the Cost(tau) <= beta*Cost* check."""
from chaincap.bound import (amplification, bound_satisfied, budget_cap, call_cost,
                            price_for)


def test_call_cost_uses_table():
    c_in, c_out = price_for("qwen/qwen-2.5-72b-instruct")
    assert call_cost("qwen/qwen-2.5-72b-instruct", 1000, 1000) == c_in * 1000 + c_out * 1000


def test_unknown_model_falls_back_not_crash():
    assert call_cost("some/unknown-model", 10, 10) > 0


def test_budget_cap_none_without_cost_star():
    assert budget_cap(2.0, None) is None
    assert budget_cap(2.0, 0.01) == 0.02


def test_amplification():
    assert amplification(0.05, 0.01) == 5.0
    assert amplification(0.05, None) is None


def test_bound_satisfied():
    assert bound_satisfied(0.019, 0.02) is True
    assert bound_satisfied(0.05, 0.02) is False
    assert bound_satisfied(0.02002, 0.02) is True     # within tolerance
    assert bound_satisfied(999.0, None) is True       # no cap set -> trivially ok
