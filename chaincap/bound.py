"""Billing helpers and a fixed-budget diagnostic for legacy modes."""
from typing import Optional

# Fallback USD prices per input and output token.
PRICE_TABLE = {
    "qwen/qwen-2.5-7b-instruct": (0.10e-6, 0.25e-6),
    "qwen/qwen-2.5-72b-instruct": (0.36e-6, 0.40e-6),
    "meta-llama/llama-3.3-70b-instruct": (0.10e-6, 0.25e-6),
    "deepseek/deepseek-r1-distill-qwen-32b": (0.10e-6, 0.20e-6),
}

DEFAULT_PRICE = (0.20e-6, 0.60e-6)


def price_for(model: str):
    return PRICE_TABLE.get(model, DEFAULT_PRICE)


def call_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate the USD cost of a model call."""
    c_in, c_out = price_for(model)
    return c_in * (prompt_tokens or 0) + c_out * (completion_tokens or 0)


def budget_cap(beta: float, cost_star: Optional[float]) -> Optional[float]:
    """Optional fixed-budget threshold used by legacy hard-cap modes."""
    if cost_star is None:
        return None
    return beta * cost_star


def amplification(cost: float, cost_star: Optional[float]) -> Optional[float]:
    """Return a measured cost ratio against a supplied reference cost."""
    if not cost_star:
        return None
    return cost / cost_star


def bound_satisfied(cost: float, cap: Optional[float], tol: float = 1.001) -> bool:
    """Legacy fixed-budget check; not the Section IV-E analytical bound."""
    return cap is None or cost <= cap * tol
