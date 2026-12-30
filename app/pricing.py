"""Model prices ($ per 1M tokens): (input, output). Cache discounts are ignored: an upper bound.

Source: https://developers.openai.com/api/docs/pricing (November 2026).
"""

PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES_PER_M.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
