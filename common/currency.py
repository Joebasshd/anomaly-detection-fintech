DEFAULT_CURRENCY = "GBP"
CURRENCY_BY_SYMBOL = {"£": "GBP", "€": "EUR", "$": "USD"}

# Fixed mid-2025 rates, matching the period of the historical data. Live rates would make
# the same transaction score differently from one day to the next.
GBP_PER_UNIT = {"GBP": 1.0, "EUR": 0.85, "USD": 0.74}


def to_gbp(amount: float, currency: str) -> float:
    """Convert an amount to pounds so that different currencies can be compared."""
    return round(amount * GBP_PER_UNIT[currency], 2)
