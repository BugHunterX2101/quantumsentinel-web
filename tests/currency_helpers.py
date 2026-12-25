# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Exchange rates for tests of the paper account's currencies: no test asks
Yahoo for one (conftest.py)."""
import time
from decimal import Decimal

from backend.services import fx_rates

# Units of each currency that one dollar buys: round numbers near the real ones.
PER_DOLLAR = {"JPY": "150", "GBP": "0.8", "EUR": "0.9", "INR": "85", "ZAR": "18", "KRW": "1400"}


def sheet(taken_at: float | None = None, **per_dollar) -> fx_rates.Sheet:
    """A sheet with PER_DOLLAR's rates, or with ``per_dollar``'s in their
    place. A currency given as None has no usable rate."""
    at = time.time() if taken_at is None else taken_at
    prices = {**PER_DOLLAR, **per_dollar}
    rates = {"USD": fx_rates.Rate("USD", Decimal(1), at, "the dollar itself")}
    rates.update({c: fx_rates.Rate(c, Decimal(str(p)), at, "test") for c, p in prices.items() if p is not None})
    return fx_rates.Sheet(at, rates, {c: "it failed a check" for c, p in prices.items() if p is None})


class FakeRates:
    """Stands in for fx_rates.current_sheet. ``taken`` counts the calls."""

    def __init__(self):
        self.taken = 0
        self.now = sheet()

    def __call__(self):
        self.taken += 1
        return self.now

    def set(self, **per_dollar):
        """From now on, these rates."""
        self.now = sheet(**per_dollar)
