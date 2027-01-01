# Additional terms under AGPL-3.0 section 7: see NOTICE
"""What the event engine charges for borrowing shares.

A short pays its first day with the fill that opens it, and a day at every
later bar it is held into. Only shares a fill sells short are borrowed: the
part of a sell that closes a long pays nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

from backend.services import event_simulator as es
from test_event_engine_positions import DRIFT, _scripted
from test_event_engine_state import CONFIGS, panel

RETAIL = es.TransactionCostModel()  # the "retail" preset
DAY = RETAIL.borrow_rate_annual / 252


@pytest.mark.parametrize("held, quantity, newly_short", [
    (100.0, -100.0, 0.0),    # closes a long
    (100.0, -40.0, 0.0),     # sells part of a long
    (100.0, -150.0, 50.0),   # flips a long: only the shares past zero
    (0.0, -100.0, 100.0),    # opens a short
    (-50.0, -30.0, 30.0),    # adds to a short: the rest of it pays by the day
    (-50.0, 20.0, 0.0),      # covers part of a short
    (-50.0, 80.0, 0.0),      # flips a short
    (0.0, 100.0, 0.0),       # opens a long
])
def test_a_fill_borrows_only_the_shares_it_sells_short(held, quantity, newly_short):
    market = es.MarketEvent(ticker="A", open=100.0, close=100.0)
    fill = RETAIL.compute_fill(es.OrderEvent(ticker="A", quantity=quantity), market, 0.01, held)
    assert fill.quantity == quantity
    assert fill.borrow_cost == pytest.approx(newly_short * fill.fill_price * DAY, rel=1e-12, abs=0.0)


@pytest.fixture
def spy(monkeypatch):
    """Every fill the engine books, with the position it found."""
    seen: list[tuple[float, es.FillEvent]] = []
    process_fill = es.Portfolio.process_fill

    def recording(self, fill):
        seen.append((self.positions.get(fill.ticker, 0.0), fill))
        process_fill(self, fill)

    monkeypatch.setattr(es.Portfolio, "process_fill", recording)
    return seen


@pytest.mark.parametrize("config", CONFIGS)
def test_a_run_pays_borrow_on_its_shorts_only(spy, config):
    prices = panel()
    result = es.run_event_backtest(list(prices), prices, **CONFIGS[config])
    assert any(held > 0 > fill.quantity for held, fill in spy)  # it does sell longs
    if not CONFIGS[config].get("allow_short"):
        assert result["total_borrow_cost"] == 0.0
        assert all(fill.borrow_cost == 0.0 for _, fill in spy)
        return
    assert result["total_borrow_cost"] > 0
    rate = {"institutional": 0.005}.get(CONFIGS[config].get("cost_model_name"), 0.015)
    for held, fill in spy:
        short = max(0.0, -(held + fill.quantity)) - max(0.0, -held)
        assert fill.borrow_cost == pytest.approx(max(0.0, short) * fill.fill_price * rate / 252, rel=1e-9)


@pytest.mark.parametrize("prices, signals, params, short", [
    # A long-only exit sized as a flip, so the engine recomputes the fill for
    # the shares held (test_event_engine_positions has the arithmetic).
    ({"A": np.array([100.0] * 7 + [80.0, 50.0, 160.0, 150.0, 150.0])}, {(5, "A"): 1, (8, "A"): -1},
     {"fraction": 0.5}, False),
    # A flip that would leave the book past its leverage limit: recomputed too.
    ({"A": np.full(12, 100.0), "B": np.array([100.0] * 7 + [500.0] * 5), "C": np.array([100.0] * 7 + [300.0] * 5)},
     {(5, "A"): 1, (5, "B"): 1, (5, "C"): 1, (8, "C"): -1}, {"fraction": 0.2, "leverage_limit": 0.65}, True),
    # A plain close, where shorting is allowed.
    (DRIFT, {(5, "A"): 1, (5, "B"): 1, (8, "A"): 0}, {"fraction": 0.3}, True),
], ids=["long_only_cap", "leverage_cap", "close"])
def test_a_sell_the_engine_cuts_to_the_position_borrows_nothing(spy, monkeypatch, prices, signals, params, short):
    monkeypatch.setattr(es, "MACrossoverStrategy", _scripted(signals))
    result = es.run_event_backtest(list(prices), prices, strategy_params=params, allow_short=short)
    held, sold = spy[-1]
    assert held > 0 and sold.quantity == -held
    assert result["total_borrow_cost"] == 0.0 and all(fill.borrow_cost == 0.0 for _, fill in spy)


def test_a_flipped_short_pays_its_first_day_and_every_day_it_is_held(spy, monkeypatch):
    prices = np.array([100.0] * 9 + [90.0, 92.0, 94.0, 94.0])
    monkeypatch.setattr(es, "MACrossoverStrategy", _scripted({(5, "A"): 1, (8, "A"): -1}))
    result = es.run_event_backtest(["A"], {"A": prices}, strategy_params={"fraction": 0.5}, allow_short=True)
    held, flip = spy[-1]
    short = -(held + flip.quantity)
    assert held > 0 and short > 100.0
    # Filled at bar 9; held into bars 10, 11 and 12.
    paid = short * (flip.fill_price + prices[10:].sum()) * DAY
    assert result["total_borrow_cost"] == round(paid, 2) and paid > 1.0
