# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The event engine's start and end state (backend/services/event_simulator.py).

A shadow deployment runs the engine one session at a time, each session from
the book the last one stored. That is sound only if:

* without those arguments the engine computes what this engine version always
  has (what every run reports, as recorded in GOLDEN, to well within the last
  bits in which platforms differ; exactly, when the same machine runs both);
* bars run one at a time, through a JSON round trip of the end state between
  them, give exactly the returns and the book of one run over them all;
* a book restated in a later snapshot's units (after a split or a dividend)
  goes on as if the run had used the later snapshot all along.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from backend.services import event_simulator as es
from backend.services import research_trials
from backend.services import strategy_spec as ss

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
BARS = 160


def panel(bars: int = BARS, seed: int = 20261215) -> dict[str, np.ndarray]:
    """Random walks with a cycle each, so every strategy trades both ways.
    In whole cents, so that every platform's maths library gives the same
    prices."""
    rng = np.random.default_rng(seed)
    t = np.arange(bars)
    out = {}
    for i, ticker in enumerate(TICKERS):
        walk = np.cumsum(rng.normal(0.0003, 0.015, bars))
        cycle = 0.08 * np.sin(2 * np.pi * t / (30 + 7 * i) + i)
        out[ticker] = np.round(100.0 * np.exp(walk + cycle), 2)
    return out


CONFIGS = {
    "ma_long_only": dict(strategy_name="ma_crossover", strategy_params={"fast": 5, "slow": 20, "fraction": 0.1}),
    "ma_short_vol": dict(strategy_name="ma_crossover", strategy_params={"fast": 5, "slow": 20},
                         allow_short=True, sizing_method="volatility_target", cost_model_name="institutional"),
    "momentum": dict(strategy_name="momentum",
                     strategy_params={"lookback": 20, "n_long": 2, "n_short": 2, "fraction": 0.15},
                     allow_short=True),
    "mean_rev_short": dict(strategy_name="mean_reversion",
                           strategy_params={"window": 10, "n_std": 1.5, "fraction": 0.2}, allow_short=True),
    "mean_rev_vol_stress": dict(strategy_name="mean_reversion", strategy_params={"window": 10, "n_std": 1.5},
                                sizing_method="volatility_target", cost_multiplier_centi=200),
}

# Recorded with qs-event-engine-2. Engine 1's, recorded before the engine had a
# start or end state, differed only by the borrow it charged on closing sells.
GOLDEN = {
    "ma_long_only": {
        "allow_short": False,
        "annual_return": 0.1451,
        "annual_volatility": 0.0486,
        "calmar_ratio": 6.0773,
        "cost_model": "retail",
        "cvar_5pct": -0.005691,
        "daily_returns": [160, 0.092136, 0.001545069394, -0.007347, 0.010707],
        "drawdown_days": 59,
        "equity_curve": [161, 16763874.52, 1747499432191.0312, 99982.39, 110721.04],
        "final_equity": 109566.83,
        "initial_capital": 100000.0,
        "max_drawdown": -0.0239,
        "n_bars": 160,
        "n_trades": 32,
        "returns": [160, 0.09213564542120405, 0.0015450850561840638, -0.007346532228850284, 0.010706909834343355],
        "risk.equity_exhausted": False,
        "risk.max_drawdown": 0.023878164064020546,
        "risk.max_position_share": 0.12189148702866633,
        "sharpe_ratio": 2.9841,
        "sizing_method": "fixed_fractional",
        "strategy": "ma_crossover",
        "tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "total_borrow_cost": 0.0,
        "total_commission": 340.93,
        "total_return": 0.0957,
        "total_slippage": 285.89,
        "total_transaction_costs": 626.82,
        "win_rate": 0.5349,
    },
    "ma_short_vol": {
        "allow_short": True,
        "annual_return": 0.5559,
        "annual_volatility": 0.1411,
        "calmar_ratio": 6.9726,
        "cost_model": "institutional",
        "cvar_5pct": -0.015479,
        "daily_returns": [160, 0.352966, 0.013332388874000001, -0.019808, 0.027225],
        "drawdown_days": 66,
        "equity_curve": [161, 18926742.54, 2256898235036.6113, 99990.91, 143038.74],
        "final_equity": 141386.28,
        "initial_capital": 100000.0,
        "max_drawdown": -0.0797,
        "n_bars": 160,
        "n_trades": 35,
        "returns": [160, 0.35295793509961715, 0.013332286933243552, -0.019807752984095477, 0.027224503687042097],
        "risk.equity_exhausted": False,
        "risk.max_drawdown": 0.07972706443594146,
        "risk.max_position_share": 0.29434704642355536,
        "sharpe_ratio": 3.9411,
        "sizing_method": "volatility_target",
        "strategy": "ma_crossover",
        "tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "total_borrow_cost": 207.6,
        "total_commission": 377.07,
        "total_return": 0.4139,
        "total_slippage": 347.8,
        "total_transaction_costs": 932.46,
        "win_rate": 0.6045,
    },
    "momentum": {
        "allow_short": True,
        "annual_return": -0.0371,
        "annual_volatility": 0.0103,
        "calmar_ratio": -1.3901,
        "cost_model": "retail",
        "cvar_5pct": -0.001598,
        "daily_returns": [160, -0.023559000000000004, 6.984256499999999e-05, -0.002281, 0.001982],
        "drawdown_days": 72,
        "equity_curve": [161, 15969158.23, 1584042360439.3936, 97576.13, 100252.1],
        "final_equity": 97668.23,
        "initial_capital": 100000.0,
        "max_drawdown": -0.0267,
        "n_bars": 160,
        "n_trades": 66,
        "returns": [160, -0.023558925024465847, 6.98479907188866e-05, -0.002281376770073965, 0.001981645437363153],
        "risk.equity_exhausted": False,
        "risk.max_drawdown": 0.02669243039835878,
        "risk.max_position_share": 0.03957558081451972,
        "sharpe_ratio": -3.6176,
        "sizing_method": "fixed_fractional",
        "strategy": "momentum",
        "tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "total_borrow_cost": 24.78,
        "total_commission": 132.56,
        "total_return": -0.0233,
        "total_slippage": 101.58,
        "total_transaction_costs": 258.92,
        "win_rate": 0.4214,
    },
    "mean_rev_short": {
        "allow_short": True,
        "annual_return": -2.2767,
        "annual_volatility": 0.2181,
        "calmar_ratio": -2.9526,
        "cost_model": "retail",
        "cvar_5pct": -0.038099,
        "daily_returns": [160, -1.4455200000000001, 0.043080104204, -0.047597, 0.025983],
        "drawdown_days": 147,
        "equity_curve": [161, 9083107.24, 608967956617.398, 22892.03, 100000.0],
        "final_equity": 23052.71,
        "initial_capital": 100000.0,
        "max_drawdown": -0.7711,
        "n_bars": 160,
        "n_trades": 83,
        "returns": [160, -1.4455189391771048, 0.04308017172256012, -0.04759745966551946, 0.025982775625685146],
        "risk.equity_exhausted": False,
        "risk.max_drawdown": 0.7710797090191563,
        "risk.max_position_share": 0.6181628670021898,
        "sharpe_ratio": -10.4374,
        "sizing_method": "fixed_fractional",
        "strategy": "mean_reversion",
        "tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "total_borrow_cost": 488.81,
        "total_commission": 1884.98,
        "total_return": -0.7695,
        "total_slippage": 1542.09,
        "total_transaction_costs": 3915.88,
        "win_rate": 0.22,
    },
    "mean_rev_vol_stress": {
        "allow_short": False,
        "annual_return": -0.5914,
        "annual_volatility": 0.0857,
        "calmar_ratio": -1.8777,
        "cost_model": "retail",
        "cvar_5pct": -0.016575,
        "daily_returns": [160, -0.375481, 0.005511656039, -0.02346, 0.015467],
        "drawdown_days": 123,
        "equity_curve": [161, 14059173.439999998, 1245377420452.2512, 68505.8, 100000.0],
        "final_equity": 68505.8,
        "initial_capital": 100000.0,
        "max_drawdown": -0.3149,
        "n_bars": 160,
        "n_trades": 41,
        "returns": [160, -0.37547791578211304, 0.0055116352358283265, -0.023459598065193963, 0.015466751549818787],
        "risk.equity_exhausted": False,
        "risk.max_drawdown": 0.31494200713541753,
        "risk.max_position_share": 0.27050487588410776,
        "sharpe_ratio": -6.9032,
        "sizing_method": "volatility_target",
        "strategy": "mean_reversion",
        "tickers": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "total_borrow_cost": 0.0,
        "total_commission": 1713.57,
        "total_return": -0.3149,
        "total_slippage": 1421.05,
        "total_transaction_costs": 3134.62,
        "win_rate": 0.2966,
    },
}


def digest(result: dict) -> str:
    """The SHA-256 of the result's JSON (all but the returns array) followed
    by the returns' id, which stored evaluations reproduce: exact, so it is
    compared only within one machine."""
    summary = {k: v for k, v in result.items() if k != "returns"}
    text = json.dumps(summary, sort_keys=True) + research_trials.returns_id(result["returns"])
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(result: dict) -> dict:
    """Every scalar a run reports, and the length, sum, sum of squares,
    minimum and maximum of each series it reports."""
    out = {}

    def add(name, value):
        if isinstance(value, dict):
            for key in sorted(value):
                add(f"{name}.{key}", value[key])
        elif isinstance(value, (list, np.ndarray)) and not all(isinstance(v, str) for v in value):
            series = np.asarray(value, dtype=float)
            out[name] = [len(series), float(series.sum()), float((series ** 2).sum()), float(series.min()),
                         float(series.max())]
        else:
            out[name] = value.item() if isinstance(value, np.generic) else value

    for key in sorted(result):
        add(key, result[key])
    return out


def same(actual, expected) -> bool:
    """Integers, strings and flags exactly; floats to a relative 1e-9, far
    finer than any change in what a run trades, and far coarser than the last
    bits in which one run differs between platforms (Linux and macOS computed
    other exact digests than Windows from the same code)."""
    if isinstance(expected, float):
        return isinstance(actual, float) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same(a, e) for a, e in zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def run(prices: dict, config: str, **kw) -> dict:
    return es.run_event_backtest(list(prices), prices, full_returns=True, risk_metrics=True,
                                 **CONFIGS[config], **kw)


def roundtrip(state: dict) -> dict:
    return json.loads(json.dumps(state))


def run_in_sessions(snapshot, config: str, ends) -> tuple[np.ndarray, dict, int]:
    """Run session by session as a shadow deployment would. A session trades
    the bars after the last one's, up to and including ``end``, on
    ``snapshot(end)`` cut at ``end``, from the last session's stored book
    restated in that snapshot's units. Returns every bar's return, the last
    book and the number of fills."""
    returns, state, fills, start = [], None, 0, 0
    for end in ends:
        prices = {t: p[:end + 1] for t, p in snapshot(end).items()}
        if state is not None:
            state = es.restate_state(state, {t: float(p[start - 1]) for t, p in prices.items()})
        result = run(prices, config, start_bar=start, start_state=state, end_state=True)
        returns.append(result["returns"])
        fills += result["n_trades"]
        state = roundtrip(result["end_state"])
        start = end + 1
    return np.concatenate(returns), state, fills


# --------------------------------------------------------------------------
# Unchanged without the new arguments
# --------------------------------------------------------------------------

@pytest.mark.parametrize("config", CONFIGS)
def test_without_a_start_or_end_state_the_engine_computes_what_it_always_has(config):
    result = run(panel(), config)
    actual = fingerprint(result)
    differ = {name: (actual.get(name), value) for name, value in GOLDEN[config].items()
              if not same(actual.get(name), value)}
    assert set(actual) == set(GOLDEN[config]) and not differ, differ
    assert "end_state" not in result
    assert digest(run(panel(), config, start_bar=0, start_state=None, end_state=False)) == digest(result)


# --------------------------------------------------------------------------
# Session by session is one run
# --------------------------------------------------------------------------

@pytest.mark.parametrize("config", CONFIGS)
def test_bars_run_one_at_a_time_through_json_give_exactly_one_run(config):
    prices = panel()
    whole = run(prices, config, end_state=True)
    returns, state, fills = run_in_sessions(lambda end: prices, config, range(BARS))
    assert returns.tobytes() == whole["returns"].tobytes()
    assert state == whole["end_state"]
    # Every fill after the first bar came from orders a stored book carried.
    assert fills == whole["n_trades"] > 0


@pytest.mark.parametrize("config", CONFIGS)
def test_sessions_of_several_bars_give_exactly_one_run(config):
    prices = panel()
    whole = run(prices, config, end_state=True)
    ends = [36, 37, 44, 45, 59, 60, 61, 79, 98, 99, 129, BARS - 1]
    returns, state, fills = run_in_sessions(lambda end: prices, config, ends)
    assert returns.tobytes() == whole["returns"].tobytes()
    assert state == whole["end_state"]
    assert fills == whole["n_trades"]


def test_the_end_state_carries_staged_orders_shorts_and_the_momentum_count():
    state = run(panel(), "momentum", end_state=True)["end_state"]
    assert state["strategy"] == {"bar_count": BARS}
    assert state["orders"], "momentum stages its rebalance on the last bar of this panel"
    assert any(q < 0 for _, q in state["positions"])
    assert [t for t, _ in state["closes"]] == TICKERS
    assert state == roundtrip(state)


def test_a_first_session_starts_flat_and_sees_the_bars_before_it():
    prices = panel()
    start = 100
    warm = run(prices, "momentum", start_bar=start, end_state=True)
    assert warm["n_bars"] == len(warm["returns"]) == BARS - start
    assert warm["equity_curve"][0] == 100_000.0
    assert warm["end_state"]["strategy"] == {"bar_count": BARS - start}
    # With the history before it, momentum (lookback 20) ranks at its fifth
    # bar, and the orders fill on the next. Without that history it cannot
    # rank until its twentieth bar.
    cold = run({t: p[start:] for t, p in prices.items()}, "momentum")
    assert int(np.flatnonzero(warm["returns"])[0]) == 5
    assert int(np.flatnonzero(cold["returns"])[0]) == 20


def test_a_compiled_spec_runs_on_from_its_end_state():
    value = {
        "dsl": "qs-strategy-v1",
        "signal": {"template": "momentum", "lookback": 20, "n_long": 1, "n_short": 1},
        "universe": {"family": "EQUITY_EOD", "symbols": ["AAA", "BBB", "CCC"]},
        "sizing": {"method": "fixed_fractional", "fraction_bps": 1_500},
        "cost_model": "retail",
        "allow_short": True,
        "leverage_limit_bps": 15_000,
        "execution": "next_bar_close",
        "risk_limits": {"max_drawdown_bps": 2_000, "max_position_bps": 5_000},
    }
    compiled = ss.compile_spec(ss.parse(value))
    prices = panel()
    whole = compiled.run(prices, 50_000.0, full_returns=True, end_state=True)
    first = compiled.run({t: p[:90] for t, p in prices.items()}, 50_000.0, full_returns=True, end_state=True)
    rest = compiled.run(prices, 50_000.0, full_returns=True, start_bar=90,
                        start_state=roundtrip(first["end_state"]), end_state=True)
    assert np.concatenate([first["returns"], rest["returns"]]).tobytes() == whole["returns"].tobytes()
    assert rest["end_state"] == whole["end_state"]
    assert whole["n_trades"] > 0


# --------------------------------------------------------------------------
# Restating a book in a later snapshot's units
# --------------------------------------------------------------------------

# A 2-for-1 split, a 3-for-1 split and three dividends, all going ex at bar
# EX: the later snapshot's closes before EX are the earlier one's times these.
EX = 90
FACTORS = {"AAA": 0.5, "BBB": 1 / 3, "CCC": 0.98, "DDD": 0.97, "EEE": 1.0, "FFF": 0.995}


@pytest.mark.parametrize("config", CONFIGS)
def test_a_restated_book_goes_on_as_if_the_later_snapshot_had_been_used_all_along(config):
    later = panel()
    earlier = {t: np.concatenate([p[:EX] / FACTORS[t], p[EX:]]) for t, p in later.items()}
    want = run(later, config, end_state=True)
    returns, state, fills = run_in_sessions(lambda end: earlier if end < EX else later, config, range(BARS))
    # A change of units is not a change of value, so the two agree but for
    # floating-point rounding.
    np.testing.assert_allclose(returns, want["returns"], rtol=1e-9, atol=1e-12)
    assert state["equity"] == pytest.approx(want["end_state"]["equity"], rel=1e-9)
    assert fills == want["n_trades"] > 0


def test_a_start_state_in_other_units_is_refused():
    later = panel()
    earlier = {t: np.concatenate([p[:EX] / FACTORS[t], p[EX:]]) for t, p in later.items()}
    state = run({t: p[:EX] for t, p in earlier.items()}, "momentum", end_state=True)["end_state"]
    with pytest.raises(ValueError, match=r"closes are not these prices at bar 89 \(AAA, BBB, CCC, DDD, FFF\)"):
        run(later, "momentum", start_bar=EX, start_state=state)


def book(**changes) -> dict:
    state = {
        "version": 1,
        "cash": 40_000.0,
        "equity": 101_000.0,
        "positions": [["AAA", 10.0], ["BBB", -5.0], ["CCC", 0.0]],
        "avg_costs": [["AAA", 95.0], ["BBB", 99.0]],
        "orders": [["AAA", -4.0], ["BBB", 5.0], ["AAA", 1.0]],
        "strategy": {"bar_count": 7},
        "costs": {"commission": 12.0, "slippage": 3.5, "borrow": 0.25},
        "closes": [["AAA", 100.0], ["BBB", 98.0], ["CCC", 50.0]],
    }
    state.update(changes)
    return state


def test_restating_keeps_every_holding_value_and_all_the_money():
    state = book()
    before = copy.deepcopy(state)
    new = es.restate_state(state, {"AAA": 50.0, "BBB": 49.0, "CCC": 50.0})
    assert state == before
    # AAA and BBB split 2-for-1: twice the shares at half the cost basis.
    assert new["positions"] == [["AAA", 20.0], ["BBB", -10.0], ["CCC", 0.0]]
    assert new["avg_costs"] == [["AAA", 47.5], ["BBB", 49.5]]
    assert new["orders"] == [["AAA", -8.0], ["BBB", 10.0], ["AAA", 2.0]]
    assert new["closes"] == [["AAA", 50.0], ["BBB", 49.0], ["CCC", 50.0]]
    for key in ("version", "cash", "equity", "strategy", "costs"):
        assert new[key] == state[key]
    dividend = es.restate_state(state, {"AAA": 98.0, "BBB": 98.0, "CCC": 50.0})
    held, cost = dividend["positions"][0][1], dividend["avg_costs"][0][1]
    assert held * 98.0 == pytest.approx(10.0 * 100.0)
    assert cost / 98.0 == pytest.approx(95.0 / 100.0)


def test_restating_in_the_same_units_changes_nothing():
    state = book()
    assert es.restate_state(state, {"AAA": 100.0, "BBB": 98.0, "CCC": 50.0}) == state


@pytest.mark.parametrize("closes,message", [
    ({"AAA": 50.0, "BBB": 49.0}, "one close for each of the state's symbols"),
    ({"AAA": 50.0, "BBB": 49.0, "CCC": 50.0, "DDD": 1.0}, "one close for each of the state's symbols"),
    ({"AAA": 0.0, "BBB": 49.0, "CCC": 50.0}, "closes must be positive"),
    ({"AAA": float("nan"), "BBB": 49.0, "CCC": 50.0}, "the close of AAA must be a finite number"),
    ({"AAA": True, "BBB": 49.0, "CCC": 50.0}, "the close of AAA must be a finite number"),
])
def test_restating_refuses_closes_that_do_not_fit(closes, message):
    with pytest.raises(ValueError, match=message):
        es.restate_state(book(), closes)


# --------------------------------------------------------------------------
# What a start state may not be
# --------------------------------------------------------------------------

def _from_bar_100(config: str = "momentum", **changes):
    """A run from bar 100 on ``book`` with closes that fit the panel."""
    prices = panel()
    state = book(closes=[[t, float(prices[t][99])] for t in TICKERS])
    state.update(changes)
    return run(prices, config, start_bar=100, start_state=state)


def test_a_book_with_this_runs_closes_starts_where_it_says():
    result = _from_bar_100()
    assert result["n_bars"] == BARS - 100
    assert result["n_trades"] > 0


def test_the_end_state_keeps_the_engines_order_of_symbols():
    # The engine sums over its positions in the order it first filled them.
    prices = panel()
    state = book(positions=[["CCC", 0.0], ["BBB", -5.0], ["AAA", 10.0]],
                 closes=[[t, float(prices[t][99])] for t in TICKERS])
    end = run(prices, "momentum", start_bar=100, start_state=state, end_state=True)["end_state"]
    assert [t for t, _ in end["positions"]][:3] == ["CCC", "BBB", "AAA"]


@pytest.mark.parametrize("changes,message", [
    ({"version": 2}, "version 2 is not 1"),
    ({"version": True}, "version True is not 1"),
    ({"cash": float("nan")}, "cash must be a finite number"),
    ({"equity": "101000"}, "equity must be a finite number"),
    ({"positions": [["ZZZ", 1.0]]}, "pairs of the run's symbols"),
    ({"positions": [["AAA", 1.0], ["AAA", 2.0]]}, "positions names a symbol twice"),
    ({"positions": {"AAA": 1.0}}, "must be a list of"),
    ({"orders": [["AAA", float("inf")]]}, "orders of AAA must be a finite number"),
    ({"avg_costs": [["AAA"]]}, "pairs of the run's symbols"),
    ({"costs": {"commission": 1.0, "slippage": 1.0}}, "costs are exactly"),
    ({"closes": [["AAA", 1.0]]}, "closes name every symbol of the run"),
    ({"strategy": {"bar_count": -1}}, "a non-negative integer"),
    ({"strategy": {"bar_count": True}}, "a non-negative integer"),
    ({"strategy": {"bar_count": 3, "extra": 1}}, "a non-negative integer"),
    ({"strategy": []}, "a non-negative integer"),
])
def test_what_a_start_state_may_not_be(changes, message):
    with pytest.raises(ValueError, match=message):
        _from_bar_100(**changes)


def test_a_strategy_without_state_refuses_one():
    with pytest.raises(ValueError, match="MACrossoverStrategy carries no state between bars"):
        _from_bar_100("ma_long_only")
    assert _from_bar_100("ma_long_only", strategy={})["n_bars"] == BARS - 100


def test_a_start_state_must_have_exactly_its_keys():
    state = book()
    del state["costs"]
    with pytest.raises(ValueError, match="exactly the keys"):
        run(panel(), "momentum", start_bar=100, start_state=state)
    with pytest.raises(ValueError, match="exactly the keys"):
        run(panel(), "momentum", start_bar=100, start_state={**book(), "extra": 1})


@pytest.mark.parametrize("start_bar,state,message", [
    (0, book(), "start_bar is at least 1"),
    (BARS, None, "start_bar must be the index of a bar"),
    (-1, None, "start_bar must be the index of a bar"),
    (True, None, "start_bar must be the index of a bar"),
    (1.0, None, "start_bar must be the index of a bar"),
])
def test_start_bar_names_a_bar_and_a_state_follows_one(start_bar, state, message):
    with pytest.raises(ValueError, match=message):
        run(panel(), "momentum", start_bar=start_bar, start_state=state)
