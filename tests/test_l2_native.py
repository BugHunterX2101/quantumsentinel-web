# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The L2 replay in the Rust core (rust/qs_core, backend/services/l2_native.py)
leaves exactly what the Python reference leaves, and the reference runs
whenever that is not certain.

Without the built module these tests are skipped, except where
QS_L2_NATIVE=require says that it must be there, as it is in CI."""
import dataclasses
import enum
import json
import random
import re
import types

import pytest

from backend import worker
from backend.services import experiment_registry, l2_event_replay, l2_native
from backend.services import market_microstructure as mm
from backend.services.l2_event_replay import (L2EventStream, ObiMomentum, ReplayConfig, obi_momentum_strategy,
                                              replay_session)
from backend.services.order_book import OrderType
from backend.services.paper_exchange import PaperExchange

BUILT = l2_native.module()[0] is not None
needs_core = pytest.mark.skipif(not BUILT and l2_native.mode() != "require", reason="the native L2 core is not built")
BUY, SELL = mm.TradeSide.BUY, mm.TradeSide.SELL


def bars(rng, count, tick=0.01):
    price, stamp, out = rng.choice([100.0, 37.25, 2500.0]), 1_700_000_000, []
    for _ in range(count):
        close = price * (1 + rng.gauss(0, rng.choice([0.0005, 0.002, 0.01])))
        out.append({"open": price, "high": max(price, close) * 1.001, "low": min(price, close) * 0.999,
                    "close": close, "volume": rng.choice([100000, 5000, 250.0]), "timestamp": stamp})
        stamp, price = stamp + rng.choice([60, 3600, 86400]), close
    return out


class Rendering:
    """An object graph as plain data: exact types, the bits of every float,
    the order of dicts, and which objects are one and the same. The ids the
    exchange makes up are numbered in the order they appear."""

    def __init__(self, known):
        self.known, self.ids, self.seen, self.kept = known, {}, {}, []

    def of(self, x):
        kind = type(x)
        if x is None or kind in (bool, int):
            return kind.__name__, x
        if kind is float:
            return "float", x.hex()
        if kind is str:
            made_up = x not in self.known and re.fullmatch("[0-9a-f]{16}", x)
            return ("id", self.ids.setdefault(x, len(self.ids))) if made_up else ("str", x)
        if isinstance(x, enum.Enum):
            return kind.__qualname__, x.name
        if kind is tuple:
            return "tuple", [self.of(v) for v in x]
        if id(x) in self.seen:
            return "same as", self.seen[id(x)]
        self.seen[id(x)] = len(self.seen)
        self.kept.append(x)              # or its id could be used again
        if kind is list:
            return "list", [self.of(v) for v in x]
        if kind is dict:
            return "dict", [(self.of(k), self.of(v)) for k, v in x.items()]
        slots = [s for c in kind.__mro__ for s in c.__dict__.get("__slots__", ()) if hasattr(x, s)]
        state = [(s, getattr(x, s)) for s in slots] + list(getattr(x, "__dict__", {}).items())
        assert state, f"nothing to compare in a {kind}"
        return kind.__qualname__, [(name, self.of(v)) for name, v in state]


def setup(seed):
    """A replay's inputs, and a function that makes its exchange."""
    rng = random.Random(seed)
    tick = rng.choice([0.01, 0.01, 0.05, 0.25, 0.001])
    events = mm.generate_synthetic_l2(bars(rng, rng.randint(3, 12)), levels=rng.choice([3, 5, 10]),
                                      events_per_bar=rng.choice([50, 200]), seed=seed, tick_size=tick)
    passive = rng.random() < 0.6
    config = ReplayConfig(snapshot_interval=rng.choice([1, 2, 10]), warmup_events=rng.choice([0, 1, 50]),
                          snapshot_levels=rng.choice([0, 1, 5]), order_quantity=rng.choice([100.0, 10, 2.5, 7]),
                          order_style="passive" if passive else "aggressive", tick_size=tick,
                          cancel_after_events=rng.choice([None, 0, 5, 50]) if passive else None)
    strategy = rng.choice([ObiMomentum(0.05), ObiMomentum(0.2), obi_momentum_strategy, None])
    latency, cash = rng.choice([0, 0.0, 5.0, 50.0]), rng.choice([1000.0, 100000, 1e6])
    exchange = (lambda: None) if seed % 6 == 5 else (
        lambda: PaperExchange(symbol="S", tick_size=tick, latency_ms=latency, initial_cash=cash))
    return events, strategy, config, exchange


def run(monkeypatch, mode, events, strategy, config, exchange):
    monkeypatch.setenv(l2_native.MODE_ENV, mode)
    return replay_session(L2EventStream.from_events(events), strategy, config, exchange), exchange


def rendered(events, *what):
    return Rendering({e.order_id for e in events}).of(what)


def natively():
    return l2_native.STATS["native"]


def test_the_reference_is_the_code_the_core_was_verified_against():
    """An edit to the simulator turns the core off, silently in production.
    So it fails here: port the edit, compare the two again, then set
    REFERENCE_SHA256 to l2_native.reference_hash()."""
    assert l2_native.reference_intact() is None


def test_everything_the_pinned_code_uses_is_pinned_or_left_out_on_purpose():
    """Code reached from the pinned parts could otherwise change unnoticed."""
    def names(code):
        return set(code.co_names).union(*(names(c) for c in code.co_consts if isinstance(c, types.CodeType)))

    def codes(obj):
        for f in (vars(obj).values() if isinstance(obj, type) else (obj,)):
            f = getattr(f, "fget", None) or getattr(f, "__func__", f)
            if isinstance(f, types.FunctionType):
                yield f.__code__
    roots = {(m.__name__, name) for m, picked in l2_native._ROOTS for name in picked}
    todo, reached = [(m, name) for m, picked in l2_native._ROOTS for name in picked], set()
    while todo:
        module, name = todo.pop()
        found = getattr(module, name, None)
        if not isinstance(found, (types.FunctionType, type)) or found.__module__ not in (mm.__name__, l2_event_replay.__name__):
            continue
        home = mm if found.__module__ == mm.__name__ else l2_event_replay
        if (home.__name__, name) in reached:
            continue
        reached.add((home.__name__, name))
        todo += [(home, n) for code in codes(found) for n in names(code)]
    # The stream's constructors make the list of events that both read, and
    # snapshot_to_dict, with what it calls, runs in Python for both.
    assert {name for _module, name in reached - roots} == {
        "L2DataError", "generate_synthetic_l2", "_keep_side_alive", "validate_events", "compute_microprice_deviation"}


@needs_core
def test_a_replay_leaves_the_same_result_and_the_same_exchange(monkeypatch):
    fills = signals = 0
    for seed in range(24):
        events, strategy, config, exchange = setup(seed)
        before = natively()
        python, there = run(monkeypatch, "off", events, strategy, config, exchange())
        assert natively() == before
        native, here = run(monkeypatch, "require", events, strategy, config, exchange())
        assert natively() == before + 1, f"seed {seed} did not run natively: {l2_native.STATS}"
        assert rendered(events, python, there) == rendered(events, native, here), f"seed {seed}"
        signals += python.strategy_signals
        if there is None:
            continue
        fills += len(there.fill_history)
        # And the two go on alike: more orders and events, then every report.
        last, mid, tick = events[-1].timestamp, there.book.mid_price or 100.0, config.tick_size
        for ex in (there, here):
            ex.submit_order(BUY, 2, OrderType.LIMIT, limit_price=round(round(mid / tick) * tick, 10))
            ex.submit_order(BUY, 1.0, OrderType.MARKET)
            for n, (side, kind) in enumerate([(SELL, "TRADE"), (BUY, "ADD"), (BUY, "TRADE"), (SELL, "CANCEL")]):
                ex.on_market_event(mm.BookEvent(timestamp=last + 0.5 * (n + 1), event_type=mm.BookEventType[kind],
                                                side=side, price=round(round(mid / tick) * tick, 10), size=5.0))
        assert rendered(events, there, there.portfolio_summary(), there.execution_report(), there.order_summary()) == \
            rendered(events, here, here.portfolio_summary(), here.execution_report(), here.order_summary()), f"seed {seed}"
    assert fills > 50 and signals > 1000          # or the comparison would show little


@needs_core
@pytest.mark.parametrize("style,cancel_after", [("aggressive", None), ("passive", None), ("passive", 5)])
def test_an_experiment_has_the_same_result_and_hashes(monkeypatch, style, cancel_after):
    data = bars(random.Random(3), 30)
    parameters = {"obi_threshold": 0.05, "order_style": style, "cancel_after_events": cancel_after}
    monkeypatch.setenv(l2_native.MODE_ENV, "off")
    python = experiment_registry.run_strategy("obi_momentum", data, parameters, 7)
    before = natively()
    monkeypatch.setenv(l2_native.MODE_ENV, "require")
    assert json.dumps(experiment_registry.run_strategy("obi_momentum", data, parameters, 7)) == json.dumps(python)
    assert natively() == before + 1


class Fallbacks:
    """One replay, natively refused for ``reason``, that must equal the reference's."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.events, _s, self.config, self.exchange = setup(1)

    def check(self, reason, strategy=ObiMomentum(0.05), exchange=None, events=None):
        exchange, events = exchange or self.exchange, events or self.events
        python = run(self.monkeypatch, "off", events, strategy, self.config, exchange())
        before, native = l2_native.STATS[reason], natively()
        mine = run(self.monkeypatch, "auto", events, strategy, self.config, exchange())
        assert (l2_native.STATS[reason], natively()) == (before + 1, native), l2_native.STATS
        assert rendered(events, *mine) == rendered(events, *python)


@pytest.fixture
def fallback(monkeypatch):
    return Fallbacks(monkeypatch)


def test_without_the_module_python_runs_unless_it_is_required(fallback, monkeypatch):
    monkeypatch.setattr(l2_native, "_loaded", {"mod": None, "why": "not built"})
    fallback.check("fallback:unavailable")
    with pytest.raises(RuntimeError, match="not built"):
        run(monkeypatch, "require", fallback.events, None, fallback.config, None)


def test_a_module_of_another_abi_is_not_used(monkeypatch):
    monkeypatch.setattr(l2_native.importlib, "import_module", lambda name: types.SimpleNamespace(ABI=l2_native.ABI + 1))
    assert l2_native._load() == (None, f"ABI {l2_native.ABI + 1}, expected {l2_native.ABI}")


@needs_core
def test_an_edited_reference_turns_the_core_off(fallback, monkeypatch):
    monkeypatch.setattr(l2_native, "REFERENCE_SHA256", "0" * 64)
    l2_native._edited.cache_clear()
    try:
        fallback.check("fallback:reference")
        with pytest.raises(RuntimeError, match="differs from the code the port was verified against"):
            run(monkeypatch, "require", fallback.events, None, fallback.config, None)
    finally:
        l2_native._edited.cache_clear()


@needs_core
@pytest.mark.parametrize("where,name", [(mm, "compute_order_book_imbalance"), (PaperExchange, "on_market_event")])
def test_a_replaced_function_turns_the_core_off(fallback, monkeypatch, where, name):
    real, calls = getattr(where, name), []

    def replacement(*args, **kwargs):
        calls.append(name)
        return real(*args, **kwargs)
    monkeypatch.setattr(where, name, replacement)
    fallback.check("fallback:reference")
    assert calls


@needs_core
def test_an_error_in_the_core_changes_nothing_and_python_runs(fallback, monkeypatch):
    core = l2_native.module()[0]

    def fail(*args):
        raise core.CorePanic("planted")
    monkeypatch.setattr(l2_native, "_loaded", {"mod": types.SimpleNamespace(replay=fail, CorePanic=core.CorePanic), "why": None})
    fallback.check("panic")
    with pytest.raises(core.CorePanic, match="planted"):
        run(monkeypatch, "require", fallback.events, None, fallback.config, None)


@needs_core
def test_nor_does_an_error_while_its_state_is_rebuilt(fallback, monkeypatch):
    def fail(exchange, state):
        raise KeyError("planted")
    monkeypatch.setattr(l2_native, "_exchange_commit", fail)
    fallback.check("panic")


@needs_core
def test_a_run_the_core_does_not_reproduce_stays_in_python(fallback):
    def used():
        exchange = fallback.exchange()
        exchange.submit_order(BUY, 1.0, OrderType.MARKET)
        return exchange
    fallback.check("fallback:exchange used", exchange=used)
    fallback.check("fallback:strategy", strategy=lambda snapshot, trades: obi_momentum_strategy(snapshot, trades))
    whole = list(fallback.events)
    whole[-1] = dataclasses.replace(whole[-1], size=1 << 60)        # an int a float cannot hold exactly
    fallback.check("fallback:event types", events=whole)


@pytest.mark.parametrize("mode", ["off", "require"])
def test_a_research_job_runs_in_the_mode_its_worker_was_given(monkeypatch, mode):
    monkeypatch.setenv(l2_native.MODE_ENV, mode)
    process = worker.JobProcess()
    try:
        status, result, _, _ = process.run("research_job_helpers:l2_mode_task", {}, 120, lambda: None)
    finally:
        process.stop()
    assert (status, result) == ("ok", {"mode": mode})
