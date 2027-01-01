# Additional terms under AGPL-3.0 section 7: see NOTICE
"""A shadow session's close from Yahoo's quote API when the history API has
none yet (R7-3c-3): live_quotes.session_quote, shadow_runs' fallback, its
provenance and the next session's record of the close it replaces.

The sessions run end to end as in test_shadow_runs, on its synthetic
equities (NYSE: in March 2024 a session opens at 13:30 UTC and closes at
20:00 UTC). The deployment is started on the whole market; each test then
serves the market as Yahoo's history API would at some moment, with BBB's
close of a day not published (its row there, with no close, as Yahoo serves
LSE and XETRA stocks the morning after), and fakes the quote API's answer
(conftest blocks the network).
"""
import copy
import datetime as dt
import types

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from backend import models
from backend.services import live_quotes, market_data, research_tasks, shadow_runs, strategy_spec
from backend.services.live_quotes import SessionQuote
from backend.services.research_tasks import TaskError
from market_helpers import fake_market
from test_shadow_runs import deployed, orders, quotes, refused, run, sessions  # noqa: F401
from test_strategy_approvals import client  # noqa: F401
from test_trial_evaluations import SYMBOLS, Session, db, make_user, market  # noqa: F401

UTC = dt.timezone.utc
# The quote API's reader itself: the autouse ``quotes`` fixture replaces it for the sessions.
session_quote = live_quotes.session_quote
NEW_YORK = "America/New_York"
DAYS = pd.bdate_range("2023-01-02", "2024-03-29")


def at(day: str, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(hour, minute), UTC)


def prices() -> pd.DataFrame:
    """The synthetic market of test_trial_evaluations.market, as it draws it."""
    rng = np.random.default_rng(23)
    data = {}
    for i, t in enumerate(SYMBOLS):
        data[("Close", t)] = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(DAYS))))
        data[("Volume", t)] = 1e6 + i
    return pd.DataFrame(data, index=DAYS)


def close_of(symbol: str, day: str) -> float:
    return float(prices().loc[pd.Timestamp(day), ("Close", symbol)])


def serve(monkeypatch, tmp_path, until: str, now: dt.datetime, unpublished: dict[str, str] | None = None,
          rowless: dict[str, str] | None = None):
    """Serve the market to ``until`` as the history API does at ``now``,
    with the close of each {day: symbol} of ``unpublished`` not published,
    and no row at all for each {day: symbol} of ``rowless``; the fake fetch."""
    frame = prices()
    frame = frame[frame.index <= pd.Timestamp(until)].copy()
    for day, symbol in (unpublished or {}).items():
        frame.loc[pd.Timestamp(day), ("Close", symbol)] = np.nan
    fake = fake_market(monkeypatch, tmp_path, frame, now=now)
    for day, symbol in (rowless or {}).items():
        history = fake.frames[symbol]
        fake.frames[symbol] = history[history.index.date != dt.date.fromisoformat(day)]
    return fake


def quoting(monkeypatch, answers: dict[str, SessionQuote | None]) -> list[str]:
    """Fake the quote API: ``answers`` per symbol (None for any other).
    Returns the symbols it is asked for."""
    asked = []

    def session_quote(asset):
        asked.append(asset)
        return answers.get(asset)

    monkeypatch.setattr(live_quotes, "session_quote", session_quote)
    return asked


def quote(previous_close: float, day: str, traded: dt.datetime | None = None, timezone: str = NEW_YORK,
          opens: dt.datetime | None = None) -> SessionQuote:
    """The quote API's answer in the session of ``day`` (opening at 13:30
    UTC, or ``opens``), last traded at ``traded`` (default 18:55 UTC)."""
    start = opens or at(day, 13, 30)
    return SessionQuote(previous_close, (traded or at(day, 18, 55)).timestamp(), start.timestamp(),
                        at(day, 20).timestamp(), timezone)


def held(db, user) -> dict[str, str]:
    db.rollback()
    return dict(db.execute(
        select(models.DatasetVersion.dataset_id, models.DatasetVersion.provider)
        .join(models.UserDataset, models.UserDataset.dataset_id == models.DatasetVersion.dataset_id)
        .where(models.UserDataset.user_id == user.id)).all())


def entry(view, symbol):
    return next(e for e in view["result"]["provenance"]["symbols"] if e["symbol"] == symbol)


# The session of 2024-03-26 (a Tuesday) fills at the close of the 27th, 20:00 UTC: its deadline.
BEFORE, T, FILL = "2024-03-25", "2024-03-26", "2024-03-27"


def provisional_session(client, db, monkeypatch, tmp_path, previous_close: float):
    """A deployment whose session of T took BBB's close from the quote API
    (``previous_close``): (user, deployment, the session's view)."""
    user, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19), unpublished={T: "BBB"})
    quoting(monkeypatch, {"BBB": quote(previous_close, FILL)})
    view = run(db, deployment["id"], T)
    assert view["status"] == "succeeded", view
    return user, deployment, view


# --------------------------------------------------------------------------
# The quote API
# --------------------------------------------------------------------------

class _Ticker:
    def __init__(self, meta, error=None):
        self.history_metadata = meta
        self.error = error

    def history(self, **kwargs):
        if self.error is not None:
            raise self.error
        return pd.DataFrame()


# HSBA.L at 08:21 London on 2026-12-18, as a chart response could give it: the
# previous close arrives as float32 widened to float64.
CHART = {"previousClose": 1154.5999755859375, "regularMarketTime": 1797582060,
         "currentTradingPeriod": {"regular": {"start": 1797580800, "end": 1797611400}},
         "exchangeTimezoneName": "Europe/London", "regularMarketPrice": 1180.2}


def test_a_session_quote_comes_whole_from_one_chart_response(monkeypatch):
    tickers = []
    monkeypatch.setattr(live_quotes.yf, "Ticker", lambda asset: tickers.append(asset) or _Ticker(CHART))
    assert session_quote("HSBA.L") == SessionQuote(1154.6, 1797582060.0, 1797580800.0, 1797611400.0,
                                                               "Europe/London")
    assert tickers == ["HSBA.L"]


@pytest.mark.parametrize("meta", [
    {**CHART, "previousClose": None},
    {**CHART, "previousClose": -1.0},
    {**CHART, "regularMarketTime": None},
    {**CHART, "regularMarketTime": True},
    {**CHART, "currentTradingPeriod": {}},
    {**CHART, "currentTradingPeriod": {"regular": {"start": 1797580800}}},
    {**CHART, "exchangeTimezoneName": ""},
    {},
], ids=["no-close", "negative-close", "no-trade-time", "time-not-a-number", "no-period", "no-period-end",
        "no-timezone", "nothing"])
def test_a_chart_response_missing_a_field_gives_no_session_quote(monkeypatch, meta):
    monkeypatch.setattr(live_quotes.yf, "Ticker", lambda asset: _Ticker(meta))
    assert session_quote("HSBA.L") is None


def test_a_failed_chart_request_gives_no_session_quote(monkeypatch):
    monkeypatch.setattr(live_quotes.yf, "Ticker", lambda asset: _Ticker(CHART, error=ConnectionError("down")))
    assert session_quote("HSBA.L") is None


# --------------------------------------------------------------------------
# Which quote gives the close of a session
# --------------------------------------------------------------------------

LONDON = "Europe/London"
OPEN = dt.datetime(2026, 12, 18, 8, 0, tzinfo=UTC)  # LSE's session of 2026-12-18 opens


def london(previous_close=1154.6, traded=OPEN + dt.timedelta(minutes=21), opens=OPEN, timezone=LONDON):
    return SessionQuote(previous_close, traded.timestamp(), opens.timestamp(),
                        (opens + dt.timedelta(hours=8, minutes=30)).timestamp(), timezone)


@pytest.mark.parametrize("answer,now,reason", [
    # Measured at 07:55 London: the period is already the 18th, the previous
    # close still the 16th's, the last trade the 17th's close.
    (london(1154.6, traded=OPEN - dt.timedelta(hours=15, minutes=15)), OPEN - dt.timedelta(minutes=5),
     "the session of 2026-12-18 has not opened"),
    # AZN.L, measured the same morning: a trade at 07:23, before the open.
    (london(13666.0, traded=OPEN - dt.timedelta(minutes=37)), OPEN + dt.timedelta(minutes=1),
     "it has no trade from the session of 2026-12-18 yet"),
    # A quote already in the session after: its previous close is the 18th's.
    (london(opens=OPEN + dt.timedelta(days=3), traded=OPEN + dt.timedelta(days=3, minutes=5)),
     OPEN + dt.timedelta(days=3, minutes=10), "its trading period is the session of 2026-12-21, not of 2026-12-18"),
    (london(timezone="America/New_York"), OPEN + dt.timedelta(hours=1), "the quote is of a market in America/New_York"),
    (None, OPEN + dt.timedelta(hours=1), "the quote API gave no previous close"),
], ids=["before-the-open", "a-pre-open-trade", "a-later-session", "another-market", "no-quote"])
def test_a_quote_gives_no_close_of_the_session_before_until_the_next_one_has_opened_and_traded(answer, now, reason):
    assert reason in shadow_runs._quote_unusable(answer, dt.date(2026, 12, 18), LONDON, now)


def test_a_quote_traded_in_the_open_next_session_gives_the_close_of_the_one_before():
    assert shadow_runs._quote_unusable(london(), dt.date(2026, 12, 18), LONDON,
                                       OPEN + dt.timedelta(minutes=25)) is None


# --------------------------------------------------------------------------
# A session's close from the quote API
# --------------------------------------------------------------------------

# Measured 2026-12-18: before London opened, Yahoo's history had a row for
# the 17th with no close; after, no row for the 17th at all.
@pytest.mark.parametrize("gap", ["unpublished", "rowless"], ids=["a-row-with-no-close", "no-row"])
def test_a_close_the_history_api_has_not_published_comes_from_the_quote_api_near_the_deadline(
        client, db, market, monkeypatch, tmp_path, gap):
    """BBB's close of T is not published at 19:00 UTC on FILL, within the
    lead before the deadline: the session runs on the quote's previous
    close, stored as a dataset of its own and named in the provenance."""
    user, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19), **{gap: {T: "BBB"}})
    previous_close = float(np.float32(close_of("BBB", T)))
    asked = quoting(monkeypatch, {"BBB": quote(previous_close, FILL)})
    view = run(db, deployment["id"], T)

    assert view["status"] == "succeeded", view
    result = view["result"]
    assert asked == ["BBB"]  # the quote API is asked for the late close only
    assert result["as_of"] == T
    bbb = entry(view, "BBB")
    assert (bbb["status"], bbb["close"], bbb["checks"]) == ("provisional", previous_close, [])
    assert bbb["fallback"] == {"source": "yahoo_quote", "dataset_id": bbb["fallback"]["dataset_id"],
                               "quote_time": "2024-03-27T18:55:00+00:00",
                               "period_start": "2024-03-27T13:30:00+00:00",
                               "anchor": {"as_of": BEFORE, "close": close_of("BBB", BEFORE)}}
    # The other closes are the history API's, with no fallback.
    assert [(e["symbol"], e["status"], e["fallback"]) for e in result["provenance"]["symbols"] if e is not bbb] == [
        ("AAA", "single_source", None), ("CCC", "single_source", None)]
    assert result["labels"] == ["provisional_close", "single_source"]
    # Stored and registered for the owner as the quote API's, not as a dataset the prices were read from.
    assert held(db, user)[bbb["fallback"]["dataset_id"]] == "yahoo_quote"
    assert bbb["fallback"]["dataset_id"] not in result["market_data"]["datasets"]
    assert all(o["reference_close"] == previous_close for o in result["orders"] if o["symbol"] == "BBB")
    [row] = sessions(db)
    assert (row.as_of.isoformat(), row.labels, row.provenance) == (T, result["labels"], result["provenance"])


def test_before_the_lead_the_session_waits_for_the_history_api(client, db, market, monkeypatch, tmp_path):
    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 17, 59), unpublished={T: "BBB"})
    asked = quoting(monkeypatch, {"BBB": quote(close_of("BBB", T), FILL)})
    refused(run(db, deployment["id"], T), 409, f"The prices of {T} are not all published yet (BBB); a close from "
                                               "the quote API is taken from 2024-03-27T18:00:00+00:00")
    assert asked == [] and sessions(db) == []


@pytest.mark.parametrize("answer,reason", [
    (None, "the quote API gave no previous close"),
    (quote(100.0, FILL, traded=at(T, 20)), f"it has no trade from the session of {FILL} yet"),
    (quote(100.0, "2024-03-28"), f"its trading period is the session of 2024-03-28, not of {FILL}"),
    (quote(100.0, FILL, opens=at(FILL, 19, 30)), f"the session of {FILL} has not opened"),
    (quote(100.0, FILL, timezone="Europe/London"), "the quote is of a market in Europe/London"),
], ids=["no-quote", "no-trade-since-the-open", "a-later-session", "not-open", "another-market"])
def test_a_quote_that_does_not_give_the_close_holds_the_session_back(
        client, db, market, monkeypatch, tmp_path, answer, reason):
    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19), unpublished={T: "BBB"})
    quoting(monkeypatch, {"BBB": answer})
    refused(run(db, deployment["id"], T), 409,
            f"The prices of {T} are not all published yet, and the quote API gives no close of it for BBB: {reason}")
    assert sessions(db) == []


def test_a_symbol_whose_history_stops_before_the_session_before_gets_no_close_from_the_quote_api(
        client, db, market, monkeypatch, tmp_path):
    """BBB's history lacks 2024-03-25 as well: one close from the quote API
    would hide the gap, so the session waits."""
    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19), unpublished={T: "BBB", "2024-03-25": "BBB"})
    asked = quoting(monkeypatch, {"BBB": quote(close_of("BBB", T), FILL)})
    refused(run(db, deployment["id"], T), 409,
            "the quote API gives no close of it for BBB: its history does not reach 2024-03-25, the session before")
    assert asked == [] and sessions(db) == []


# --------------------------------------------------------------------------
# The next session replaces it
# --------------------------------------------------------------------------

def test_the_next_session_records_the_history_apis_close_that_replaces_a_provisional_one(
        client, db, market, monkeypatch, tmp_path):
    previous_close = float(np.float32(close_of("BBB", T)))
    _, deployment, first = provisional_session(client, db, monkeypatch, tmp_path, previous_close)
    # Overnight the history API publishes it.
    serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12))
    asked = quoting(monkeypatch, {})
    view = run(db, deployment["id"], FILL)

    assert view["status"] == "succeeded", view
    result = view["result"]
    assert asked == [] and result["previous_as_of"] == T
    history = close_of("BBB", T)
    [replaced] = result["provenance"]["replaced"]
    assert replaced == {"symbol": "BBB", "as_of": T, "provisional": previous_close,
                        "dataset_id": replaced["dataset_id"], "close": history,
                        "diff_bp": shadow_runs._diff_bp(history, previous_close)}
    assert replaced["dataset_id"] in result["market_data"]["datasets"] and replaced["diff_bp"] < 1e-3
    # Its own closes are all the history API's; a replacement is recorded, not labelled.
    assert {e["status"] for e in result["provenance"]["symbols"]} == {"single_source"}
    assert result["labels"] == ["single_source"]
    assert [(row.as_of.isoformat(), row.provenance["replaced"]) for row in sessions(db)] == [
        (T, []), (FILL, [replaced])]


def test_a_provisional_close_the_history_api_puts_past_the_tolerance_labels_the_session_that_replaces_it(
        client, db, market, monkeypatch, tmp_path):
    previous_close = close_of("BBB", T) * 1.02
    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, previous_close)
    serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12))
    view = run(db, deployment["id"], FILL)
    assert view["status"] == "succeeded", view
    [replaced] = view["result"]["provenance"]["replaced"]
    assert replaced["diff_bp"] == pytest.approx(10_000 * (1 - 1 / 1.02))
    assert view["result"]["labels"] == ["provisional_revised", "single_source"]


# --------------------------------------------------------------------------
# A close the history API never publishes is carried forward
# --------------------------------------------------------------------------

# The session after FILL (the 29th is Good Friday: it fills on 1 April).
NEXT = "2024-03-28"


def carried_session(client, db, monkeypatch, tmp_path, previous_close: float):
    """A deployment whose session of T took BBB's close from the quote API,
    and whose session of FILL carried it, the history API having left T out
    for good (no row, as Yahoo serves VOD.L's 2026-07-30): (deployment, the
    session of T's BBB entry, the session of FILL's view, the start state
    its engine run was given)."""
    _, deployment, first = provisional_session(client, db, monkeypatch, tmp_path, previous_close)
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB"})
    starts = engine_starts(monkeypatch)
    view = run(db, deployment["id"], FILL)
    assert view["status"] == "succeeded", view
    return deployment, entry(first, "BBB"), view, starts[-1]


def test_the_history_api_gets_the_first_chance_to_publish_a_provisional_close(
        client, db, market, monkeypatch, tmp_path):
    """Until FALLBACK_LEAD ahead of its deadline, the next session waits for
    the history API's close, as the fallback does."""
    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 12), rowless={T: "BBB"})
    refused(run(db, deployment["id"], FILL), 409,
            f"The prices of {T}, the deployment's last session, are not all in today's data: the history API has "
            f"not published the close of BBB, which came from the quote API; it is carried forward from "
            f"{at(NEXT, 18).isoformat()}")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


def test_a_provisional_close_the_history_api_never_publishes_is_carried_into_the_next_session(
        client, db, market, monkeypatch, tmp_path):
    """The next session splices the quote API's close into its prices, read
    back from its dataset, so the book continues on the close it was marked
    at and the strategy sees what the earlier session acted on; it says so
    and is labelled, and the gap in the history still labels it."""
    previous_close = float(np.float32(close_of("BBB", T)))
    deployment, taken, view, start = carried_session(client, db, monkeypatch, tmp_path, previous_close)

    result = view["result"]
    [carried] = result["provenance"]["carried"]
    assert carried == {"symbol": "BBB", "as_of": T, "provisional": previous_close,
                       "dataset_id": taken["fallback"]["dataset_id"], "anchor": taken["fallback"]["anchor"],
                       "close": pytest.approx(previous_close, rel=1e-15)}
    assert result["provenance"]["replaced"] == [] and result["previous_as_of"] == T
    assert result["labels"] == ["bar_gaps", "provisional_carried", "single_source"]
    # The book continues at the close it was marked at: no holding is rescaled.
    [recorded_t, recorded_fill] = sessions(db)
    assert _book(start)["closes"]["BBB"] == pytest.approx(previous_close, rel=1e-15)
    assert _book(start)["positions"] == pytest.approx(_book(recorded_t.end_state)["positions"], rel=1e-15)
    assert recorded_fill.provenance["carried"] == [carried]
    assert recorded_fill.labels == result["labels"]


def test_a_carried_close_is_carried_again_at_once_while_the_history_api_lacks_it(
        client, db, market, monkeypatch, tmp_path):
    deployment, _, fill, _ = carried_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    # 08:00 in New York on Good Friday, days before NEXT's deadline (1 April): no wait, the
    # history API has had its chance.
    serve(monkeypatch, tmp_path, NEXT, at("2024-03-29", 12), rowless={T: "BBB"})
    view = run(db, deployment["id"], NEXT)

    assert view["status"] == "succeeded", view["error"]
    result = view["result"]
    assert result["provenance"]["carried"] == fill["result"]["provenance"]["carried"]
    assert result["provenance"]["replaced"] == []
    assert {"bar_gaps", "provisional_carried"} <= set(result["labels"])
    assert [s.as_of.isoformat() for s in sessions(db)] == [T, FILL, NEXT]


def test_a_carried_close_the_history_api_publishes_later_is_replaced_by_the_session_that_reads_it(
        client, db, market, monkeypatch, tmp_path):
    previous_close = close_of("BBB", T) * 1.02
    deployment, taken, _, _ = carried_session(client, db, monkeypatch, tmp_path, previous_close)
    serve(monkeypatch, tmp_path, NEXT, at("2024-03-29", 12))
    view = run(db, deployment["id"], NEXT)

    assert view["status"] == "succeeded", view
    result = view["result"]
    history = close_of("BBB", T)
    [replaced] = result["provenance"]["replaced"]
    assert replaced == {"symbol": "BBB", "as_of": T, "provisional": previous_close,
                        "dataset_id": replaced["dataset_id"], "close": history,
                        "diff_bp": shadow_runs._diff_bp(history, previous_close)}
    assert replaced["dataset_id"] in result["market_data"]["datasets"]
    assert result["provenance"]["carried"] == [] and result["previous_as_of"] == FILL
    assert result["labels"] == ["provisional_revised", "single_source"]


def test_a_carried_close_whose_anchor_is_gone_holds_the_session_back(client, db, market, monkeypatch, tmp_path):
    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB", BEFORE: "BBB"})
    refused(run(db, deployment["id"], FILL), 409,
            f"The close of BBB on {BEFORE}, from which its provisional close of {T} is restated, is not in today's "
            "data")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


def _pending(day="2024-03-20", close=10.0, anchor=("2024-03-19", 20.0)):
    return {"symbol": "BBB", "as_of": day, "provisional": close, "dataset_id": "ds-q",
            "anchor": {"as_of": anchor[0], "close": anchor[1]}}


def _raw(closes: dict[str, float]) -> pd.DataFrame:
    """A frame as market_data.download gives it, of AAA and BBB on ``closes``'s days ({day: BBB's close})."""
    days = pd.DatetimeIndex([pd.Timestamp(d) for d in closes])
    return pd.DataFrame({("Close", "AAA"): [50.0] * len(days), ("Close", "BBB"): list(closes.values())},
                        index=days)


def test_a_carried_close_is_restated_into_the_snapshots_units_by_its_anchor(monkeypatch):
    """A split or a new dividend scales every earlier close of the new
    snapshot alike, the anchor's (a final bar) and the missing day's: the
    carried close is scaled by the anchor's change."""
    monkeypatch.setattr(shadow_runs.dataset_store, "DatasetStore", lambda root: types.SimpleNamespace(
        get=lambda dataset_id: dataset_id))
    monkeypatch.setattr(shadow_runs, "_closes_on", lambda sources, day: {"BBB": (sources[0][0], 10.0, "USD")})
    raw = _raw({"2024-03-19": 10.0, "2024-03-20": float("nan"), "2024-03-21": 11.0})  # a 2:1 split since
    deadline = at("2024-03-25", 20)
    carried, replace = shadow_runs._carry(raw, ["AAA", "BBB"], [_pending()], "2024-03-21", deadline, deadline)
    assert replace == [] and carried == [{**_pending(), "close": 5.0}]


@pytest.mark.parametrize("stored", [{"BBB": ("ds-q", 10.5, "USD")}, {}], ids=["another-close", "no-close"])
def test_a_carried_close_its_dataset_does_not_hold_is_refused(monkeypatch, stored):
    """What is carried is the close as stored, not as the last session's row says it."""
    monkeypatch.setattr(shadow_runs.dataset_store, "DatasetStore", lambda root: types.SimpleNamespace(
        get=lambda dataset_id: dataset_id))
    monkeypatch.setattr(shadow_runs, "_closes_on", lambda sources, day: stored)
    raw = _raw({"2024-03-19": 20.0, "2024-03-20": float("nan"), "2024-03-21": 11.0})
    deadline = at("2024-03-25", 20)
    with pytest.raises(TaskError) as refusal:
        shadow_runs._carry(raw, ["AAA", "BBB"], [_pending()], "2024-03-21", deadline, deadline)
    assert (refusal.value.status_code, refusal.value.detail) == (
        500, "The quote API's close of BBB on 2024-03-20 could not be read back")


def test_a_provisional_close_of_a_day_before_the_window_is_neither_carried_nor_replaced():
    raw = _raw({"2024-03-21": 11.0, "2024-03-22": 12.0})
    deadline = at("2024-03-25", 20)
    assert shadow_runs._carry(raw, ["AAA", "BBB"], [_pending()], "2024-03-22", deadline, deadline) == ([], [])


@pytest.mark.parametrize("closes,starts", [
    ({"2024-03-19": 11.0, "2024-03-20": float("nan"), "2024-03-21": 12.0}, "2024-03-21"),
    ({"2024-03-19": 11.0, "2024-03-20": 11.5, "2024-03-21": 12.0}, "2024-03-19"),
    ({"2024-03-18": float("nan"), "2024-03-20": float("nan"), "2024-03-21": 12.0}, "2024-03-18"),
], ids=["anchor-before-the-window", "published-since", "anchor-inside-the-window"])
def test_the_prices_start_after_an_unpublished_close_whose_anchor_is_before_the_window(closes, starts):
    """Only then: a close published since needs no anchor, and one whose
    anchor should be in the window waits for it (``_carry``: 409)."""
    raw = shadow_runs._restatable_from(_raw(closes), [_pending(anchor=("2024-03-18", 20.0))])
    assert raw.index.min() == pd.Timestamp(starts) and raw.index.max() == pd.Timestamp("2024-03-21")


def test_a_carried_close_whose_anchor_left_the_window_does_not_stop_the_deployment(
        client, db, market, monkeypatch, tmp_path):
    """The history API left out BBB's closes of the 22nd and the 25th, and
    published the 22nd's later, so the 25th's is carried, anchored on the
    21st. A period later the window starts on the 22nd: the 25th's close can
    no longer be restated into the snapshot, and no retry brings the 21st
    back, since the window follows from the session's date. The session
    starts its prices after the 25th and the deployment goes on."""
    first, second = "2024-03-22", "2024-03-25"
    _, deployment = deployed(client, db, monkeypatch)
    for day, fill, rowless in ((first, second, (first,)), (second, T, (first, second))):
        serve(monkeypatch, tmp_path, day, at(fill, 19), rowless={d: "BBB" for d in rowless})
        quoting(monkeypatch, {"BBB": quote(close_of("BBB", day), fill)})
        view = run(db, deployment["id"], day)
        assert view["status"] == "succeeded", view["error"]
    serve(monkeypatch, tmp_path, T, at(FILL, 19), rowless={second: "BBB"})
    view = run(db, deployment["id"], T)
    assert view["status"] == "succeeded", view["error"]
    [carried] = view["result"]["provenance"]["carried"]
    assert (carried["as_of"], carried["anchor"]["as_of"]) == (second, "2024-03-21")

    # Only for the session of FILL: a window follows from its session's date, so T's, run again, keeps its own.
    period_start, fill = market_data.period_start, dt.date.fromisoformat(FILL)
    monkeypatch.setattr(market_data, "period_start", lambda end, period: (
        dt.date.fromisoformat(first) if end > fill else period_start(end, period)))
    monkeypatch.setattr(research_tasks, "STRATEGY_MIN_SESSIONS", 2)
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 12), rowless={second: "BBB"})
    view = run(db, deployment["id"], FILL)
    assert view["status"] == "succeeded", view["error"]
    result = view["result"]
    assert result["provenance"]["carried"] == result["provenance"]["replaced"] == []
    assert result["previous_as_of"] == T
    ran_on = {symbol: [close_of(symbol, day) for day in (T, FILL)] for symbol in SYMBOLS}
    assert sessions(db)[-1].bars_sha256 == shadow_runs.bars_sha256([T, FILL], ran_on)

    # The next session runs FILL's again, which starts its prices after the 25th as it did.
    serve(monkeypatch, tmp_path, NEXT, at("2024-04-01", 12), rowless={second: "BBB"})
    view = run(db, deployment["id"], NEXT)
    assert view["status"] == "succeeded", view["error"]
    assert view["result"]["previous_as_of"] == FILL


def test_the_provisional_closes_of_an_older_session_are_still_pending():
    """Sessions recorded before carrying existed (scheme v2) or before the
    instruments were recorded (v3) hand their provisional closes on, so the
    upgrade loses none; v1 has none."""
    fallback = {"source": "yahoo_quote", "dataset_id": "ds-q", "quote_time": "t", "period_start": "t",
                "anchor": {"as_of": "2024-03-19", "close": 20.0}}
    symbols = [{"symbol": "AAA", "close": 1.0, "status": "single_source", "checks": [], "fallback": None},
               {"symbol": "BBB", "close": 10.0, "status": "provisional", "checks": [], "fallback": fallback}]
    v2 = {"scheme": "qs-shadow-provenance-v2", "symbols": symbols, "replaced": []}
    assert shadow_runs._pending(v2, "2024-03-20") == [_pending()]
    assert shadow_runs._anchors(v2) == {"BBB": ["2024-03-19", 20.0]}
    assert shadow_runs._pending({**v2, "scheme": "qs-shadow-provenance-v1"}, "2024-03-20") == []
    for scheme in ("qs-shadow-provenance-v3", shadow_runs.PROVENANCE_SCHEME):
        later = {**v2, "scheme": scheme, "carried": [{**_pending("2024-03-18"), "close": 9.0}]}
        assert shadow_runs._pending(later, "2024-03-20") == [_pending("2024-03-18"), _pending()]
        assert shadow_runs._anchors(later) == {"BBB": ["2024-03-19", 20.0]}


def engine_starts(monkeypatch) -> list:
    """The start state each engine run is given, in order."""
    starts, engine = [], strategy_spec.run_event_backtest

    def run_event_backtest(*args, **kwargs):
        starts.append(copy.deepcopy(kwargs.get("start_state")))
        return engine(*args, **kwargs)

    monkeypatch.setattr(strategy_spec, "run_event_backtest", run_event_backtest)
    return starts


def _book(state) -> dict:
    return {key: dict(state[key]) for key in ("positions", "avg_costs", "orders", "closes")}


# BBB's closes, shaped so that the moving averages cross on BEFORE: the session
# of BEFORE stages a buy, which fills at the close of T.
CROSSING = {**{d.date(): 100 * 0.995 ** i for i, d in enumerate(pd.bdate_range("2024-02-12", "2024-03-22"))},
            **{dt.date.fromisoformat(d): c for d, c in
               {BEFORE: 130.0, T: 131.0, FILL: 132.0, "2024-03-28": 133.0}.items()}}


def crossing(fake, dividend: float = 0.0):
    """Serve BBB's prices as CROSSING (a price left out stays out), with
    ``dividend`` going ex on FILL."""
    frame = fake.frames["BBB"].copy()
    days = frame.index.date
    for column in ("Open", "High", "Low", "Close", "Adj Close"):
        frame[column] = [v if pd.isna(v) else CROSSING.get(d, v) for d, v in zip(days, frame[column])]
    frame.loc[days == dt.date.fromisoformat(FILL), "Dividends"] = dividend
    fake.frames["BBB"] = frame


@pytest.mark.parametrize("dividend", [0.0, 1.5], ids=["no-corporate-action", "a-dividend-ex-the-next-day"])
def test_a_revised_provisional_close_moves_the_books_value_and_never_its_holdings(
        client, db, market, monkeypatch, tmp_path, dividend):
    """The next session restates the book by the change of units alone,
    measured on the close of the session before T (a final bar in both
    snapshots), so the revision of a provisional close reaches the book's
    value, as a price move would, and never its share count. Restating by
    the symbol's own close of T, as for a final bar, would scale its holding
    by 1.02 to keep the provisional value for good."""
    _, deployment = deployed(client, db, monkeypatch)
    crossing(serve(monkeypatch, tmp_path, BEFORE, at(T, 12)))
    quoting(monkeypatch, {})
    assert run(db, deployment["id"], BEFORE)["status"] == "succeeded"
    history = CROSSING[dt.date.fromisoformat(T)]
    crossing(serve(monkeypatch, tmp_path, T, at(FILL, 19), unpublished={T: "BBB"}))
    quoting(monkeypatch, {"BBB": quote(history * 1.02, FILL)})
    assert run(db, deployment["id"], T)["status"] == "succeeded"
    recorded = sessions(db)[-1]
    assert recorded.provenance["symbols"][SYMBOLS.index("BBB")]["status"] == "provisional"
    ended = _book(recorded.end_state)
    assert ended["positions"]["BBB"] > 0  # bought at the provisional close
    crossing(serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12)), dividend)
    starts = engine_starts(monkeypatch)
    view = run(db, deployment["id"], FILL)

    assert view["status"] == "succeeded", view
    assert len(starts) == 2  # T's session run again, then this one
    start = starts[-1]
    started = _book(start)
    # A dividend going ex on FILL lowers every earlier close by one factor (CRSP), the close of T included.
    units = 1 - dividend / history
    assert started["closes"]["BBB"] == pytest.approx(history * units, rel=1e-12)
    assert started["positions"]["BBB"] == pytest.approx(ended["positions"]["BBB"] / units, rel=1e-12)
    assert started["avg_costs"]["BBB"] == pytest.approx(ended["avg_costs"]["BBB"] * units, rel=1e-12)
    if "BBB" in ended["orders"]:
        assert started["orders"]["BBB"] == pytest.approx(ended["orders"]["BBB"] / units, rel=1e-12)
    # Cash and equity are money: the provisional value stands until the session's first bar marks the book.
    assert (start["cash"], start["equity"]) == (recorded.end_state["cash"], recorded.end_state["equity"])


def test_a_provisional_close_whose_anchor_is_gone_from_the_next_snapshot_holds_the_next_session_back(
        client, db, market, monkeypatch, tmp_path):
    """Without the close the holding is restated from, the next session
    cannot tell a change of units from the revision: it waits."""
    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12), rowless={BEFORE: "BBB"})
    refused(run(db, deployment["id"], FILL), 409,
            f"The close of BBB on {BEFORE}, from which its provisional close is restated, is not in today's data")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


@pytest.mark.parametrize("published", [(), (T,), (FILL,), (T, FILL)], ids=["neither", "the-first", "the-second", "both"])
def test_a_symbol_left_out_two_sessions_running_runs_on_the_quote_api_for_both(
        client, db, market, monkeypatch, tmp_path, published):
    """The history API has neither BBB's close of T nor its close of FILL.
    The session of FILL carries the first and takes the second, anchored on
    BEFORE, the last close the history API did publish: the carried close is
    not a final bar, so anchored on it, a holding would be rescaled by T's
    revision once the history API publishes T. Whichever of the two days it
    has published by the session of NEXT, the holding stays as it was, and
    the days it still lacks are labelled a gap."""
    _, deployment = deployed(client, db, monkeypatch)
    crossing(serve(monkeypatch, tmp_path, BEFORE, at(T, 12)))
    quoting(monkeypatch, {})
    assert run(db, deployment["id"], BEFORE)["status"] == "succeeded"
    first, second = (CROSSING[dt.date.fromisoformat(d)] * 1.02 for d in (T, FILL))
    crossing(serve(monkeypatch, tmp_path, T, at(FILL, 19), rowless={T: "BBB"}))
    quoting(monkeypatch, {"BBB": quote(first, FILL)})
    view = run(db, deployment["id"], T)
    assert view["status"] == "succeeded", view["error"]
    crossing(serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB", FILL: "BBB"}))
    quoting(monkeypatch, {"BBB": quote(second, NEXT)})
    view = run(db, deployment["id"], FILL)

    assert view["status"] == "succeeded", view["error"]
    provenance = view["result"]["provenance"]
    assert [(c["symbol"], c["as_of"], c["provisional"]) for c in provenance["carried"]] == [("BBB", T, first)]
    taken = entry(view, "BBB")
    assert (taken["status"], taken["close"]) == ("provisional", second)
    assert taken["fallback"]["anchor"] == {"as_of": BEFORE, "close": CROSSING[dt.date.fromisoformat(BEFORE)]}
    assert view["result"]["labels"] == ["bar_gaps", "provisional_carried", "provisional_close", "single_source"]

    ended = _book(sessions(db)[-1].end_state)
    assert ended["positions"]["BBB"] > 0  # bought at the provisional close of T
    crossing(serve(monkeypatch, tmp_path, NEXT, at("2024-04-01", 19),
                   rowless={d: "BBB" for d in (T, FILL) if d not in published}))
    starts = engine_starts(monkeypatch)
    view = run(db, deployment["id"], NEXT)

    assert view["status"] == "succeeded", view["error"]
    provenance = view["result"]["provenance"]
    assert [r["as_of"] for r in provenance["replaced"]] == list(published)
    assert [c["as_of"] for c in provenance["carried"]] == [d for d in (T, FILL) if d not in published]
    assert ("bar_gaps" in view["result"]["labels"]) == (len(published) < 2)
    started = _book(starts[-1])
    assert started["positions"]["BBB"] == pytest.approx(ended["positions"]["BBB"], rel=1e-12)
    assert started["avg_costs"]["BBB"] == pytest.approx(ended["avg_costs"]["BBB"], rel=1e-12)


# --------------------------------------------------------------------------
# What the worker checks before it records a session
# --------------------------------------------------------------------------

def _bbb(result):
    return next(e for e in result["provenance"]["symbols"] if e["symbol"] == "BBB")


def _primary_dataset(result):
    return result["market_data"]["datasets"][0]


FALLBACK_MISREPORTS = {
    "fallback-dropped": lambda r: _bbb(r).update(fallback=None),
    "status-not-provisional": lambda r: _bbb(r).update(status="single_source"),
    "provisional-status-without-fallback": lambda r: r["provenance"]["symbols"][0].update(status="provisional"),
    "fallback-of-another-source": lambda r: _bbb(r)["fallback"].update(source="yahoo"),
    "fallback-dataset-not-held": lambda r: _bbb(r)["fallback"].update(dataset_id="ds-" + "0" * 60),
    "fallback-dataset-of-the-primary": lambda r: _bbb(r)["fallback"].update(dataset_id=_primary_dataset(r)),
    "fallback-time-without-offset": lambda r: _bbb(r)["fallback"].update(quote_time="2024-03-27T18:55:00"),
    "fallback-extra-field": lambda r: _bbb(r)["fallback"].update(note="trust me"),
    "anchor-dropped": lambda r: _bbb(r)["fallback"].pop("anchor"),
    "anchor-not-before-the-session": lambda r: _bbb(r)["fallback"]["anchor"].update(as_of=T),
    "anchor-close-not-positive": lambda r: _bbb(r)["fallback"]["anchor"].update(close=0.0),
    "anchor-extra-field": lambda r: _bbb(r)["fallback"]["anchor"].update(note="trust me"),
    "provisional-close-moved": lambda r: _bbb(r).update(close=_bbb(r)["close"] * 1.01),
    "provisional-unlabelled": lambda r: r.update(labels=[x for x in r["labels"] if x != "provisional_close"]),
    "replaced-made-up": lambda r: r["provenance"]["replaced"].append(
        {"symbol": "BBB", "as_of": "2024-03-25", "provisional": 1.0, "dataset_id": _primary_dataset(r),
         "close": 1.0, "diff_bp": 0.0}),
}


@pytest.mark.parametrize("change", FALLBACK_MISREPORTS.values(), ids=FALLBACK_MISREPORTS.keys())
def test_the_runtime_records_no_session_whose_fallback_a_job_process_misreports(
        client, db, market, monkeypatch, tmp_path, change):
    from test_trial_matrix import MisreportsItsResult

    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19), unpublished={T: "BBB"})
    quoting(monkeypatch, {"BBB": quote(close_of("BBB", T), FILL)})
    refused(run(db, deployment["id"], T, MisreportsItsResult(change)), 500, "The shadow session could not be recorded")
    assert sessions(db) == []


def test_the_runtime_records_no_session_passing_a_history_close_off_as_the_quote_apis(
        client, db, market, monkeypatch, tmp_path):
    """BBB's close of T is published; the job process reports it as taken
    from the quote API, citing the history API's own dataset, which does
    hold that close. Every rule but the provider holds, so the provider of
    the dataset is what refuses it."""
    from test_trial_matrix import MisreportsItsResult

    def passed_off(result):
        _bbb(result).update(status="provisional", fallback={
            "source": "yahoo_quote", "dataset_id": _primary_dataset(result),
            "quote_time": "2024-03-27T18:55:00+00:00", "period_start": "2024-03-27T13:30:00+00:00",
            "anchor": {"as_of": BEFORE, "close": close_of("BBB", BEFORE)}})
        result["labels"] = sorted({*result["labels"], "provisional_close"})

    _, deployment = deployed(client, db, monkeypatch)
    serve(monkeypatch, tmp_path, T, at(FILL, 19))
    refused(run(db, deployment["id"], T, MisreportsItsResult(passed_off)), 500,
            "The shadow session could not be recorded")
    assert sessions(db) == []


def _replaced(result):
    return result["provenance"]["replaced"][0]


def _replacement_moved(result, **change):
    """Change the replacement, with its difference recomputed."""
    replaced = _replaced(result)
    replaced.update(change)
    replaced["diff_bp"] = shadow_runs._diff_bp(replaced["close"], replaced["provisional"])


REPLACEMENT_MISREPORTS = {
    "replacement-dropped": lambda r: r["provenance"]["replaced"].clear(),
    "replacement-close-moved": lambda r: _replacement_moved(r, close=_replaced(r)["close"] * 1.01),
    "replacement-of-another-close": lambda r: _replacement_moved(r, provisional=_replaced(r)["provisional"] * 1.01),
    "replacement-diff-understated": lambda r: _replaced(r).update(diff_bp=0.0),
    "replacement-of-another-day": lambda r: _replaced(r).update(as_of="2024-03-25"),
    "replacement-dataset-not-read": lambda r: _replaced(r).update(dataset_id="ds-" + "0" * 60),
    "replacement-of-another-symbol": lambda r: _replaced(r).update(symbol="AAA"),
}


@pytest.mark.parametrize("change", REPLACEMENT_MISREPORTS.values(), ids=REPLACEMENT_MISREPORTS.keys())
def test_the_runtime_records_no_session_whose_replacement_a_job_process_misreports(
        client, db, market, monkeypatch, tmp_path, change):
    from test_trial_matrix import MisreportsItsResult

    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T) * 1.001)
    serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12))
    refused(run(db, deployment["id"], FILL, MisreportsItsResult(change)), 500,
            "The shadow session could not be recorded")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


def _carried(result):
    return result["provenance"]["carried"][0]


def _uncarried(result):
    result["provenance"]["carried"].clear()
    result["labels"] = [x for x in result["labels"] if x != "provisional_carried"]


CARRY_MISREPORTS = {
    "carried-dropped": _uncarried,
    "carried-unlabelled": lambda r: r.update(labels=[x for x in r["labels"] if x != "provisional_carried"]),
    "carried-without-its-gap": lambda r: r.update(labels=[x for x in r["labels"] if x != "bar_gaps"]),
    "labelled-as-nothing-in-it-says": lambda r: r["labels"].append("provisional_revised"),
    "carried-of-another-close": lambda r: _carried(r).update(provisional=_carried(r)["provisional"] * 1.01),
    "carried-from-the-primary": lambda r: _carried(r).update(dataset_id=_primary_dataset(r)),
    "carried-dataset-not-held": lambda r: _carried(r).update(dataset_id="ds-" + "0" * 60),
    "carried-anchor-moved": lambda r: _carried(r)["anchor"].update(close=_carried(r)["anchor"]["close"] * 1.01),
    "carried-of-another-day": lambda r: _carried(r).update(as_of=BEFORE),
    "carried-of-the-session-itself": lambda r: _carried(r).update(as_of=FILL),
    "carried-close-not-positive": lambda r: _carried(r).update(close=0.0),
    "carried-extra-field": lambda r: _carried(r).update(note="trust me"),
    "carried-twice": lambda r: r["provenance"]["carried"].append(dict(_carried(r))),
    "carried-made-up": lambda r: r["provenance"]["carried"].append({**_carried(r), "symbol": "AAA"}),
}


@pytest.mark.parametrize("change", CARRY_MISREPORTS.values(), ids=CARRY_MISREPORTS.keys())
def test_the_runtime_records_no_session_whose_carried_close_a_job_process_misreports(
        client, db, market, monkeypatch, tmp_path, change):
    from test_trial_matrix import MisreportsItsResult

    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB"})
    refused(run(db, deployment["id"], FILL, MisreportsItsResult(change)), 500,
            "The shadow session could not be recorded")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


def test_the_runtime_records_no_session_carrying_a_close_the_history_api_has_published(
        client, db, market, monkeypatch, tmp_path):
    """The history API has published BBB's close of T; the job process
    reports the provisional close as carried, with its own dataset and
    anchor, instead of replaced. Every rule but one holds: a dataset the
    session read holds that close."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment, first = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T) * 1.001)
    taken = entry(first, "BBB")

    def carried_instead(result):
        replaced = result["provenance"]["replaced"].pop()
        result["provenance"]["carried"].append({
            "symbol": "BBB", "as_of": T, "provisional": replaced["provisional"],
            "dataset_id": taken["fallback"]["dataset_id"], "anchor": taken["fallback"]["anchor"],
            "close": replaced["provisional"]})
        result["labels"] = sorted({*result["labels"], "provisional_carried", "bar_gaps"} - {"provisional_revised"})

    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19))
    refused(run(db, deployment["id"], FILL, MisreportsItsResult(carried_instead)), 500,
            "The shadow session could not be recorded")
    assert [s.as_of.isoformat() for s in sessions(db)] == [T]


def test_the_same_carried_session_reported_as_it_ran_is_recorded(client, db, market, monkeypatch, tmp_path):
    """The control for the carried misreports above."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB"})
    view = run(db, deployment["id"], FILL, MisreportsItsResult(lambda result: None))
    assert view["status"] == "succeeded", view
    assert [s.as_of.isoformat() for s in sessions(db)] == [T, FILL]


def test_a_session_whose_window_starts_after_a_provisional_close_owes_nothing_for_it(
        client, db, market, monkeypatch, tmp_path):
    """Once the period's window has moved past the day, no session's prices
    hold it, so a session that neither carries nor replaces it is recorded."""
    from test_trial_matrix import MisreportsItsResult

    def window_past_it(result):
        _uncarried(result)
        result["sessions"]["first"] = FILL

    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T))
    serve(monkeypatch, tmp_path, FILL, at(NEXT, 19), rowless={T: "BBB"})
    view = run(db, deployment["id"], FILL, MisreportsItsResult(window_past_it))
    assert view["status"] == "succeeded", view["error"]
    assert sessions(db)[-1].provenance["carried"] == []


def test_the_same_sessions_reported_as_they_ran_are_recorded(client, db, market, monkeypatch, tmp_path):
    """The control for the misreports above: no change, both recorded."""
    from test_trial_matrix import MisreportsItsResult

    _, deployment, _ = provisional_session(client, db, monkeypatch, tmp_path, close_of("BBB", T) * 1.001)
    serve(monkeypatch, tmp_path, FILL, at("2024-03-28", 12))
    view = run(db, deployment["id"], FILL, MisreportsItsResult(lambda result: None))
    assert view["status"] == "succeeded", view
    assert [s.as_of.isoformat() for s in sessions(db)] == [T, FILL]
