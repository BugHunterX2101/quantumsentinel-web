# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The provider's bar checks (services/bar_checks.py) on the faults measured
live on 2026-12-14, the tables a snapshot stores, and what a research result
says about the bars it used (market_data.bar_report). No network: frames are
Yahoo-shaped (tests/dataset_helpers.py), dated by the real calendars."""
import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from backend.services import bar_checks, market_calendars, market_data
from backend.services.bar_checks import (CLOSED_DAY_BAR, MISSING_SESSION, PHANTOM_BAR_DROPPED, RULES,
                                         UNKNOWN_DAY_BAR)
from backend.services.dataset_format import BAR_CHECKS_V1, BAR_FINDINGS_V1, Dataset, Table
from backend.services.dataset_providers import SnapshotRequest
from backend.services.dataset_store import DatasetStore
from backend.services.market_data import MarketDataError, TickerChecks, bar_report, frame_from
from dataset_helpers import META, frame, provider, snapshot

TODAY = dt.date(2026, 12, 14)
VALUES = ("open", "high", "low", "close", "volume")


def run(instrument_type, exchange, rows, today=TODAY):
    """check() on (day, open, high, low, close, volume) rows; its output must
    build the two tables."""
    days = np.array([row[0] for row in rows], dtype="datetime64[D]")
    columns = {name: [row[i + 1] for row in rows] for i, name in enumerate(VALUES)}
    checked = bar_checks.check("SYM", instrument_type, exchange, days, columns, today)
    Table.build(BAR_CHECKS_V1, checked.checks)
    Table.build(BAR_FINDINGS_V1, checked.findings)
    return checked


def found(checked):
    f = checked.findings
    return sorted((str(day), finding) for day, finding in zip(f["session_date"], f["finding"]))


def bar(day, close, volume=1e6):
    return (day, close - 0.5, close + 1.0, close - 1.0, close, volume)


def flat(day, close, volume=0.0):
    return (day, close, close, close, close, volume)


# ── the rules ───────────────────────────────────────────────────────────────

def test_a_phantom_bar_on_a_holiday_is_dropped_and_kept_as_served():
    # RELIANCE.NS on NSE's 2026-01-15 holiday: flat, no volume, the close before it.
    checked = run("equity", "NSI", [bar("2026-01-14", 1458.8), flat("2026-01-15", 1458.8),
                                    bar("2026-01-16", 1470.2)])
    assert checked.keep.tolist() == [True, False, True]
    assert found(checked) == [("2026-01-15", PHANTOM_BAR_DROPPED)]
    assert [checked.findings[name] for name in VALUES] == [[1458.8]] * 4 + [[0.0]]
    assert checked.checks == {"symbol": ["SYM"], "market": ["INDIA"],
                              "calendar": [market_calendars.calendar("INDIA", TODAY).source], "rules": [RULES]}


def test_two_phantoms_in_a_row_are_both_dropped():
    # Good Friday and Easter Monday 2024 in London, each at the close served before it.
    checked = run("equity", "LSE", [bar("2024-03-28", 70.4), flat("2024-03-29", 70.4), flat("2024-04-01", 70.4),
                                    bar("2024-04-02", 70.9)])
    assert checked.keep.tolist() == [True, False, False, True]
    assert found(checked) == [("2024-03-29", PHANTOM_BAR_DROPPED), ("2024-04-01", PHANTOM_BAR_DROPPED)]


@pytest.mark.parametrize("instrument_type, exchange, rows, day", [
    # NSE's Muhurat session of 2024-11-01: an hour of trading on a listed holiday.
    ("equity", "NSI", [bar("2024-10-31", 1335.0), ("2024-11-01", 1338.0, 1345.0, 1333.0, 1342.5, 1.2e6),
                       bar("2024-11-04", 1310.0)], "2024-11-01"),
    # ES=F on 2025-07-04: no volume, but the price moved.
    ("future", "CME", [bar("2025-07-03", 6299.0), ("2025-07-04", 6299.0, 6310.0, 6295.0, 6305.0, 0.0),
                       bar("2025-07-07", 6260.0)], "2025-07-04"),
    # Flat with no volume, but not at the close before it.
    ("equity", "NSI", [bar("2026-01-14", 1458.8), flat("2026-01-15", 1460.0), bar("2026-01-16", 1470.2)],
     "2026-01-15"),
])
def test_a_bar_on_a_closed_day_whose_price_moved_is_kept_and_found(instrument_type, exchange, rows, day):
    checked = run(instrument_type, exchange, rows)
    assert checked.keep.all()
    assert found(checked) == [(day, CLOSED_DAY_BAR)]
    assert [checked.findings[name] for name in VALUES] == [[None]] * 5


def test_the_first_bar_has_no_close_before_it_and_is_never_dropped():
    # The last close is the same: a check that wrapped around would drop it.
    checked = run("equity", "NSI", [flat("2026-01-15", 1458.8), bar("2026-01-16", 1458.8)])
    assert checked.keep.all() and found(checked) == [("2026-01-15", CLOSED_DAY_BAR)]


@pytest.mark.parametrize("phantom", [
    ("2026-01-15", None, 1458.8, 1458.8, 1458.8, 0.0),     # no open
    ("2026-01-15", 1458.8, 1458.8, 1458.8, 1458.8, None),  # no volume
])
def test_a_missing_value_never_makes_a_phantom(phantom):
    checked = run("equity", "NSI", [bar("2026-01-14", 1458.8), phantom, bar("2026-01-16", 1470.2)])
    assert checked.keep.all() and found(checked) == [("2026-01-15", CLOSED_DAY_BAR)]


def test_fx_bars_have_no_volume_and_are_never_dropped():
    checked = run("fx", "CCY", [bar("2023-12-22", 1.101, None), flat("2023-12-23", 1.101, None),
                                bar("2023-12-26", 1.102, None)])
    assert checked.keep.all() and found(checked) == [("2023-12-23", CLOSED_DAY_BAR)]


@pytest.mark.parametrize("instrument_type, exchange, rows, today, unknown", [
    # US futures on the 2025-01-09 day of mourning: they traded, NYSE did not.
    ("future", "CME", [bar("2025-01-08", 5950.0), flat("2025-01-09", 5950.0), bar("2025-01-10", 5900.0)],
     TODAY, ["2025-01-09"]),
    # FX on 25 December, which had bars up to 2024 and none from 2025.
    ("fx", "CCY", [bar("2023-12-22", 1.101, None), flat("2023-12-25", 1.101, None), bar("2023-12-26", 1.1, None)],
     TODAY, ["2023-12-25"]),
    # India past the end of its calendar: checked up to 2026-12-31, not after.
    ("equity", "NSI", [bar("2026-12-30", 1500.0), bar("2026-12-31", 1501.0), flat("2027-01-04", 1501.0),
                       bar("2027-01-05", 1490.0)], dt.date(2027, 2, 1), ["2027-01-04", "2027-01-05"]),
])
def test_a_bar_no_calendar_can_judge_is_kept_and_found(india_ends_in_2026, instrument_type, exchange, rows, today,
                                                       unknown):
    checked = run(instrument_type, exchange, rows, today)
    assert checked.keep.all()
    assert found(checked) == [(day, UNKNOWN_DAY_BAR) for day in unknown]


@pytest.mark.parametrize("instrument_type, exchange", [("equity", "XYZ"), ("future", "SGX"), ("option", "OPR")])
def test_a_symbol_no_calendar_covers_is_not_checked(instrument_type, exchange):
    checked = run(instrument_type, exchange, [bar("2026-01-14", 10.0), flat("2026-01-15", 10.0)])
    assert checked.keep.all() and found(checked) == []
    assert checked.checks == {"symbol": ["SYM"], "market": [None], "calendar": [None], "rules": [RULES]}


def test_a_session_with_no_bar_between_two_bars_is_missing():
    # VOD.L has no bar for Thursday 2026-07-30.
    checked = run("equity", "LSE", [bar("2026-07-29", 22.1), bar("2026-07-31", 22.4)])
    assert checked.keep.all() and found(checked) == [("2026-07-30", MISSING_SESSION)]
    assert [checked.findings[name] for name in VALUES] == [[None]] * 5


def test_sessions_before_the_first_bar_or_after_the_last_are_not_missing():
    # Most .BO listings start at 2026-11-13; on 2026-12-14 BTC-USD's daily bars stopped at the 12th.
    assert found(run("equity", "BSE", [bar("2026-11-13", 1500.0), bar("2026-11-16", 1510.0)])) == []
    assert found(run("crypto", "CCC", [bar("2026-12-11", 90000.0), bar("2026-12-12", 91000.0)])) == []


def test_zero_volume_on_a_session_is_not_a_fault():
    # 0700.HK's half day of 2025-12-24, and a fund's NAV with no volume at the previous close.
    assert found(run("equity", "HKG", [bar("2025-12-23", 602.0, 1.5e7), flat("2025-12-24", 603.0)])) == []
    fund = run("fund", "NAS", [flat("2026-01-12", 600.0), flat("2026-01-13", 600.0)])
    assert fund.keep.all() and found(fund) == []


def test_the_keep_mask_is_in_the_order_the_bars_were_given():
    checked = run("equity", "NSI", [bar("2026-01-16", 1470.2), flat("2026-01-15", 1458.8), bar("2026-01-14", 1458.8)])
    assert checked.keep.tolist() == [True, False, True]


# ── the snapshot ────────────────────────────────────────────────────────────

NSE = {"instrumentType": "EQUITY", "exchangeName": "NSI", "exchangeTimezoneName": "Asia/Kolkata", "currency": "INR"}
NOW = dt.datetime(2026, 12, 14, 3, 23, tzinfo=dt.timezone.utc)
NSE_DAYS = ["2026-01-13", "2026-01-14", "2026-01-15", "2026-01-16", "2026-01-20", "2026-01-21"]


def nse_frame(days=NSE_DAYS, dividend_on=None):
    """RELIANCE.NS with the 2026-01-15 phantom, and no bar for 2026-01-19."""
    closes = [1450.0, 1458.8, 1458.8, 1470.2, 1475.0, 1480.0][:len(days)]
    columns = {"Open": [c - 0.5 for c in closes], "High": [c + 1.0 for c in closes],
               "Low": [c - 1.0 for c in closes], "Volume": [8e6] * len(days),
               "Dividends": [5.5 if d == dividend_on else 0.0 for d in days]}
    if "2026-01-15" in days:
        i = days.index("2026-01-15")
        for name in ("Open", "High", "Low"):
            columns[name][i] = 1458.8
        columns["Volume"][i] = 0.0
    return frame("RELIANCE.NS", days, closes=closes, tz="Asia/Kolkata", **columns)


def nse_frames(days, closes=None):
    return frame("RELIANCE.NS", days, closes=closes, tz="Asia/Kolkata", Volume=[8e6] * len(days))


def nse_snapshot(frames=None, now=NOW, meta=NSE):
    frames = frames or {"RELIANCE.NS": nse_frame()}
    request = SnapshotRequest(tuple(frames), dt.date(2026, 1, 1), dt.date(2026, 12, 15))
    return provider(frames=frames, meta={symbol: meta for symbol in frames}, now=now).snapshot(request)


def rows(dataset, table):
    """The rows of a table; a date as ISO text, a null float as None."""
    columns, schema = dataset.table(table).columns, dataset.table(table).schema

    def value(v):
        if isinstance(v, np.datetime64):
            return str(v)
        return None if isinstance(v, float) and np.isnan(v) else v
    return [tuple(value(v) for v in row) for row in zip(*(columns[c.name] for c in schema.columns))]


def test_a_snapshot_stores_the_bars_kept_and_what_the_checks_found():
    (dataset,) = nse_snapshot(frames={"RELIANCE.NS": nse_frame(dividend_on="2026-01-15")}).datasets
    assert [str(d) for d in dataset.table("bars").columns["session_date"]] == \
        ["2026-01-13", "2026-01-14", "2026-01-16", "2026-01-20", "2026-01-21"]
    assert rows(dataset, "bar_findings") == [
        ("RELIANCE.NS", "2026-01-15", PHANTOM_BAR_DROPPED, 1458.8, 1458.8, 1458.8, 1458.8, 0.0),
        ("RELIANCE.NS", "2026-01-19", MISSING_SESSION, None, None, None, None, None)]
    assert rows(dataset, "bar_checks") == [
        ("RELIANCE.NS", "INDIA", market_calendars.calendar("INDIA", NOW.date()).source, RULES)]
    # The dividend that went ex on the dropped bar's day is kept.
    assert rows(dataset, "corporate_actions")[0][:4] == ("RELIANCE.NS", "2026-01-15", "dividend", 5.5)


def test_a_dividend_that_went_ex_on_a_dropped_bar_adjusts_the_closes_as_with_the_bar_kept(monkeypatch):
    # The phantom repeats the close before it, so the dividend is taken
    # against the same close, from the next session on.
    (dropped,) = nse_snapshot(frames={"RELIANCE.NS": nse_frame(dividend_on="2026-01-15")}).datasets
    with_phantoms(monkeypatch)
    (kept,) = nse_snapshot(frames={"RELIANCE.NS": nse_frame(dividend_on="2026-01-15")}).datasets
    read, _, _ = frame_from(ids([dropped]), ["RELIANCE.NS"], "1y")
    before, _, _ = frame_from(ids([kept]), ["RELIANCE.NS"], "1y")
    pd.testing.assert_frame_equal(read, before.drop(pd.Timestamp("2026-01-15")))
    factor = 1 - 5.5 / 1458.8
    assert read[("Close", "RELIANCE.NS")].tolist() == pytest.approx(
        [1450.0 * factor, 1458.8 * factor, 1470.2, 1475.0, 1480.0])


def test_every_symbol_has_a_checks_row_and_the_new_tables_change_the_id():
    xyz = {"instrumentType": "EQUITY", "exchangeName": "XYZ", "exchangeTimezoneName": "America/New_York",
           "currency": "USD"}
    frames = {"AAPL": frame("AAPL", ["2024-01-08", "2024-01-09"]), "ABC": frame("AAPL", ["2024-01-08", "2024-01-09"])}
    (dataset,) = snapshot(("AAPL", "ABC"), frames=frames, meta={**META, "ABC": xyz}).datasets
    assert rows(dataset, "bar_checks") == [
        ("AAPL", "US", market_calendars.calendar("US", dt.date(2024, 1, 10)).source, RULES),
        ("ABC", None, None, RULES)]
    assert [t.schema.name for t in dataset.tables] == \
        ["bars", "corporate_actions", "instruments", "bar_checks", "bar_findings"]
    assert len(dataset.table("bar_findings")) == 0
    # The same bars stored before the checks had another id.
    assert Dataset(dataset.identity, dataset.tables[:3]).dataset_id != dataset.dataset_id


def test_the_fixture_week_finds_the_vod_gap_and_the_crypto_weekend():
    found_by_symbol = {}
    for dataset in snapshot(("BTC-USD", "VOD.L")).datasets:
        for symbol, day, finding, *_ in rows(dataset, "bar_findings"):
            found_by_symbol.setdefault(symbol, []).append((day, finding))
    # VOD.L's 2024-01-04 row has no close; BTC trades every UTC day and has
    # no bars for the weekend of the 6th and 7th.
    assert found_by_symbol == {"VOD.L": [("2024-01-04", MISSING_SESSION)],
                               "BTC-USD": [("2024-01-06", MISSING_SESSION), ("2024-01-07", MISSING_SESSION)]}


# ── what a result says ──────────────────────────────────────────────────────

def ids(datasets):
    return [(d.dataset_id, d) for d in datasets]


def before_checks(snap):
    """``snap``'s datasets as stored before the checks: no check tables."""
    return [Dataset(d.identity, tuple(t for t in d.tables if not t.schema.name.startswith("bar_")))
            for d in snap.datasets]


def with_phantoms(monkeypatch):
    """Snapshots taken from now on keep every bar, as before the checks."""
    check = bar_checks.check

    def keep_all(symbol, kind, exchange, sessions, bars, today):
        return dataclasses.replace(check(symbol, kind, exchange, sessions, bars, today),
                                   keep=np.ones(len(sessions), dtype=bool))
    monkeypatch.setattr(bar_checks, "check", keep_all)


def report(datasets, holdouts=None):
    frame_, _, _ = frame_from(ids(datasets), ["RELIANCE.NS"], "1y", holdouts)
    return bar_report(ids(datasets), frame_)["RELIANCE.NS"]


def test_a_result_names_the_gaps_and_closed_day_bars_inside_the_bars_it_used():
    # 2024-11-01 is NSE's Muhurat session; 2024-10-31 was a session with no bar.
    (dataset,) = nse_snapshot(frames={"RELIANCE.NS": nse_frames(["2024-10-30", "2024-11-01", "2024-11-04"])}).datasets
    assert report([dataset]) == TickerChecks(gaps={dt.date(2024, 10, 31)}, closed_day_bars={dt.date(2024, 11, 1)},
                                             rules={RULES})


def test_a_dataset_stored_before_the_checks_or_not_checked_reads_as_unchecked():
    (old,) = before_checks(nse_snapshot())
    assert report([old]) == TickerChecks(checked=False)
    (unmapped,) = nse_snapshot(meta={**NSE, "exchangeName": "XYZ"}).datasets
    assert report([unmapped]) == TickerChecks(checked=False)


def test_a_bar_one_dataset_dropped_and_another_supplied_is_refused(monkeypatch):
    (new,) = nse_snapshot().datasets
    with_phantoms(monkeypatch)
    (old,) = before_checks(nse_snapshot())
    assert "2026-01-15" in [str(d) for d in old.table("bars").columns["session_date"]]
    with pytest.raises(MarketDataError, match="the datasets disagree on RELIANCE.NS's bars"):
        report([new, old])


def test_nothing_from_a_holdout_start_on_shows_or_refuses(monkeypatch):
    # The phantom (the 15th) and the gap (the 19th) are on and after the start.
    (new,) = nse_snapshot().datasets
    with_phantoms(monkeypatch)
    (old,) = before_checks(nse_snapshot())
    cut = {"EQUITY_EOD": dt.date(2026, 1, 15)}
    assert report([new], cut) == TickerChecks(rules={RULES})
    assert report([new, old], cut) == TickerChecks(checked=False, rules={RULES})
    assert report([new]).gaps == {dt.date(2026, 1, 19)}


def test_a_gap_another_dataset_filled_is_not_a_gap_and_a_hole_between_datasets_is_unchecked():
    (holed,) = nse_snapshot().datasets                                   # no bar for the 19th
    (filled,) = nse_snapshot(frames={"RELIANCE.NS": nse_frames(["2026-01-16", "2026-01-19", "2026-01-20"],
                                                               [1470.2, 1472.0, 1475.0])}).datasets
    assert report([holed, filled]) == TickerChecks(rules={RULES})
    # Two datasets that do not overlap: no check saw the days between them.
    (early,) = nse_snapshot(frames={"RELIANCE.NS": nse_frame(NSE_DAYS[:2])}).datasets
    (late,) = nse_snapshot(frames={"RELIANCE.NS": nse_frames(["2026-01-20", "2026-01-21"])}).datasets
    assert report([early, late]) == TickerChecks(checked=False, rules={RULES})


def test_record_reports_the_checks_sorted_and_in_iso_dates(tmp_path, india_ends_in_2026):
    store = DatasetStore(tmp_path)
    snap = nse_snapshot(frames={"RELIANCE.NS": nse_frame(),
                                "INFY.NS": nse_frames(["2026-12-30", "2026-12-31", "2027-01-04"])},
                        now=dt.datetime(2027, 2, 1, tzinfo=dt.timezone.utc))
    old = before_checks(nse_snapshot(frames={"TCS.NS": nse_frames(NSE_DAYS)}))
    stored = [store.put(d).dataset_id for d in [*snap.datasets, *old]]
    with market_data.session(stored, store=store) as data:
        market_data.download(["TCS.NS", "RELIANCE.NS", "INFY.NS"], "2y")
    assert data.record()["bar_checks"] == {
        "rules": [RULES], "unchecked": ["TCS.NS"], "gaps": {"RELIANCE.NS": ["2026-01-19"]},
        "closed_day_bars": {}, "unknown_day_bars": {"INFY.NS": 1}}
