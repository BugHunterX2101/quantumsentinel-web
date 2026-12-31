# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — exchange rate sheets kept for the paper account, and what
its currencies are worth in its home currency (R7-B2-4, R7-B2-5).

fx_rates.py takes a sheet and checks it. Here one is saved when money moves
at it (``record``), and used to value what an account holds (``HomeRates``).
Which currency is home, and what a conversion costs, are settings of each
account (``Terms``).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .. import models
from ..config import PAPER_FX_SPREAD
from . import fx_rates


@dataclass(frozen=True)
class Terms:
    """An account's settings. ``home``: the currency its totals, limits and
    profit are counted in, and the first that a buy converts. ``after_sale``:
    "keep" what a sale brings in, or "convert" it to ``home``. ``spread``:
    what a conversion costs, as a fraction of it."""
    home: str = fx_rates.DOLLAR
    after_sale: str = "keep"
    spread: Decimal = PAPER_FX_SPREAD


def terms(db: Session, user_id: str, lock: bool = False) -> Terms | None:
    """The account's settings, or None without an account. ``lock`` holds its
    row until the transaction ends."""
    query = select(models.PaperAccount.home_currency, models.PaperAccount.after_sale,
                   models.PaperAccount.fx_spread).where(models.PaperAccount.user_id == user_id)
    row = db.execute(query.with_for_update() if lock else query).first()
    if row is None:
        return None
    return Terms(row.home_currency, row.after_sale, PAPER_FX_SPREAD if row.fx_spread is None else row.fx_spread)


def record(db: Session, sheet: fx_rates.Sheet) -> str:
    """Save ``sheet`` in the caller's transaction and return its id. The id
    is the hash of the content, so a sheet that several fills use is one
    row."""
    rates = {c: {"per_dollar": str(r.per_dollar), "at": r.at, "source": r.source}
             for c, r in sorted(sheet.rates.items())}
    content = json.dumps([sheet.taken_at, rates], sort_keys=True, separators=(",", ":"))
    sheet_id = hashlib.sha256(content.encode()).hexdigest()
    db.execute(insert(models.FxSheet).values(
        id=sheet_id, taken_at=dt.datetime.fromtimestamp(sheet.taken_at, dt.timezone.utc), rates=rates,
    ).on_conflict_do_nothing())
    return sheet_id


def _last_with(db: Session, currency: str) -> fx_rates.Sheet | None:
    """The newest saved sheet that has a rate for ``currency``."""
    row = db.execute(select(models.FxSheet.taken_at, models.FxSheet.rates)
                     .where(models.FxSheet.rates[currency].as_string().is_not(None))
                     .order_by(models.FxSheet.taken_at.desc()).limit(1)).first()
    if row is None:
        return None
    return fx_rates.Sheet(row.taken_at.timestamp(), {
        c: fx_rates.Rate(c, Decimal(r["per_dollar"]), r["at"], r["source"]) for c, r in row.rates.items()}, {})


class HomeRates:
    """What each currency is worth in ``home``, for one request.

    A dollar account that holds only dollars never waits for exchange rates:
    a sheet is taken when another currency is first asked about. That can take
    seconds, so the session's transaction is ended first, and its connection
    goes back to the pool: ask before writing anything.

    ``stale`` is True once a currency without a usable rate now was valued at
    the last one saved. A currency is only ever held after a conversion into
    it, and only made home at a rate, each of which saved it (``record``), so
    there is always one."""

    def __init__(self, db: Session, home: str):
        self._db = db
        self._saved: dict[str, Decimal] = {}
        self.home = home
        self.sheet: fx_rates.Sheet | None = None
        self.stale = False

    def checked(self, currency: str) -> Decimal:
        """One ``currency`` in ``home``, at rates that passed every check just
        now. Raises RateUnavailable without them."""
        return self._worth(currency, self._current)

    def worth(self, currency: str) -> Decimal:
        """The same for something the account already holds, which has to be
        valued whether or not there is a usable rate now."""
        return self._worth(currency, self._current_or_saved)

    def _worth(self, currency: str, per_dollar) -> Decimal:
        if currency == self.home:
            return Decimal(1)
        if self.sheet is None:
            self._db.rollback()
            self.sheet = fx_rates.current_sheet()
        return per_dollar(self.home) / per_dollar(currency)

    def _current(self, currency: str) -> Decimal:
        return self.sheet.rate(currency).per_dollar

    def _current_or_saved(self, currency: str) -> Decimal:
        try:
            return self._current(currency)
        except fx_rates.RateUnavailable:
            if currency not in self._saved:
                saved = _last_with(self._db, currency)
                if saved is None:
                    raise
                self._saved[currency] = saved.rate(currency).per_dollar
            self.stale = True
            return self._saved[currency]


def home_rates(db: Session, user_id: str) -> HomeRates:
    """HomeRates in the account's own home currency."""
    return HomeRates(db, (terms(db, user_id) or Terms()).home)
