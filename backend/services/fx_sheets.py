# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — exchange rate sheets kept for the paper account, and what
its currencies are worth in its home currency (R7-B2-4).

fx_rates.py takes a sheet and checks it. Here one is saved when money moves
at it (``record``), and used to value what an account holds (``HomeRates``).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from .. import models
from . import fx_rates

# What an account's totals, limits and profit are counted in.
HOME = "USD"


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
    """What each currency is worth in HOME, for one request.

    An account that holds only HOME never waits for exchange rates: a sheet
    is taken when another currency is first asked about. That can take
    seconds, so the session's transaction is ended first, and its connection
    goes back to the pool: ask before writing anything.

    ``stale`` is True once a currency without a usable rate now was valued at
    the last one saved. A currency is only ever held after a conversion into
    it, which saved its rate, so there is always one."""

    def __init__(self, db: Session):
        self._db = db
        self._saved: dict[str, Decimal] = {}
        self.sheet: fx_rates.Sheet | None = None
        self.stale = False

    def checked(self, currency: str) -> Decimal:
        """One ``currency`` in HOME, at a rate that passed every check just
        now. Raises RateUnavailable without one."""
        if currency == HOME:
            return Decimal(1)
        if self.sheet is None:
            self._db.rollback()
            self.sheet = fx_rates.current_sheet()
        return self.sheet.convert(Decimal(1), currency, HOME)

    def worth(self, currency: str) -> Decimal:
        """The same for something the account already holds, which has to be
        valued whether or not there is a usable rate now."""
        try:
            return self.checked(currency)
        except fx_rates.RateUnavailable:
            if currency not in self._saved:
                saved = _last_with(self._db, currency)
                if saved is None:
                    raise
                self._saved[currency] = saved.convert(Decimal(1), currency, HOME)
            self.stale = True
            return self._saved[currency]
