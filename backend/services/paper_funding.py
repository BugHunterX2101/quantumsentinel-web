# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — which paper balances pay for a buy, and what a
conversion between two of them brings in (R7-B2-4, R7-B2-5).

A buy is paid in the currency its price is in. It takes that balance first
and converts only what is missing: from the home currency, then from the
other balances, the most valuable first (design review, section 3.6.1).

``plan`` and ``proceeds`` are arithmetic alone: whole millionths in and out,
and nothing read or written. Their rounding never favours the account: a
conversion gives no more than the rate pays for, and takes at least that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Mapping

from .fx_rates import RateUnavailable, Sheet


class SheetNeeded(Exception):
    """The buy needs a conversion and no rates were given. The caller takes a
    sheet outside any transaction and plans again."""


class InsufficientCash(Exception):
    """All the balances together do not pay for the buy. ``available`` is
    what they come to, in millionths of its currency."""

    def __init__(self, available: int):
        self.available = available
        super().__init__("insufficient available cash")


@dataclass(frozen=True)
class Funding:
    """``takes``: millionths each balance pays, by currency. ``bought``: how
    much of the price, in its own currency, each of the others' share buys."""
    takes: Mapping[str, int]
    bought: Mapping[str, int]

    @property
    def converted(self) -> int:
        return sum(self.bought.values())


def proceeds(amount: int, source: str, target: str, sheet: Sheet, spread: Decimal) -> int:
    """What ``amount`` millionths of ``source`` buy in millionths of
    ``target``, at ``plan``'s price. Raises RateUnavailable."""
    return math.floor(amount / _price(source, target, sheet, spread))


def _price(source: str, target: str, sheet: Sheet, spread: Decimal) -> Fraction:
    """What one unit of ``target`` costs in ``source``, spread included."""
    return Fraction(sheet.rate(source).per_dollar) / Fraction(sheet.rate(target).per_dollar) * (1 + Fraction(spread))


def plan(cost: int, currency: str, free: Mapping[str, int], sheet: Sheet | None,
         spread: Decimal, home: str) -> Funding:
    """How ``free`` (spendable millionths by currency) pays ``cost``
    millionths of ``currency``. A conversion costs ``spread`` of itself on
    top of the sheet's rate.

    Raises SheetNeeded when it takes a conversion and ``sheet`` is None,
    InsufficientCash, or RateUnavailable when a balance that has no usable
    rate now might have made up the difference."""
    own = min(cost, max(0, free.get(currency, 0)))
    takes = {currency: own} if own else {}
    others = {c: amount for c, amount in free.items() if c != currency and amount > 0}
    if own == cost:
        return Funding(takes, {})
    if not others:
        raise InsufficientCash(own)
    if sheet is None:
        raise SheetNeeded
    sheet.rate(currency)      # without one, nothing can be converted into it
    price: dict[str, Fraction] = {}      # of one unit of ``currency``, spread included
    unpriced = None
    for c in others:
        try:
            price[c] = _price(c, currency, sheet, spread)
        except RateUnavailable as exc:
            unpriced = exc
    missing, buys = cost - own, {}
    for c in sorted(price, key=lambda c: (c != home, -others[c] / price[c], c)):
        bought = min(missing, math.floor(others[c] / price[c]))
        if bought:
            takes[c], buys[c] = math.ceil(bought * price[c]), bought
            missing -= bought
    if missing:
        if unpriced is not None:
            raise unpriced
        raise InsufficientCash(cost - missing)
    return Funding(takes, buys)
