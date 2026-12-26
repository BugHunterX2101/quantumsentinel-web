# Additional terms under AGPL-3.0 section 7: see NOTICE
"""services/paper_funding (R7-B2-4): which balances pay for a buy."""
import math
import random
from decimal import Decimal
from fractions import Fraction

import pytest
from currency_helpers import PER_DOLLAR, sheet

from backend.services import fx_rates
from backend.services.paper_funding import InsufficientCash, SheetNeeded, plan

MILLION = 1_000_000
SPREAD = Decimal("0.0003")


def pay(cost, currency, free, rates=None, spread=SPREAD, home="USD"):
    funding = plan(cost, currency, free, rates, spread, home)
    return dict(funding.takes), funding.converted


class TestWhichBalancePays:
    def test_its_own_balance_pays_first_and_needs_no_rate(self):
        assert pay(300, "JPY", {"USD": 10**9, "JPY": 300}) == ({"JPY": 300}, 0)

    def test_only_what_is_missing_is_converted(self):
        """200 of 500 yen are there. The other 300 cost 2 dollars and 0.0006
        of spread."""
        takes, converted = pay(500 * MILLION, "JPY", {"USD": 10 * MILLION, "JPY": 200 * MILLION}, sheet())
        assert (takes, converted) == ({"JPY": 200 * MILLION, "USD": 2_000_600}, 300 * MILLION)

    def test_the_home_currency_goes_before_a_larger_balance(self):
        takes, _ = pay(150 * MILLION, "JPY", {"EUR": 900 * MILLION, "USD": 5 * MILLION}, sheet())
        assert set(takes) == {"USD"}

    def test_then_the_most_valuable_first_whatever_its_number(self):
        """40,000 yen are 267 dollars; 300 euros are 333."""
        free = {"USD": 0, "JPY": 40_000 * MILLION, "EUR": 300 * MILLION}
        takes, _ = pay(8 * MILLION, "GBP", free, sheet())
        assert set(takes) == {"EUR"}

    def test_each_is_used_up_before_the_next(self):
        """Without a spread, 1 dollar is 150 yen, 9 euros 1,500 and 850
        rupees 1,500. The last 600 yen come out of the rupees."""
        free = {"USD": 1 * MILLION, "EUR": 9 * MILLION, "INR": 850 * MILLION}
        takes, _ = pay(2_250 * MILLION, "JPY", free, sheet(), spread=Decimal(0))
        assert takes == {"USD": 1 * MILLION, "EUR": 9 * MILLION, "INR": 340 * MILLION}

    def test_a_buy_in_the_home_currency_converts_back(self):
        takes, converted = pay(4 * MILLION, "USD", {"USD": 1 * MILLION, "JPY": 10**12}, sheet())
        assert (takes, converted) == ({"USD": 1 * MILLION, "JPY": 450_135_000}, 3 * MILLION)

    def test_the_home_currency_need_not_be_the_dollar(self):
        takes, _ = pay(150 * MILLION, "JPY", {"USD": 10**12, "EUR": 5 * MILLION}, sheet(), home="EUR")
        assert set(takes) == {"EUR"}

    def test_what_costs_nothing_takes_nothing(self):
        assert pay(0, "JPY", {"USD": 5}) == ({}, 0)
        assert pay(0, "JPY", {}) == ({}, 0)


class TestRefusals:
    def test_no_sheet_is_asked_for_when_nothing_could_be_converted(self):
        for free in ({"JPY": 7}, {"JPY": 7, "USD": 0}, {"JPY": 7, "USD": -3}):
            with pytest.raises(InsufficientCash) as short:
                pay(8, "JPY", free)
            assert short.value.available == 7

    def test_a_conversion_asks_for_a_sheet(self):
        with pytest.raises(SheetNeeded):
            pay(8, "JPY", {"JPY": 7, "USD": 1})

    def test_too_little_says_what_it_all_comes_to(self):
        """One dollar buys 149.955... yen at a spread of 0.03%."""
        with pytest.raises(InsufficientCash) as short:
            pay(500 * MILLION, "JPY", {"JPY": 200 * MILLION, "USD": MILLION}, sheet())
        assert short.value.available == 200 * MILLION + math.floor(Fraction(150 * MILLION) / Fraction("1.0003"))

    def test_the_order_s_own_currency_needs_a_rate(self):
        with pytest.raises(fx_rates.RateUnavailable, match="JPY"):
            pay(8, "JPY", {"USD": 100}, sheet(JPY=None))

    def test_a_balance_without_a_rate_is_passed_over_if_the_others_do(self):
        takes, _ = pay(MILLION, "JPY", {"USD": MILLION, "EUR": 10**12}, sheet(EUR=None))
        assert set(takes) == {"USD"}

    def test_and_is_the_reason_if_they_do_not(self):
        """The money may well be there, so it is not called insufficient."""
        with pytest.raises(fx_rates.RateUnavailable, match="EUR"):
            pay(200 * MILLION, "JPY", {"USD": MILLION, "EUR": 10**12}, sheet(EUR=None))


def test_random_plans_take_exactly_what_the_rates_say():
    """Against the definition, in exact fractions: nothing is overdrawn, the
    order of the balances is kept, each conversion is rounded once and never
    in the account's favour, and a refusal means the money is not there."""
    rng = random.Random(20261225)
    names = ["USD", *PER_DOLLAR]
    seen = {"own": 0, "converted": 0, "several": 0, "short": 0}
    for _ in range(4_000):
        per_dollar = {c: Decimal(str(round(float(p) * rng.uniform(0.5, 2), 6))) for c, p in PER_DOLLAR.items()}
        rates = sheet(**per_dollar)
        spread = rng.choice([Decimal(0), SPREAD, Decimal("0.0137")])
        free = {c: rng.choice([0, rng.randrange(1, 50), rng.randrange(10**4, 10**9), rng.randrange(10**9, 10**12)])
                for c in rng.sample(names, rng.randint(1, 5))}
        currency, home = rng.choice(names), rng.choice(names)

        def price(c):
            return (Fraction(rates.rate(c).per_dollar) / Fraction(rates.rate(currency).per_dollar)
                    * (1 + Fraction(spread)))

        others = [c for c in free if c != currency and free[c]]
        most = free.get(currency, 0) + sum(math.floor(free[c] / price(c)) for c in others)
        # Often nearly all of it, or a little more than there is.
        cost = rng.choice([1, rng.randrange(1, 10**6), rng.randrange(10**6, 10**11),
                           max(1, most + rng.randint(-3, 3)), max(1, int(most * rng.uniform(0.5, 1)))])
        own = min(cost, free.get(currency, 0))
        try:
            takes, converted = pay(cost, currency, free, rates, spread, home)
        except InsufficientCash as short:
            assert most == short.available < cost
            seen["short"] += 1
            continue
        assert most >= cost
        assert takes.get(currency, 0) == own and converted == cost - own
        assert all(0 < amount <= free[c] for c, amount in takes.items())
        used = [c for c in takes if c != currency]
        ranked = sorted(others, key=lambda c: (c != home, -free[c] / price(c), c))
        missing = converted
        for c in ranked:                    # the definition, one balance after another
            bought = min(missing, math.floor(free[c] / price(c)))
            missing -= bought
            assert takes.get(c, 0) == math.ceil(bought * price(c))
            assert takes.get(c, 0) >= bought * price(c)
        assert missing == 0
        seen["own" if not used else "converted" if len(used) == 1 else "several"] += 1
    assert min(seen.values()) > 200, seen
