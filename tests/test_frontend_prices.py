# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The page prints a paper price in what it is counted in (frontend/app.js).
Units that are not currencies are written out in the script, since the page
has no build step; this keeps them equal to the backend's."""
import re

from test_frontend_proposals import declaration

from backend.services import fx_rates


def test_the_units_that_are_no_currency_are_the_backend_s():
    """The browser takes any other unit for a currency code, and GBp for GBP."""
    listed = re.findall(r"'(\w+)'", declaration("PRICE_SUBUNITS"))
    assert sorted(listed) == sorted(spelled for spelled, unit in fx_rates.UNITS.items() if spelled != unit.currency)
