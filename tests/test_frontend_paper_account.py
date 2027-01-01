# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The paper account's screens (frontend/app.js) offer the currencies and the
choices the backend takes. They are written out in the page, since it has no
build step; these tests keep them equal to the backend's."""
import re
import typing
from pathlib import Path

from test_frontend_proposals import APP_JS, declaration

from backend import schemas
from backend.services import fx_rates

INDEX = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")


def options(select_id: str) -> list[str]:
    return re.findall(r'<option value="([^"]*)"', re.search(rf'<select id="{select_id}">.*?</select>', INDEX, re.S)[0])


def test_the_currencies_are_the_ones_an_account_can_hold():
    assert tuple(re.findall(r"'([A-Z]{3})'", declaration("PAPER_CURRENCIES"))) == fx_rates.CURRENCIES


def test_the_choices_after_a_sale_are_the_api_s():
    after_sale = schemas.PaperAccountSettings.model_fields["after_sale"]
    assert options("paper-after-sale") == list(typing.get_args(after_sale.annotation))


def test_the_spread_field_takes_what_the_api_takes():
    """In percent: the API's fraction has six decimals, so the field has four."""
    (field,) = re.findall(r'<input type="number" id="paper-spread"[^>]*>', INDEX)
    limits = {type(m).__name__: m for m in schemas.PaperAccountSettings.model_fields["fx_spread"].metadata}
    assert float(re.search(r'max="([^"]*)"', field)[1]) == float(limits["Le"].le) * 100
    assert float(re.search(r'min="([^"]*)"', field)[1]) == float(limits["Ge"].ge)
    assert re.search(r'step="([^"]*)"', field)[1] == "0.0001"


def test_the_requests_name_the_api_s_fields():
    start = APP_JS.index("document.getElementById('paper-settings-form').addEventListener('submit'")
    settings = APP_JS[start:APP_JS.index("\n});", start)]
    for field in schemas.PaperAccountSettings.model_fields:
        assert re.search(rf"\b{field}: ", settings), f"the settings form does not send {field}"
    start = APP_JS.index("document.getElementById('convert-form').addEventListener('submit'")
    conversion = APP_JS[start:APP_JS.index("\n});", start)]
    for field in schemas.ConversionRequest.model_fields:
        assert re.search(rf"\b{field}: ", conversion), f"the conversion form does not send {field}"


def test_every_element_the_script_asks_for_by_name_is_in_the_page():
    """A misspelt id stops the whole script where it is used."""
    start = APP_JS.index("// ── Paper account in its currencies")
    screens = APP_JS[start:APP_JS.index("document.getElementById('portfolio-export')", start)]
    for name in set(re.findall(r"getElementById\('([\w-]+)'\)|showOutcome\('([\w-]+)'", screens)):
        assert f'id="{"".join(name)}"' in INDEX, name
