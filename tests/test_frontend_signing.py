# Additional terms under AGPL-3.0 section 7: see NOTICE
"""What the page signs (frontend/signing.js) is, to the letter, what the
backend checks the signature over. The script is run by Node.js, which every
CI machine has; the key itself, which only a browser makes, is not used."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.services import order_security, signing_keys

SCRIPT = Path(__file__).resolve().parent.parent / "frontend" / "signing.js"
APP_JS = (SCRIPT.parent / "app.js").read_text(encoding="utf-8")
INDEX = (SCRIPT.parent / "index.html").read_text(encoding="utf-8")


def run(expression: str, value):
    """The JavaScript ``expression`` of ``value``, with signing.js loaded."""
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    source = (f"{SCRIPT.read_text(encoding='utf-8')}\n"
              "let text = ''; process.stdin.on('data', (part) => { text += part; }).on('end', () => {\n"
              f"  const value = JSON.parse(text); console.log(JSON.stringify({expression})); }});")
    done = subprocess.run(["node", "-e", source], input=json.dumps(value), capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_number_is_written_as_the_backend_writes_it():
    numbers = [0.0, 1.0, 10.0, 100.0, 0.5, 225.5, 0.1 + 0.2, 1 / 3, 1e-7, 1.5e-9, 5e-324, 0.0001, 123456.789, 999999.9999,
               1e6, 1e15, 1e16, 2.5e17, 1e21, 1.2345e22, 1.7976931348623157e308, 2.0 ** 53, 4.35, 1.005, 0.000123]
    # The rest are spread over every size a price or a quantity can have.
    numbers += [n * 10.0 ** e for n in (1.1, 3.0, 7.77, 9.999999999999998) for e in range(-12, 24)]
    assert run("value.map(orderSigning.decimalText)", numbers) == [order_security._decimal(n) for n in numbers]
    assert run("orderSigning.decimalText(value)", None) is None


@pytest.mark.parametrize("order", [
    {"asset": "AAPL", "side": "buy", "quantity": 1, "order_type": "market", "limit_price": None, "stop_price": None,
     "time_in_force": "day"},
    {"asset": "reliance.ns", "side": "sell", "quantity": 0.0001, "order_type": "stop_limit", "limit_price": 2911.55,
     "stop_price": 2900, "time_in_force": "gtc"}])
def test_an_order_is_written_as_the_backend_writes_it(order):
    envelope = {"order_id": "7b0a", "timestamp": 1798700000, "expires_at": 1798700120, "nonce": "ab" * 24}
    assert run("orderSigning.orderText('user-1', value[0], value[1])", [order, envelope]) == \
        order_security.canonical_order(user_id="user-1", **envelope, **order)


def test_an_enrolment_is_written_as_the_backend_writes_it():
    assert run("orderSigning.enrolmentText(...value)", ["user-1", "ab" * 32, 1798700000]) == \
        signing_keys.statement("user-1", "ab" * 32, 1798700000)


def test_the_screen_s_elements_are_in_the_page():
    start = APP_JS.index("// ── The user's own signing keys")
    screen = APP_JS[start:APP_JS.index("async function rotateKeys", start)]
    names = {a or b for a, b in re.findall(r"getElementById\('([\w-]+)'\)|showOutcome\('([\w-]+)'", screen)}
    assert len(names) >= 6
    for name in names:
        assert f'id="{name}"' in INDEX, name
    assert INDEX.index("/assets/signing.js") < INDEX.index("/assets/app.js")


def test_the_page_learns_whether_an_order_needs_its_signature(monkeypatch):
    http = TestClient(main.app)
    for environment, needed in (("development", False), ("production", True)):
        monkeypatch.setattr(order_security, "ENVIRONMENT", environment)
        assert http.get("/api/meta").json()["orders_need_client_signature"] is needed
    assert "state.meta?.orders_need_client_signature" in APP_JS
