# Additional terms under AGPL-3.0 section 7: see NOTICE
"""What the page signs (frontend/signing.js) is, to the letter, what the
backend checks the signature over. The script is run by Node.js, which every
CI machine has; the key itself, which only a browser makes, is not used."""
import json
import re
import shutil
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend import main, models, schemas
from backend.services import order_entry, order_security, signing_keys, strategy_mandates, trading_service

SCRIPT = Path(__file__).resolve().parent.parent / "frontend" / "signing.js"
APP_JS = (SCRIPT.parent / "app.js").read_text(encoding="utf-8")
INDEX = (SCRIPT.parent / "index.html").read_text(encoding="utf-8")


def run(expression: str, value):
    """The JavaScript ``expression`` of ``value``, with signing.js loaded."""
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    source = (f"{SCRIPT.read_text(encoding='utf-8')}\n"
              "let text = ''; process.stdin.on('data', (part) => { text += part; }).on('end', () => {\n"
              f"  const value = JSON.parse(text);\n"
              f"  Promise.resolve({expression}).then((found) => console.log(JSON.stringify(found))); }});")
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


def _mandate(**changes):
    """A request for a canary as the API shows it, and the text its server offers to sign."""
    asked = {"id": "request-1", "strategy_version_id": "version-1", "max_buy_value": 2000.5,
             "max_orders_per_session": 3, "days": 30}
    said = {"user_id": "user-1", "deployment_id": "request-1", "version_id": "version-1", "timestamp": 1798700000,
            "expires_at": 1798700000 + 30 * 86400}
    limits = {"price_unit": "GBp", "max_buy_value": Decimal("2000.500000"), "max_orders_per_session": 3,
              "scale": Decimal("0.0445500"), "home_currency": "USD", "home_rate": Decimal("1.3391")}
    said.update({k: v for k, v in changes.items() if k in said})
    limits.update({k: v for k, v in changes.items() if k in limits})
    return asked, strategy_mandates.statement(limits=strategy_mandates.Limits(**limits), **said)


@pytest.mark.parametrize("amount", ["2000.5", "0.01", "100000000", "1234567.891234", "0.000001"])
def test_a_mandate_is_written_as_the_backend_writes_it(amount):
    asked, text = _mandate(max_buy_value=Decimal(amount))
    asked["max_buy_value"] = float(Decimal(amount))
    assert run("orderSigning.mandateText('user-1', value[0], value[1])", [asked, json.loads(text)]) == text


# The page's own startCanary, with a server that offers value[1] for the request value[0].
START = """(async () => {
  const [request, statement, answer] = value; const signed = []; const sent = []; let asked = '';
  const state = { user: { user_id: 'user-1' } };
  const signingKeys = async () => ({ here: { id: 'key-1', private_key: 'private' } });
  const canaryRequestUrl = (r, step) => step;
  const api = async (path, opts) => (path === 'terms' ? { statement, currency: 'GBP' } : sent.push(JSON.parse(opts.body)));
  const confirmAction = async (title, said) => { asked = said; return answer; };
  orderSigning.sign = async (key, text) => { signed.push(text); return 'signature'; };
  const PRICE_SUBUNITS = new Set(['GBp']);
  const deploymentTime = (ms) => new Date(ms).toISOString(); const percentText = (v) => `${v * 100}%`;
  const moneyText = (v, unit) => `${v.toFixed(2)} ${unit}`; const toast = () => {}; const loadDeployments = () => {};
  CODE
  const said = await startCanary({ initial_capital: 100000 }, request).then(() => null, (err) => err.message);
  return { said, asked, signed, sent };
})()"""


def begin(asked, text, answer=True):
    parts = []
    for name in ("function canaryLimits(", "async function startCanary("):
        start = APP_JS.index(name)
        parts.append(APP_JS[start:APP_JS.index("\n}\n", start) + 3])
    return run(START.replace("CODE", "\n".join(parts)), [asked, text, answer])


def test_a_canary_s_mandate_is_shown_before_it_is_signed():
    asked, text = _mandate()
    done = begin(asked, text)
    assert done["said"] is None and done["signed"] == [text]
    assert done["sent"] == [{"statement": text, "key_id": "key-1", "signature": "signature"}]
    # 100,000 pence at 4.455% are 44.55 pounds.
    for shown in ("2000.50 GBP in one buy, 3 orders in a session, for 30 days", "4.455%", "44.55 GBP", "2027-01-30"):
        assert shown in done["asked"], done["asked"]
    done = begin(asked, text, answer=False)
    assert done["said"] is None and done["signed"] == done["sent"] == []


@pytest.mark.parametrize("change", [
    {"max_buy_value": Decimal(9000)}, {"max_orders_per_session": 50}, {"expires_at": 1798700000 + 31 * 86400},
    {"user_id": "user-2"}, {"deployment_id": "request-2"}, {"version_id": "version-2"}])
def test_a_mandate_for_something_else_than_was_asked_is_not_signed(change):
    done = begin(*_mandate(**change))
    assert done["said"].startswith("The server offered other terms than you asked for")
    assert done["asked"] == "" and done["signed"] == done["sent"] == []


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


# The page's own sendOrder, with a server that places an order once per
# Idempotency-Key, as the backend does. Each try is [what happens, seconds since the last].
SEND = """(async () => {
  let now = 1798700000; let made = 0; let what; const placed = new Map(); const sent = []; const said = [];
  const state = { user: { user_id: 'user-1' } };
  const serverSeconds = () => now;
  const newIdempotencyKey = () => `key-${++made}`;
  const orderRequest = async (order) => (SIGNED ? { ...order, order_id: `order-${made}`, expires_at: now + 120 } : order);
  const fail = (message, status) => { throw Object.assign(new Error(message), { status }); };
  const api = async (path, opts) => {
    if (what === 'refused at once') fail('Too many requests', 429);
    if (!opts.method) return [...placed.values()];
    const key = opts.headers['Idempotency-Key']; const order = JSON.parse(opts.body); sent.push(key);
    if (what === 'refused') fail('Too many requests', 429);
    if (what === 'never arrives') fail('Failed to fetch');
    if (what === 'in progress') fail('IN_PROGRESS', 409);
    if (what === 'closed market') fail('CLOSED_MARKET', 409);
    if (what === 'no price') fail('NO_PRICE', 503);
    if (!placed.has(key)) {
      if (order.expires_at <= now) fail('order envelope is expired', 400);
      placed.set(key, order);
    }
    if (what === 'answer lost') fail('Failed to fetch');
    if (what === 'broken answer') fail('Bad Gateway', 502);
    return placed.get(key);
  };
  CODE
  for (const [happens, later, quantity] of value) {
    what = happens; now += later;
    said.push(await sendOrder({ asset: 'AAPL', quantity }).then(({ again }) => (again ? 'placed earlier' : 'placed'), (err) => err.message));
    if (UNTIL_PLACED && said.at(-1).startsWith('placed')) break;
  }
  return { said, sent, orders: [...placed.values()].map((order) => order.quantity) };
})()"""


# What the backend answers, which test_the_refusals_are_the_backend_s holds it to.
ANSWERS = {"IN_PROGRESS": "an order with this Idempotency-Key is in progress",
           "CLOSED_MARKET": "Market orders need a live market; a limit or stop order can rest until it opens.",
           "NO_PRICE": "no current market price for AAPL; order not accepted"}


def submit(tries, signed=True, until_placed=False):
    start = APP_JS.index("// An order whose answer never came may have been placed.")
    code = APP_JS[start:APP_JS.index("document.getElementById('order-form').addEventListener('submit'", start)]
    source = SEND.replace("SIGNED", json.dumps(signed)).replace("UNTIL_PLACED", json.dumps(until_placed))
    for name, answer in ANSWERS.items():
        source = source.replace(name, answer)
    return run(source.replace("CODE", code), tries)


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("tries", [
    [["answer lost", 0, 1], ["ok", 5, 1]],
    [["broken answer", 0, 1], ["ok", 5, 1]],
    [["never arrives", 0, 1], ["ok", 5, 1]],
    [["in progress", 0, 1], ["ok", 5, 1]],
    [["answer lost", 0, 1], ["refused", 5, 1], ["refused at once", 5, 1], ["ok", 5, 1]],
    [["never arrives", 0, 1], ["refused", 5, 1], ["ok", 5, 1]],
    [["answer lost", 0, 1], ["answer lost", 200, 1], ["ok", 200, 1]],
    [["never arrives", 0, 1], ["ok", 200, 1]]])
def test_an_order_whose_answer_never_came_is_placed_once(tries, signed):
    done = submit(tries, signed, until_placed=True)
    assert done["orders"] == [1]
    assert done["said"][-1].startswith("placed")
    if sum(later for _, later, _ in tries) < 120:
        assert len(set(done["sent"])) == 1, "it was sent as another order"


def test_an_order_in_between_does_not_make_the_page_forget():
    done = submit([["answer lost", 0, 1], ["ok", 5, 2], ["refused at once", 5, 1], ["ok", 5, 1]])
    assert done["orders"] == [1, 2]
    assert done["said"][1:] == ["placed", done["said"][2], "placed earlier"]
    assert done["said"][2].startswith("Too many requests. It is not known whether")


def test_an_order_that_was_answered_is_over():
    """The same form again is another order, whatever the answer was."""
    done = submit([["ok", 0, 1], ["ok", 5, 1], ["refused", 5, 1], ["ok", 5, 1]])
    assert done["orders"] == [1, 1, 1] and len(set(done["sent"])) == 4
    assert done["said"] == ["placed", "placed", "Too many requests", "placed"]


@pytest.mark.parametrize("refusal", ["CLOSED_MARKET", "NO_PRICE"])
def test_an_order_that_was_refused_is_not_called_unknown(refusal):
    """However often it is tried. After an answer that never came it is."""
    happens = refusal.lower().replace("_", " ")
    done = submit([[happens, 0, 1], [happens, 5, 1], ["never arrives", 5, 1], [happens, 5, 1]])
    assert done["said"][:2] == [ANSWERS[refusal]] * 2 and len(set(done["sent"])) == 3
    assert all("It is not known whether the order was placed" in said for said in done["said"][2:])
    assert done["orders"] == []


def test_the_refusals_are_the_backend_s(monkeypatch, make_engine):
    db = sessionmaker(bind=make_engine())()
    user = models.User(email="refused@example.com", password_hash="x")
    db.add(user)
    db.commit()
    order = schemas.OrderRequest(asset="AAPL", side="buy", quantity=1)

    def answer(quote, key="refusal_12345"):  # gitleaks:allow - a made-up idempotency key
        monkeypatch.setattr(trading_service, "get_quote", quote)
        with pytest.raises(HTTPException) as refused:
            order_entry.submit(db, user.id, order, key)
        db.rollback()
        return refused.value.status_code, refused.value.detail

    def closed(_):
        raise trading_service.StaleMarketData("AAPL", 100.0, time.time() - 7200, 900, "USD")

    def missing(_):
        raise trading_service.MarketDataUnavailable("none")

    try:
        status, detail = answer(closed)
        assert status == 409 and detail.endswith(ANSWERS["CLOSED_MARKET"])     # it starts with how old the price is
        assert answer(missing) == (503, ANSWERS["NO_PRICE"])
        order_security.claim_idempotency(db, user.id, "refusal_12345",
                                         order_security.request_hash(order.model_dump(exclude={"signature"})), "o1")
        db.commit()
        assert answer(missing) == (409, ANSWERS["IN_PROGRESS"])
    finally:
        db.close()


def test_a_signature_that_may_still_count_is_not_replaced():
    """The server takes an order until its signature ends, and may need a moment more to place it."""
    done = submit([["never arrives", 0, 1], ["never arrives", 145, 1], ["ok", 10, 1]])
    assert done["sent"] == ["key-1", "key-1", "key-2"] and done["orders"] == [1]
