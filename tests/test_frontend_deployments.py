# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The Research view's deployments panel (frontend/app.js) puts each stop
reason, session label and reason against a canary into words, and asks for as
much as the endpoints give. These are written out in the script, since the page
has no build step; these tests keep them equal to the backend's."""
import inspect
import re

from backend import main, schemas
from backend.services import canary, shadow_runs, strategy_deployments
from test_frontend_proposals import APP_JS, declaration


def _keys(name: str) -> list[str]:
    return re.findall(r"^  (\w+): '[^']+',$", declaration(name), re.M)


def test_every_stop_reason_is_put_into_words():
    reasons = {strategy_deployments.OWNER_STOPPED, strategy_deployments.APPROVAL_WITHDRAWN,
               strategy_deployments.CANARY_STARTED, strategy_deployments.MANDATE_EXPIRED,
               strategy_deployments.KEY_REVOKED,
               *strategy_deployments.DEMOTIONS}
    assert sorted(_keys("DEPLOYMENT_STOPS")) == sorted(reasons)


def test_every_session_label_is_put_into_words():
    assert sorted(_keys("SESSION_LABELS")) == sorted(shadow_runs.LABELS)


def test_every_reason_against_a_canary_is_put_into_words():
    source = inspect.getsource(canary) + inspect.getsource(strategy_deployments.canary_reasons)
    reasons = {a or b for a, b in re.findall(r'reasons\.add\("(\w+)"\)|\{"(\w+)"\}', source)}
    assert {"too_few_sessions", "mixed_currency", "shorting"} <= reasons
    assert sorted(_keys("CANARY_REASONS")) == sorted(reasons)


def test_the_canary_form_takes_as_much_as_the_endpoint():
    fields = schemas.CanaryRequestBody.model_json_schema()["properties"]
    assert declaration("CANARY_LIMITS").split("}")[0] == (
        f"{{ orders: {fields['max_orders_per_session']['maximum']}, days: {fields['days']['maximum']} ")


def test_the_panel_asks_for_as_many_rows_as_the_endpoints_give():
    paths = main.app.openapi()["paths"]
    for name, path in (("DEPLOYMENT_ROWS", "/api/research/strategy-deployments"),
                       ("SESSIONS_MAX", "/api/research/strategy-deployments/{deployment_id}/sessions")):
        [limit] = [p["schema"]["maximum"] for p in paths[path]["get"]["parameters"] if p["name"] == "limit"]
        (asked,) = re.findall(rf"^const {name} = (\d+);", APP_JS, re.M)
        assert int(asked) == limit, name
