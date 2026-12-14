# Additional terms under AGPL-3.0 section 7: see NOTICE
"""The Research view's proposal accept form (frontend/app.js) offers the
choices the strategy DSL knows. They are written out in the script, since the
page has no build step; these tests keep them equal to the backend's."""
import re
import typing
from pathlib import Path

from backend import schemas
from backend.services import dataset_providers, strategy_spec

APP_JS = (Path(__file__).resolve().parent.parent / "frontend" / "app.js").read_text(encoding="utf-8")


def declaration(name: str) -> str:
    match = re.search(rf"^const {name} = (.*?);$", APP_JS, re.S | re.M)
    assert match, f"{name} is not declared in app.js"
    return match.group(1)


def test_families_are_the_dataset_families():
    assert re.findall(r"'([A-Z_]+)'", declaration("PROPOSAL_FAMILIES")) == sorted(dataset_providers.FAMILIES)


def test_sizing_methods_and_their_fields_are_the_dsl_sizings():
    offered = re.findall(r"\['(\w+)', '[^']*', '(\w+)'", declaration("PROPOSAL_SIZING"))
    sizings = typing.get_args(typing.get_args(strategy_spec.Sizing)[0])
    expected = []
    for model in sizings:
        (method,) = typing.get_args(model.model_fields["method"].annotation)
        (field,) = [name for name in model.model_fields if name != "method"]
        expected.append((method, field))
    assert sorted(offered) == sorted(expected)


def test_cost_models_are_the_dsl_cost_models():
    offered = re.findall(r"\['(\w+)', '[^']*'\]", declaration("PROPOSAL_COST_MODELS"))
    expected = typing.get_args(strategy_spec.StrategySpec.model_fields["cost_model"].annotation)
    assert sorted(offered) == sorted(expected)


def test_the_accept_body_names_every_field_of_the_request():
    start = APP_JS.index("function proposalAcceptForm(")
    form = APP_JS[start:APP_JS.index("\n}\n", start)]
    for field in [*schemas.ProposalAcceptRequest.model_fields, *strategy_spec.RiskLimits.model_fields]:
        assert re.search(rf"\b{field}: ", form), f"the accept body does not send {field}"
