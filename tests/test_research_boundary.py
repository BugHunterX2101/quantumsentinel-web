# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Research code cannot reach trading or identity code.

A research job runs code on users' inputs (datasets, parameters, strategies)
in a job process; its worker records the outcome as qs_research_worker. The
code either of them can import is the closure of every import statement,
module-level or inside a function, starting from the worker and from the
job targets. None of it may be the API, the operator CLI, authentication,
trading, the paper broker, portfolios, integrations or Redis, so research
code can never call them, whatever input it is given. The strategy runtime's
jobs (R7-3b) run code of their own, held to the same boundary.
"""
import ast
import importlib
from pathlib import Path

import pytest

from backend.services import research_jobs

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = {
    "backend.main", "backend.manage", "backend.crypto.message_protocol",
    "backend.services.auth_service", "backend.services.trading_service", "backend.services.paper_broker",
    "backend.services.portfolio_service", "backend.services.order_security", "backend.services.order_entry",
    "backend.services.integration_service", "backend.services.redis_store", "backend.services.fx_sheets",
    "backend.services.paper_funding", "backend.services.paper_statement", "backend.services.paper_profit",
}
RESEARCH_TASKS = "backend.services.research_tasks"
# Modules whose finalizers or preparers a worker runs (research_jobs.JobKind
# finalize and prepare). The worker resolves them by name, so no import
# statement leads to them: each is a root of the closure below in its own right.
FINALIZERS = {"backend.services.experiment_registry", "backend.services.dataset_registry",
              "backend.services.strategy_registry", "backend.services.trial_matrix",
              "backend.services.strategy_validation", "backend.services.holdout_evaluation"}
# The strategy runtime's modules: the targets, preparers and finalizers of the
# runtime tier's kinds (research_jobs.RUNTIME), and of no other tier's.
RUNTIME = {"backend.services.shadow_runs"}


def _path(module: str) -> Path | None:
    base = ROOT / Path(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def _imports(module: str) -> set[str]:
    """Backend modules ``module`` imports anywhere in its source."""
    path = _path(module)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1])
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module
            found.add(target)
            # `from package import name` imports the submodule when there is one.
            found |= {f"{target}.{alias.name}" for alias in node.names if _path(f"{target}.{alias.name}")}
    return {name for name in found if name.split(".")[0] == "backend" and _path(name)}


def closure(*roots: str) -> dict[str, str | None]:
    """Every module reachable from ``roots``, each with the module that first imports it."""
    reached, todo = {root: None for root in roots}, list(roots)
    while todo:
        module = todo.pop()
        for imported in _imports(module):
            if imported not in reached:
                reached[imported] = module
                todo.append(imported)
    return reached


def _chain(reached: dict, module: str) -> str:
    chain = [module]
    while reached[chain[-1]] is not None:
        chain.append(reached[chain[-1]])
    return " <- ".join(chain)


def test_every_job_kind_runs_research_code():
    for name, kind in research_jobs.KINDS.items():
        runtime = kind.tier == research_jobs.RUNTIME
        targets, hooks = (RUNTIME, RUNTIME) if runtime else ({RESEARCH_TASKS}, FINALIZERS)
        module, _, attr = kind.target.partition(":")
        assert module in targets, name
        assert getattr(importlib.import_module(module), attr).__module__ == module, name
        for hook in (kind.finalize, kind.prepare):
            if hook is not None:
                assert hook.partition(":")[0] in hooks, name
                assert callable(getattr(importlib.import_module(hook.partition(":")[0]), hook.partition(":")[2]))


@pytest.mark.parametrize("root", ["backend.worker", RESEARCH_TASKS, *sorted(FINALIZERS), *sorted(RUNTIME)])
def test_research_code_cannot_reach_trading_or_identity(root):
    reached = closure(root)
    assert {_chain(reached, module) for module in FORBIDDEN & set(reached)} == set()


# Research code reads prices only from frozen datasets (services/market_data.py),
# which only the provider fetches. signal_engine also imports yfinance, for
# live quotes; research reaches it only for its pure feature extraction
# (strategy_signals._sba_series).
YFINANCE_IMPORTERS = {"backend.services.dataset_providers", "backend.services.signal_engine"}


def _imports_yfinance(module: str) -> bool:
    for node in ast.walk(ast.parse(_path(module).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "yfinance" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "yfinance":
            return True
    return False


def test_research_code_fetches_prices_only_through_the_dataset_provider():
    reached = closure("backend.worker", RESEARCH_TASKS, *sorted(FINALIZERS))
    assert {module for module in reached if _imports_yfinance(module)} == YFINANCE_IMPORTERS
    assert not RUNTIME & set(reached)
    assert _imports_yfinance("backend.main")  # the check sees function-level imports


def test_the_runtime_also_reads_live_quotes_and_nothing_else_from_yfinance():
    """A shadow session sizes its orders on bars from the dataset provider and
    notes the live quote of each one (services/live_quotes.py)."""
    reached = closure(*sorted(RUNTIME))
    assert ({module for module in reached if _imports_yfinance(module)}
            == YFINANCE_IMPORTERS | {"backend.services.live_quotes"})


def test_the_check_sees_every_kind_of_import():
    """Without these, the test above could pass by seeing nothing."""
    assert all(_path(module) for module in FORBIDDEN)
    assert "backend.services.order_entry" in _imports("backend.main")           # from .services import x
    assert "backend.services.walk_forward" in _imports(RESEARCH_TASKS)          # inside a function
    assert "backend.services.research_trials" in _imports(RESEARCH_TASKS)       # from . import x
    assert "backend.services.security_service" in closure("backend.worker")     # transitively
