# Additional terms under AGPL-3.0 section 7: see NOTICE
"""QuantumSentinel — research computations run by the job worker.

Each task takes the validated request parameters and returns a
``TaskOutput``: the result shown to the user, the metadata for its audit
event, and the research trials it evaluated. Tasks never touch the database;
the worker process records trials, persists rows and writes the audit event
after a task succeeds (see research_jobs.complete).

A task reports a problem with its input or data by raising ``TaskError``
with the HTTP-style status the synchronous endpoint used to return; any other
exception becomes a generic failure, so internal details never reach users.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import numpy as np

from .. import schemas
from . import market_data, research_trials

log = logging.getLogger(__name__)


# A shadow session refused because the version's spec cannot run as asked:
# design review decision 7 demotes its deployment at once (shadow_scheduler).
RUN_ERROR = "run_error"
# One refused because the session before it is not reproduced by what it
# recorded (shadow_runs._replay), on which the decision demotes as well.
NOT_REPRODUCIBLE = "not_reproducible"
# One refused because its snapshot restates a final close that the session
# before it ran on (shadow_runs._restated), on which the decision demotes too.
BAR_RESTATED = "bar_restated"


class TaskError(Exception):
    """A user-facing failure: ``status_code`` and a safe ``detail`` message,
    and ``error_code`` where the status does not say enough (RUN_ERROR,
    NOT_REPRODUCIBLE, BAR_RESTATED), which the failed job keeps
    (research_jobs.fail)."""

    def __init__(self, status_code: int, detail: str, error_code: str | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code


@dataclass
class TrialRecord:
    family: str
    configs: list[dict]
    source: str


@dataclass
class TaskOutput:
    result: dict
    audit: dict
    trials: TrialRecord | None = None


# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------

def uses_market_data(task):
    """Run ``task`` in a market-data session (market_data.session): prices come
    from the datasets the request names, or else from a snapshot taken now.
    The result's ``market_data`` says which; the worker registers the snapshot
    and names its datasets (dataset_registry.record_market_data)."""
    @functools.wraps(task)
    def run(params: dict, *prepared) -> TaskOutput:
        with market_data.session(params.get("dataset_ids")) as data:
            output = task(params, *prepared)
        return TaskOutput({**output.result, "market_data": data.record()}, output.audit, output.trials)
    run.uses_market_data = True
    return run


def fetch_return_matrix(assets: list[str], period: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fetch and align multi-asset return and price matrices.

    Returns (return_matrix T×N, price_matrix T×N, valid_asset_names).
    """
    import pandas as pd

    data = market_data.download(assets, period)
    if data is None or data.empty:
        raise ValueError("Failed to download market data")

    close_frames = {}
    for ticker in assets:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                s = data["Close"][ticker].dropna()
            else:
                s = data["Close"].dropna()
            if len(s) > 50:
                close_frames[ticker] = s
        except (KeyError, TypeError):
            continue

    if len(close_frames) < 4:
        raise ValueError(f"Only {len(close_frames)} assets had sufficient data")

    # Align on common index
    df = pd.DataFrame(close_frames).dropna()
    if len(df) < 60:
        raise ValueError(f"Only {len(df)} common trading days — need ≥ 60")

    price_matrix = df.to_numpy(dtype=float)
    return_matrix = np.diff(price_matrix, axis=0) / np.maximum(price_matrix[:-1], 1e-9)
    valid_names = list(df.columns)

    return return_matrix, price_matrix[1:], valid_names


def fetch_single_asset(asset: str, period: str) -> tuple[np.ndarray, np.ndarray]:
    """Fetch returns and prices for a single asset."""
    data = market_data.download(asset, period)
    if data is None or data.empty:
        raise ValueError(f"Could not fetch data for {asset}")
    close = data["Close"].dropna()
    if len(close) < 60:
        raise ValueError(f"Only {len(close)} trading days for {asset}")
    # For a single-ticker download, data["Close"] is a 1-column DataFrame
    # (yf.download's layout, which market_data keeps), not a Series — to_numpy() on it
    # yields shape (T, 1). np.diff() on that diffs along the trivial size-1
    # axis instead of along time, producing a shape that can never broadcast
    # against prices[:-1]. reshape(-1) is a no-op for an already-1-D Series
    # and flattens a (T, 1) DataFrame correctly.
    prices = close.to_numpy(dtype=float).reshape(-1)
    returns = np.diff(prices) / np.maximum(prices[:-1], 1e-9)
    return returns, prices


# --------------------------------------------------------------------------
# Backtests and validation
# --------------------------------------------------------------------------

@uses_market_data
def ma_backtest(params: dict) -> TaskOutput:
    """The dashboard's moving-average backtest (persisted as a Backtest row)."""
    from . import backtest_service
    req = schemas.BacktestRequest.model_validate(params)
    try:
        result = backtest_service.run_moving_average_backtest(
            req.asset, req.fast_window, req.slow_window, req.period
        )
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc
    trials = TrialRecord(
        research_trials.family_hash("ma_crossover", [req.asset]),
        [{"fast_window": req.fast_window, "slow_window": req.slow_window,
          "period": req.period, "execution_preset": "retail"}],
        "backtest")
    audit = {"asset": req.asset, "period": req.period, "total_return": result["total_return"]}
    return TaskOutput(result, audit, trials)


@uses_market_data
def advanced_backtest(params: dict) -> TaskOutput:
    """Advanced backtester with realistic execution costs, multiple strategies,
    and comprehensive risk metrics."""
    from .backtest_service import (
        BacktestConfig, BacktestEngine, StrategyConfig, StrategyType,
    )
    from .execution_model import (
        zero_cost_config, retail_config, institutional_config,
        PositionSizer, SizingMethod,
    )
    req = schemas.AdvancedBacktestRequest.model_validate(params)

    exec_map = {"zero_cost": zero_cost_config, "retail": retail_config,
                "institutional": institutional_config}
    exec_config = exec_map.get(req.execution_preset, retail_config)()
    exec_config.allow_short_selling = req.allow_short_selling
    exec_config.leverage_limit = req.max_leverage

    sizing_map = {
        "fixed_fractional": SizingMethod.FIXED_FRACTIONAL,
        "volatility_target": SizingMethod.VOLATILITY_TARGET,
        "kelly": SizingMethod.KELLY,
        "equal_weight": SizingMethod.EQUAL_WEIGHT,
    }
    exec_config.sizer = PositionSizer(
        method=sizing_map.get(req.sizing_method, SizingMethod.FIXED_FRACTIONAL),
        risk_per_trade=req.risk_per_trade,
        max_position_pct=req.max_position_pct,
        max_leverage=req.max_leverage,
    )

    strategy_map = {
        "ma_crossover": StrategyType.MA_CROSSOVER,
        "sba_signal": StrategyType.SBA_SIGNAL,
        "momentum": StrategyType.MOMENTUM,
        "mean_reversion": StrategyType.MEAN_REVERSION,
    }

    config = BacktestConfig(
        assets=req.assets,
        period=req.period,
        initial_capital=req.initial_capital,
        strategy=StrategyConfig(
            strategy_type=strategy_map.get(req.strategy_type, StrategyType.MA_CROSSOVER),
            fast_window=req.fast_window,
            slow_window=req.slow_window,
        ),
        execution=exec_config,
        benchmark=req.benchmark,
    )

    try:
        engine = BacktestEngine(config)
        result = engine.run()
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc
    except Exception as exc:
        log.exception("Advanced backtest failed")
        raise TaskError(500, "Backtest failed") from exc

    trials = TrialRecord(research_trials.family_hash(config.strategy.strategy_type, req.assets),
                         [req.model_dump(exclude={"dataset_ids"})], "backtest")
    audit = {"assets": req.assets, "strategy": req.strategy_type, "period": req.period}
    return TaskOutput(result, audit, trials)


@uses_market_data
def walk_forward(params: dict) -> TaskOutput:
    """Walk-forward validation with rolling/expanding windows and
    out-of-sample performance aggregation."""
    from .walk_forward import WalkForwardConfig, WalkForwardEngine
    from .backtest_service import StrategyConfig
    from .execution_model import retail_config, institutional_config, zero_cost_config
    req = schemas.WalkForwardRequest.model_validate(params)

    exec_map = {"zero_cost": zero_cost_config, "retail": retail_config,
                "institutional": institutional_config}
    exec_cfg = exec_map.get(req.execution_preset, retail_config)()

    config = WalkForwardConfig(
        assets=req.assets,
        window_type=req.window_type,
        train_years=req.train_years,
        test_years=req.test_years,
        total_years=req.total_years,
        strategy=StrategyConfig(fast_window=req.fast_window,
                                slow_window=req.slow_window),
        execution=exec_cfg,
        optimize_parameters=req.optimize_parameters,
    )

    try:
        engine = WalkForwardEngine(config)
        result = engine.run()
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc
    except Exception as exc:
        log.exception("Walk-forward validation failed")
        raise TaskError(500, "Walk-forward failed") from exc

    # Every parameter set the in-sample search evaluated is a trial.
    common = {"window_type": req.window_type, "train_years": req.train_years,
              "test_years": req.test_years, "total_years": req.total_years,
              "execution_preset": req.execution_preset}
    trials = TrialRecord(research_trials.family_hash("ma_crossover", req.assets),
                         [{**common, **g} for g in result["parameter_grid"]], "walk_forward")
    audit = {"assets": req.assets, "window_type": req.window_type,
             "n_folds": result.get("n_folds", 0)}
    return TaskOutput(result, audit, trials)


@uses_market_data
def event_backtest(params: dict) -> TaskOutput:
    """Event-driven backtest with 1-bar execution delay, realistic commissions,
    bid/ask spread, slippage, and borrow costs."""
    from . import historical_data
    from .event_simulator import run_event_backtest
    req = schemas.EventBacktestRequest.model_validate(params)

    try:
        raw = market_data.download(req.assets, req.period)
        if raw is None or raw.empty:
            raise TaskError(422, "Failed to download market data")

        # Bar i is the same date for every ticker (not merely the i-th bar
        # each happened to have).
        panel = historical_data.aligned_panel(raw, req.assets, min_rows=60)
        if not panel.tickers or len(panel) < 60:
            raise TaskError(422, "No tickers had sufficient data")
        price_data: dict[str, np.ndarray] = {
            t: panel.close[t].to_numpy(dtype=float) for t in panel.tickers
        }
    except TaskError:
        raise
    except Exception as exc:
        raise TaskError(422, str(exc)) from exc

    strategy_params = {
        "fast": req.fast_window, "slow": req.slow_window,
        "lookback": 60, "n_long": 3, "n_short": 3,
    }

    try:
        result = run_event_backtest(
            tickers=list(price_data.keys()),
            price_data=price_data,
            strategy_name=req.strategy,
            strategy_params=strategy_params,
            initial_capital=req.initial_capital,
            cost_model_name=req.cost_model,
            allow_short=req.allow_short,
            sizing_method=req.sizing_method,
        )
    except Exception as exc:
        log.exception("Event backtest failed")
        raise TaskError(500, "Event backtest failed") from exc

    trials = TrialRecord(research_trials.family_hash(f"event:{req.strategy}", req.assets),
                         [req.model_dump(exclude={"dataset_ids"})], "event_backtest")
    audit = {"n_assets": len(price_data), "strategy": req.strategy, "cost_model": req.cost_model}
    return TaskOutput(result, audit, trials)


# Sessions on which every symbol of a strategy's universe must have a price.
STRATEGY_MIN_SESSIONS = 60


def strategy_trial_config(req: schemas.StrategyBacktestJob) -> dict:
    """The trial a strategy backtest counts as, in its template's family: the
    version, which fixes the symbols and every parameter, with the period and
    capital it ran on. The datasets are not part of it: running the same
    version again on other data is the same trial."""
    return {"strategy_version_id": req.strategy_version_id, "period": req.period,
            "initial_capital": req.initial_capital}


def _strategy_panel(symbols: list[str], period: str):
    """A strategy universe's closes over the trailing ``period``, aligned on
    the sessions where every symbol has a price."""
    try:
        raw = market_data.download(symbols, period)
    except market_data.MarketDataError as exc:
        raise TaskError(422, str(exc)) from exc
    return _aligned_strategy_panel(raw, symbols)


def _aligned_strategy_panel(raw, symbols: list[str]):
    """``raw`` (market_data.download's frame) aligned on the sessions where
    every symbol has a price, refused if too short to run a strategy on."""
    from . import historical_data
    panel = historical_data.aligned_panel(raw, symbols, min_rows=STRATEGY_MIN_SESSIONS)
    missing = [s for s in symbols if s not in panel.tickers]
    if missing:
        raise TaskError(422, f"Fewer than {STRATEGY_MIN_SESSIONS} sessions of prices in the period for "
                             f"{', '.join(missing)}")
    if len(panel) < STRATEGY_MIN_SESSIONS:
        raise TaskError(422, f"Only {len(panel)} sessions in the period have a price for every symbol; "
                             f"at least {STRATEGY_MIN_SESSIONS} are needed")
    return panel


def _run_strategy(compiled, panel, initial_capital: float, cost_multiplier_centi: int = 100) -> dict:
    """One run of a compiled strategy version on a panel of its universe, as
    every strategy job runs it: with its full, unrounded daily returns (and
    its costs as declared unless a multiplier is given)."""
    from . import strategy_spec
    try:
        return compiled.run({s: panel.close[s].to_numpy(dtype=float) for s in compiled.tickers},
                            initial_capital, full_returns=True, risk_metrics=True,
                            cost_multiplier_centi=cost_multiplier_centi)
    except strategy_spec.StrategySpecError as exc:
        raise TaskError(422, str(exc)) from exc


@uses_market_data
def strategy_backtest(params: dict, prepared: dict) -> TaskOutput:
    """Backtest a strategy version on its universe's prices with the event
    engine. The worker loads the version's spec for the job's user
    (strategy_registry.backtest_inputs) and passes it as ``prepared``; the
    job's params only name it. The result carries what the run measured
    (research_trials.evaluation_metrics), which the worker records as an
    evaluation of the trial once it accepts the result
    (strategy_registry.finalize_backtest_job)."""
    from . import strategy_spec, validation_policy
    req = schemas.StrategyBacktestJob.model_validate(params)
    spec = strategy_spec.parse(prepared["spec"])
    if strategy_spec.version_id(spec) != req.strategy_version_id:
        raise TaskError(500, "The research job was given another strategy than the one it names")
    compiled = strategy_spec.compile_spec(spec)
    panel = _strategy_panel(list(compiled.tickers), req.period)
    result = _run_strategy(compiled, panel, req.initial_capital)
    evaluation = research_trials.evaluation_metrics(result.pop("returns"))
    dates = panel.date_strings()
    result = {**result, "strategy_version_id": req.strategy_version_id, "family": spec.universe.family,
              "period": req.period, "sessions": {"first": dates[0], "last": dates[-1], "count": len(dates)},
              "evaluation": evaluation,
              # What the validation policy's risk gate says of this run; the
              # validation job, not this backtest, decides eligibility.
              "risk_check": validation_policy.risk_gate(spec.risk_limits, result["risk"],
                                                        validation_policy.CURRENT_POLICY)}
    trials = TrialRecord(research_trials.family_hash(spec.signal.template, spec.universe.symbols),
                         [strategy_trial_config(req)], "strategy_backtest")
    audit = {"strategy_version_id": req.strategy_version_id, "period": req.period, **evaluation}
    return TaskOutput(result, audit, trials)


@uses_market_data
def validation_matrix(params: dict, prepared: dict) -> TaskOutput:
    """Re-run every strategy version evaluated in the candidate's family on
    the candidate's datasets, over its period and with its capital, and
    return their daily returns as a trial matrix (services/trial_matrix.py).
    The worker passes the family's specs and the candidate's evaluation as
    ``prepared`` (trial_matrix.matrix_inputs). The candidate's re-run must
    reproduce its evaluation's return series. It records no trial."""
    result, audit, _, _ = _family_matrix(schemas.ValidationMatrixJob.model_validate(params), prepared)
    return TaskOutput(result, audit)


@uses_market_data
def strategy_validation(params: dict, prepared: dict) -> TaskOutput:
    """Build the candidate's trial matrix as ``validation_matrix`` does, with
    the risk measurements of the candidate's re-run and, under a policy with
    cost stress, the candidate re-run once more with every cost multiplied
    (``cost_stress``: the multiplier and the run's quantised returns, or
    None for returns that are not all finite). The worker, not this task,
    judges them against the validation policy
    (strategy_validation.finalize_validation_job). It records no trial."""
    from .validation_policy import CURRENT_POLICY
    multiplier = CURRENT_POLICY.cost_stress_multiplier_centi
    result, audit, risk, stressed = _family_matrix(schemas.StrategyValidationJob.model_validate(params), prepared,
                                                   multiplier)
    result = {**result, "risk": risk}
    if multiplier is not None:
        result["cost_stress"] = {"multiplier_centi": multiplier, "returns": stressed}
    return TaskOutput(result, audit)


class _NoSnapshots:
    """The provider of a holdout evaluation's market data sessions: it reads
    only the evaluation's stored datasets, so any snapshot is refused."""

    def snapshot(self, request):
        raise market_data.MarketDataError("a holdout evaluation reads only the evaluation's datasets")


# A trailing period long enough to hold every session of a dataset.
_ALL_SESSIONS = "99y"


def final_evaluation(params: dict, prepared: dict) -> TaskOutput:
    """The holdout run of a holdout evaluation (services/holdout_evaluation.py),
    in the research evaluator's job process. The worker spent the attempt and
    passes, as ``prepared``, the version's spec, the evaluation, its period
    and capital, and the dataset family's holdout start.

    1. Re-run the evaluation on its datasets cut at the holdout start. It must
       reproduce the evaluation's return series, or the evaluation saw data
       the cut hides, and the job is refused.
    2. Run the version on the same datasets uncut, from the first session of
       that re-run through the end of the data, and report the returns of the
       sessions from the holdout start on.

    The worker grades the report. Any failure of step 2 raises the same
    message, which carries no figure of the holdout."""
    import datetime as dt
    from dataclasses import replace
    from . import historical_data, strategy_spec
    from .holdout_evaluation import HOLDOUT_RUN_FAILED

    schemas.FinalEvaluationJob.model_validate(params)
    spec = strategy_spec.parse(prepared["spec"])
    if strategy_spec.version_id(spec) != prepared["strategy_version_id"]:
        raise TaskError(500, "The research job was given another strategy than the one it names")
    evaluation = prepared["evaluation"]
    dataset_ids = list(evaluation["dataset_ids"])
    if not dataset_ids:
        raise TaskError(500, "The research job was given no datasets")
    family, start = prepared["dataset_family"], dt.date.fromisoformat(prepared["holdout_start"])
    compiled = strategy_spec.compile_spec(spec)
    tickers = list(compiled.tickers)

    with market_data.session(dataset_ids, holdouts={family: start}, provider=_NoSnapshots()) as cut:
        panel = _strategy_panel(tickers, prepared["period"])
        run = _run_strategy(compiled, panel, prepared["initial_capital"])
    if research_trials.returns_id(run["returns"]) != evaluation["returns_sha256"]:
        raise TaskError(409, "The candidate's evaluation does not reproduce on its datasets cut at the holdout "
                             "start, so it cannot be graded on the holdout")
    first = panel.dates[0]
    used = sorted(cut.used)

    try:
        with market_data.session(dataset_ids, holdouts={}, provider=_NoSnapshots()):
            raw = market_data.download(tickers, _ALL_SESSIONS)
        whole = historical_data.aligned_panel(raw, tickers)
        if [t for t in tickers if t not in whole.tickers]:
            raise TaskError(422, "a symbol has no data")
        keep = whole.dates >= first
        window = replace(whole, dates=whole.dates[keep], close=whole.close[keep], high=whole.high[keep],
                         low=whole.low[keep], volume=whole.volume[keep])
        quanta = research_trials.quantise(_run_strategy(compiled, window, prepared["initial_capital"])["returns"])
    except (TaskError, market_data.MarketDataError, ValueError, KeyError) as exc:
        log.error("holdout run failed: %s", exc)
        raise TaskError(422, HOLDOUT_RUN_FAILED) from exc
    holdout = [(d, q) for d, q in zip(window.date_strings(), quanta) if d >= start.isoformat()]
    report = {"holdout_start": start.isoformat(), "reproduced": evaluation["returns_sha256"], "datasets": used,
              "window_first_session": first.strftime("%Y-%m-%d"),
              "dates": [d for d, _ in holdout], "returns": [q for _, q in holdout]}
    return TaskOutput({"holdout": report}, {"validation": params["validation"]})



def _family_matrix(req: schemas.ValidationMatrixJob, prepared: dict,
                   cost_multiplier_centi: int | None = None) -> tuple[dict, dict, dict, list[int] | None]:
    """The trial matrix of the candidate's family (result, audit), the
    candidate's re-run's risk measurements and, given a cost multiplier, the
    quantised returns of the candidate re-run with it (None if they are not
    all finite)."""
    from . import strategy_spec, trial_matrix
    candidate, family = prepared["candidate"], prepared["family"]
    compiled = {}
    for version_id, value in prepared["specs"].items():
        spec = strategy_spec.parse(value)
        if (strategy_spec.version_id(spec) != version_id
                or research_trials.family_hash(spec.signal.template, spec.universe.symbols) != family):
            raise TaskError(500, "The research job was given another strategy than the ones it names")
        compiled[version_id] = strategy_spec.compile_spec(spec)
    if candidate["strategy_version_id"] not in compiled:
        raise TaskError(500, "The research job was not given the candidate's strategy")
    # A family is one template on one set of symbols: one panel serves all.
    panel = _strategy_panel(list(compiled[candidate["strategy_version_id"]].tickers), req.period)
    runs, risk = {}, None
    for version_id in sorted(compiled):
        try:
            run = _run_strategy(compiled[version_id], panel, req.initial_capital)
        except TaskError as exc:
            raise TaskError(exc.status_code, f"{version_id} cannot be re-run: {exc.detail}") from exc
        runs[version_id] = run["returns"]
        if version_id == candidate["strategy_version_id"]:
            risk = run["risk"]
    if research_trials.returns_id(runs[candidate["strategy_version_id"]]) != candidate["returns_sha256"]:
        raise TaskError(409, "The candidate's evaluation does not reproduce on today's engine and data; "
                             "backtest it again and validate the new evaluation")
    stressed = None
    if cost_multiplier_centi is not None:
        try:
            run = _run_strategy(compiled[candidate["strategy_version_id"]], panel, req.initial_capital,
                                cost_multiplier_centi)
        except TaskError as exc:
            raise TaskError(exc.status_code, f"The candidate cannot be re-run with stressed costs: {exc.detail}") from exc
        try:
            stressed = research_trials.quantise(run["returns"])
        except ValueError:
            stressed = None
    dates = panel.date_strings()
    try:
        matrix = trial_matrix.build(dates, runs)
    except ValueError as exc:
        raise TaskError(422, f"The runs do not form a trial matrix: {exc}") from exc
    result = {"candidate": {**candidate, "column": trial_matrix.column_of(matrix, candidate["strategy_version_id"])},
              "family": family, "ledger": prepared["ledger"], "period": req.period,
              "initial_capital": req.initial_capital,
              "sessions": {"first": dates[0], "last": dates[-1], "count": len(dates)}, "matrix": matrix}
    audit = {"evaluation": candidate["evaluation"], "strategy_version_id": candidate["strategy_version_id"],
             "matrix_id": matrix["id"], "columns": len(matrix["columns"]), "strategy_versions": len(runs),
             "every_trial_evaluated": prepared["ledger"]["every_trial_evaluated"]}
    return result, audit, risk, stressed


# --------------------------------------------------------------------------
# Cross-sectional research
# --------------------------------------------------------------------------

@uses_market_data
def alpha_research(params: dict) -> TaskOutput:
    """Alpha research: IC, Rank IC, IC decay, hit rate, quintile analysis,
    factor turnover — measures signal predictive quality before backtesting."""
    from .alpha_research import run_alpha_research
    from .factor_model import compute_factors
    req = schemas.AlphaResearchRequest.model_validate(params)

    try:
        return_matrix, price_matrix, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    T, N = return_matrix.shape

    factor_mats = compute_factors(return_matrix, price_matrix)
    sig_key_map = {
        "momentum": "momentum", "reversal": "reversal",
        "volatility": "volatility", "quality": "quality",
        "sba": "momentum",  # fallback for SBA to momentum in cross-section
    }
    sig_key = sig_key_map.get(req.signal_type, "momentum")
    signal_matrix = factor_mats.get(sig_key, factor_mats.get("momentum"))
    if signal_matrix is None:
        raise TaskError(422, "Could not compute signal matrix")

    try:
        result = run_alpha_research(signal_matrix, return_matrix,
                                    max_horizon=req.max_horizon)
    except Exception as exc:
        log.exception("Alpha research failed")
        raise TaskError(500, "Alpha research failed") from exc

    result["asset_names"] = names
    result["signal_type"] = req.signal_type
    audit = {"n_assets": N, "signal_type": req.signal_type, "period": req.period}
    return TaskOutput(result, audit)


@uses_market_data
def factor_model(params: dict) -> TaskOutput:
    """Fama-MacBeth cross-sectional factor model with Newey-West inference."""
    from .factor_model import compute_factors, fama_macbeth, barra_risk_decomposition
    req = schemas.FactorModelRequest.model_validate(params)

    try:
        return_matrix, price_matrix, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    all_factors = compute_factors(return_matrix, price_matrix)
    requested = {k: v for k, v in all_factors.items() if k in req.factors}
    if not requested:
        requested = all_factors  # use all if none match

    try:
        fm_result = fama_macbeth(return_matrix, requested,
                                 newey_west_lags=req.newey_west_lags)
        risk_result = barra_risk_decomposition(return_matrix, requested)
    except Exception as exc:
        log.exception("Factor model failed")
        raise TaskError(500, "Factor model failed") from exc

    result = {
        "fama_macbeth": fm_result,
        "risk_decomposition": risk_result,
        "asset_names": names,
        "factors_computed": list(requested.keys()),
    }
    audit = {"n_assets": len(names), "factors": list(requested.keys())}
    return TaskOutput(result, audit)


@uses_market_data
def correlation(params: dict) -> TaskOutput:
    """Multi-method correlation analysis: Pearson, Spearman, EWMA,
    Ledoit-Wolf shrinkage, OAS, PCA factor decomposition with diagnostics."""
    from .correlation_engine import run_correlation_engine
    req = schemas.CorrelationRequest.model_validate(params)

    try:
        return_matrix, _, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    try:
        result = run_correlation_engine(
            return_matrix, names,
            ewma_halflife=req.ewma_halflife,
            pca_components=req.pca_components,
        )
    except Exception as exc:
        log.exception("Correlation engine failed")
        raise TaskError(500, "Correlation engine failed") from exc

    audit = {"n_assets": len(names), "period": req.period}
    return TaskOutput(result, audit)


@uses_market_data
def portfolio_optimization(params: dict) -> TaskOutput:
    """Min-Variance, Max-Sharpe, Risk Parity, Max-Diversification,
    Equal-Weight and SBA signal-weighted portfolios with efficient frontier."""
    from .portfolio_optimization import run_portfolio_optimization, PortfolioConstraints
    req = schemas.PortfolioOptRequest.model_validate(params)

    try:
        return_matrix, _, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    con = PortfolioConstraints(
        long_only=req.long_only,
        min_weight=req.min_weight,
        max_weight=req.max_weight,
    )

    # SBA signals: use momentum factor as proxy
    sba_signals = None
    if req.include_sba:
        from .factor_model import compute_factors
        factors = compute_factors(return_matrix)
        mom = factors.get("momentum")
        if mom is not None:
            last_valid = mom[-1, :]
            valid = np.isfinite(last_valid)
            if valid.sum() > 0:
                sba_signals = np.where(valid, np.maximum(last_valid, 0), 0)

    try:
        result = run_portfolio_optimization(
            return_matrix, names,
            corr_method=req.covariance_method,
            rf_rate=req.risk_free_rate / 252,  # convert annual to daily
            constraints=con,
            sba_signals=sba_signals,
        )
    except Exception as exc:
        log.exception("Portfolio optimisation failed")
        raise TaskError(500, "Optimisation failed") from exc

    audit = {"n_assets": len(names), "method": req.covariance_method}
    return TaskOutput(result, audit)


# --------------------------------------------------------------------------
# Regimes, market-neutral strategies, benchmarks and reports
# --------------------------------------------------------------------------

@uses_market_data
def regime_detection(params: dict) -> TaskOutput:
    """Gaussian HMM, volatility-percentile and SMA-trend regimes."""
    from .regime_detection import run_regime_detection
    req = schemas.RegimeDetectionRequest.model_validate(params)

    try:
        returns, prices = fetch_single_asset(req.asset, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    try:
        result = run_regime_detection(returns, prices=prices,
                                      hmm_iters=req.hmm_iters)
    except Exception as exc:
        log.exception("Regime detection failed")
        raise TaskError(500, "Regime detection failed") from exc

    result["asset"] = req.asset
    result["period"] = req.period
    audit = {"asset": req.asset, "period": req.period}
    return TaskOutput(result, audit)


@uses_market_data
def neutral_strategy(params: dict) -> TaskOutput:
    """Cross-sectional dollar-neutral long/short strategy with optional
    factor neutralisation."""
    from .neutral_strategies import run_neutral_strategies
    from .factor_model import compute_factors
    req = schemas.NeutralStrategyRequest.model_validate(params)

    try:
        return_matrix, price_matrix, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    factor_mats = compute_factors(return_matrix, price_matrix)
    sig_key_map = {
        "momentum": "momentum", "reversal": "reversal",
        "volatility": "low_volatility", "quality": "quality",
    }
    sig_key = sig_key_map.get(req.signal_type, "momentum")
    signal_matrix = factor_mats.get(sig_key, factor_mats.get("momentum"))
    if signal_matrix is None:
        raise TaskError(422, "Could not compute signal matrix")

    # Optional factor exposures for neutralisation
    factor_exposures = None
    if req.factor_neutral:
        # Use momentum and low-vol as neutralisation factors
        mom = factor_mats.get("momentum")
        lvol = factor_mats.get("low_volatility")
        if mom is not None and lvol is not None:
            T = return_matrix.shape[0]
            # Use time-averaged exposures (cross-sectional mean per asset)
            valid_t = np.where(np.all(np.isfinite(mom[-min(252, T):, :]), axis=1))[0]
            if len(valid_t) >= 5:
                fe_mom = np.nanmean(mom[valid_t, :], axis=0)
                fe_lvol = np.nanmean(lvol[valid_t, :], axis=0)
                factor_exposures = np.column_stack([fe_mom, fe_lvol])
                factor_exposures = np.where(np.isfinite(factor_exposures),
                                            factor_exposures, 0.0)

    try:
        result = run_neutral_strategies(
            signal_matrix=signal_matrix,
            return_matrix=return_matrix,
            asset_names=names,
            factor_exposures=factor_exposures,
        )
    except Exception as exc:
        log.exception("Neutral strategy failed")
        raise TaskError(500, "Neutral strategy failed") from exc

    result["asset_names"] = names
    result["signal_type"] = req.signal_type
    audit = {"n_assets": len(names), "signal_type": req.signal_type}
    return TaskOutput(result, audit)


@uses_market_data
def pairs_trading(params: dict) -> TaskOutput:
    """Engle-Granger cointegration, Kalman hedge ratio and Z-score signals."""
    from . import historical_data
    from .neutral_strategies import pairs_trading_signals
    req = schemas.PairsTradingRequest.model_validate(params)

    if req.asset_y == req.asset_x:
        raise TaskError(422, "asset_y and asset_x must be different")

    try:
        raw = market_data.download([req.asset_y, req.asset_x], req.period)
        if raw is None or raw.empty:
            raise TaskError(422, "Failed to download pair data")

        # Cointegration compares the two legs date by date, so they must be
        # aligned on the shared calendar.
        panel = historical_data.aligned_panel(raw, [req.asset_y, req.asset_x])
        for ticker in (req.asset_y, req.asset_x):
            if ticker not in panel.tickers:
                raise ValueError(f"No price data for {ticker}")
        if len(panel) < 60:
            raise ValueError(f"Only {len(panel)} common trading days for {req.asset_y}/{req.asset_x}")
        prices_y = panel.close[req.asset_y].to_numpy(dtype=float)
        prices_x = panel.close[req.asset_x].to_numpy(dtype=float)
        min_len = len(panel)
    except TaskError:
        raise
    except Exception as exc:
        raise TaskError(422, str(exc)) from exc

    try:
        result = pairs_trading_signals(
            y=prices_y, x=prices_x,
            entry_z=req.entry_z,
            exit_z=req.exit_z,
            use_kalman=req.use_kalman,
        )
    except Exception as exc:
        log.exception("Pairs trading failed")
        raise TaskError(500, "Pairs trading failed") from exc

    result["asset_y"] = req.asset_y
    result["asset_x"] = req.asset_x
    result["n_bars"] = min_len
    audit = {"pair": f"{req.asset_y}/{req.asset_x}"}
    return TaskOutput(result, audit)


@uses_market_data
def latency_benchmark(params: dict) -> TaskOutput:
    """End-to-end research pipeline latency, optionally as percentiles and
    C++-versus-NumPy comparisons."""
    from .latency_bench import run_full_benchmark, run_percentile_benchmark, bench_cpp_vs_python
    req = schemas.LatencyBenchmarkRequest.model_validate(params)

    try:
        return_matrix, price_matrix, names = fetch_return_matrix(req.assets, req.period)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from exc

    results: dict = {}
    try:
        if req.percentile_mode:
            results["percentile_profile"] = run_percentile_benchmark(
                return_matrix, price_matrix,
                tickers=names,
                n_runs=req.n_runs,
            )
        else:
            results = run_full_benchmark(return_matrix, price_matrix, tickers=names)
    except Exception as exc:
        log.exception("Latency benchmark failed")
        raise TaskError(500, "Benchmark failed") from exc

    if req.cpp_vs_python:
        try:
            T, N = return_matrix.shape
            results["cpp_vs_python"] = bench_cpp_vs_python(
                T=min(T, 500), N=min(N, 10), n_runs=min(req.n_runs, 20)
            )
        except Exception as exc:
            results["cpp_vs_python"] = {"error": str(exc)}

    audit = {"n_assets": len(names), "percentile_mode": req.percentile_mode, "n_runs": req.n_runs}
    return TaskOutput(results, audit)


@uses_market_data
def research_report(params: dict) -> TaskOutput:
    """The 7-section quant research report pipeline."""
    from .report_generator import run_full_report_pipeline
    req = schemas.ReportRequest.model_validate(params)

    try:
        report = run_full_report_pipeline(
            tickers=req.assets,
            period=req.period,
            strategy_type=req.strategy_type,
            run_wf=req.include_walk_forward,
            run_factor=req.include_factor_model,
            run_regime=req.include_regime,
        )
    except Exception as exc:
        log.exception("Research report generation failed")
        raise TaskError(500, "Report generation failed") from exc

    if "error" in report:
        raise TaskError(422, report["error"])

    audit = {"n_assets": len(req.assets), "period": req.period, "strategy": req.strategy_type}
    return TaskOutput(report, audit)


# --------------------------------------------------------------------------
# Statistical tests and experiment execution
# --------------------------------------------------------------------------

def statistical_tests(params: dict) -> TaskOutput:
    """t-tests, bootstrap and permutation tests, Ljung-Box and the Deflated
    Sharpe Ratio on returns the API resolved (with its trial count)."""
    from .stat_tests import run_full_stat_tests
    req = schemas.StatTestJob.model_validate(params)
    returns = np.asarray(req.returns, dtype=float)
    result = run_full_stat_tests(returns, n_strategies_tested=req.n_trials,
                                 n_bootstrap=req.n_bootstrap, n_permutations=req.n_permutations)
    result["trial_count"] = {"used": req.n_trials, "declared": req.declared,
                             "server_counted": req.server_counted, "family": req.trial_family}
    audit = {"n_obs": len(returns), "n_strategies": req.n_trials,
             "declared_strategies": req.declared, "server_counted": req.server_counted}
    return TaskOutput(result, audit)


def experiment_execution(params: dict) -> TaskOutput:
    """Execute a platform strategy on an experiment's stored inputs, for a
    run, validation or replay job. The worker records the outcome (see
    experiment_registry.finalize_*_job); this only computes."""
    from . import experiment_registry as er
    req = schemas.ExperimentJob.model_validate(params)
    if not req.execute:
        return TaskOutput({"executed": False}, {})
    try:
        results = er.run_strategy(req.strategy_id, req.dataset, req.parameters, req.random_seed)
    except er.ExperimentError as exc:
        raise TaskError(422, str(exc)) from exc
    # Hashed here, on the strategy's own output, exactly as a synchronous
    # run hashed it, so replays compare like with like.
    return TaskOutput({"executed": True, "results": results, "result_hash": er.hash_results(results),
                       "inputs": er.input_hashes(req.dataset, req.parameters, req.random_seed)}, {})


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------

def dataset_snapshot(params: dict) -> TaskOutput:
    """Fetch daily bars and freeze them as content-addressed datasets under
    DATASET_ROOT. The worker then reads each blob back, verifies it and
    registers it (dataset_registry.finalize_snapshot_job); this only fetches
    and stores."""
    from ..config import DATASET_ROOT
    from .dataset_providers import ProviderError, SnapshotRequest, YahooProvider
    from .dataset_store import DatasetStore
    req = schemas.DatasetSnapshotRequest.model_validate(params)
    request = SnapshotRequest(tuple(req.symbols), req.start, req.end)
    try:
        snapshot = YahooProvider().snapshot(request)
    except ProviderError as exc:
        raise TaskError(422, str(exc)) from exc
    store = DatasetStore(DATASET_ROOT)
    stored = [store.put(dataset) for dataset in snapshot.datasets]
    result = {"provider": snapshot.provider, "provider_client": snapshot.client,
              "retrieved_at": snapshot.retrieved_at.isoformat(), "request": request.as_dict(),
              "stored": [{"dataset_id": s.dataset_id, "sha256": s.sha256} for s in stored],
              "unavailable": dict(snapshot.unavailable)}
    audit = {"symbols": list(request.symbols), "datasets": [s.dataset_id for s in stored],
             "unavailable": sorted(snapshot.unavailable)}
    return TaskOutput(result, audit)
