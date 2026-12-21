# Additional terms under AGPL-3.0 section 7: see NOTICE
"""What shadow deployments have seen of a dataset family's holdout (R7-4c):
``dataset_holdouts.seen_in_shadow``, the warning of ``manage set-holdout`` and
the sessions ``manage holdouts`` prints.

The sessions are written straight to the tables, as in test_shadow_tables.
"""
import datetime as dt

from backend import manage
from backend.services import dataset_holdouts
from test_shadow_tables import deployed, insert, session_row
from test_strategy_approvals import client  # noqa: F401
from test_strategy_deployments import rows, start, stop
from test_trial_evaluations import Session, db, market  # noqa: F401

FAMILY = "EQUITY_EOD"


def december(day: int) -> dt.date:
    return dt.date(2026, 12, day)


def runs(db, user, version_id, deployment_id, *days):
    """The deployment's sessions on ``days`` of December 2026."""
    for i, day in enumerate(days):
        previous = {"follows": i, "previous_as_of": december(days[i - 1])} if i else {}
        insert(db, "shadow_sessions", session_row(user, version_id, deployment_id, id=f"{deployment_id}-{day}",
                                                  seq=i + 1, as_of=december(day), **previous))
    db.commit()


def two_deployments(client, db, monkeypatch):
    """A stopped deployment that ran 14, 15 and 16 December, and a running
    one of the same version that ran 16 and 17."""
    user, version_id, first = deployed(client, db, monkeypatch)
    runs(db, user, version_id, first, 14, 15, 16)
    approval_id = rows(db)[0].approval_id
    assert stop(client, user, first).status_code == 201
    again = start(client, user, approval_id)
    assert again.status_code == 201, again.text
    runs(db, user, version_id, again.json()["id"], 16, 17)


def set_holdout(Session, capsys, family, day):
    capsys.readouterr()
    assert manage._set_holdout(Session, family, december(day), "ops", "roll forward") == 0
    out = capsys.readouterr()
    assert out.out == f"{family}: research sees data before 2026-12-{day:02d}\n"
    return out.err


def test_set_holdout_warns_when_shadow_has_run_sessions_of_the_new_holdout(client, db, Session, market, monkeypatch,
                                                                           capsys):
    two_deployments(client, db, monkeypatch)
    assert set_holdout(Session, capsys, FAMILY, 15) == (
        "set-holdout: warning: shadow deployments have run 3 sessions from 2026-12-15 to 2026-12-17, inside this "
        "holdout, and their owners have seen the results. To hold back only sessions that no deployment has run "
        "yet, set the start to 2026-12-18.\n")
    assert set_holdout(Session, capsys, FAMILY, 17) == (  # its first session is the last one run
        "set-holdout: warning: shadow deployments have run the session of 2026-12-17, inside this holdout, and "
        "their owners have seen the results. To hold back only sessions that no deployment has run yet, set the "
        "start to 2026-12-18.\n")
    assert set_holdout(Session, capsys, FAMILY, 18) == ""


def test_set_holdout_does_not_warn_of_another_familys_sessions(client, db, Session, market, monkeypatch, capsys):
    two_deployments(client, db, monkeypatch)
    assert set_holdout(Session, capsys, "CRYPTO_SPOT_EOD", 15) == ""


def test_a_refused_start_warns_of_nothing(client, db, Session, market, monkeypatch, capsys):
    two_deployments(client, db, monkeypatch)
    set_holdout(Session, capsys, FAMILY, 16)
    assert manage._set_holdout(Session, FAMILY, december(15), "ops", "earlier") == 1
    out = capsys.readouterr()
    assert (out.out, out.err) == (
        "", "set-holdout: the holdout of EQUITY_EOD starts on 2026-12-16; it can only move later\n")


def test_holdouts_prints_the_sessions_shadow_has_run(client, db, Session, market, monkeypatch, capsys):
    two_deployments(client, db, monkeypatch)
    set_holdout(Session, capsys, "CRYPTO_SPOT_EOD", 15)
    set_holdout(Session, capsys, FAMILY, 17)
    assert manage._print_holdouts(Session) == 0
    crypto, equity = capsys.readouterr().out.splitlines()
    assert crypto.split() == ["CRYPTO_SPOT_EOD", "2026-12-15"]
    # All of them, so an operator sees the last one before choosing a start.
    assert equity.split(maxsplit=2) == [FAMILY, "2026-12-17", "shadow deployments have run 4 sessions from "
                                                              "2026-12-14 to 2026-12-17"]


def test_a_family_no_deployment_ran_has_nothing_seen(client, db, market, monkeypatch):
    user, version_id, deployment_id = deployed(client, db, monkeypatch)
    assert dataset_holdouts.seen_in_shadow(db, FAMILY) is None  # deployed, and no session yet
    runs(db, user, version_id, deployment_id, 14)
    assert dataset_holdouts.seen_in_shadow(db, FAMILY) == (1, december(14), december(14))
    assert dataset_holdouts.seen_in_shadow(db, FAMILY, december(15)) is None
