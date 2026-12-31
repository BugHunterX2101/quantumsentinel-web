# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Tasks for exercising the real job process (imported in the child process),
and helpers that run a queued research job to completion in a test."""
import json
import os
import time

from backend.services.research_tasks import TaskOutput


class InlineJobProcess:
    """Runs tasks in this process (so monkeypatches apply); no time limit."""

    def run(self, target, params, timeout, on_tick, tick_seconds=1.0, *, holdouts=None, prepared=None):
        from backend import worker
        return worker._run_target(target, params, holdouts, prepared)

    def stop(self):
        pass


def run_queued(db, response, job_process=None) -> dict:
    """Run the job a research endpoint queued on a worker; return its final view."""
    from sqlalchemy.orm import sessionmaker

    from backend import models, worker
    from backend.services import research_jobs
    assert response.status_code == 202
    job_id = json.loads(response.body)["job_id"]
    runner = worker.Worker(job_process=job_process or InlineJobProcess(),
                           session_factory=sessionmaker(bind=db.get_bind()),
                           lease_seconds=60, timeout_seconds=300, poll_seconds=0.1)
    assert runner.run_once() is True
    db.expire_all()
    return research_jobs.view(db, db.get(models.ResearchJob, job_id))


def result_of(db, response, job_process=None) -> dict:
    """The result of the job a research endpoint queued; fails if it did not succeed."""
    view = run_queued(db, response, job_process)
    assert view["status"] == "succeeded", view
    return view["result"]


def echo_task(params: dict) -> TaskOutput:
    return TaskOutput({"echo": params, "pid": os.getpid()}, {"echoed": True})


def sleep_task(params: dict) -> TaskOutput:
    time.sleep(params.get("seconds", 60))
    return TaskOutput({"slept": True}, {})


def crash_task(params: dict) -> TaskOutput:
    os._exit(3)


def prepared_task(params: dict, prepared: dict | None = None) -> TaskOutput:
    """What the task was handed: its params and what its kind's prepare read."""
    return TaskOutput({"params": params, "prepared": prepared}, {})


def holdouts_task(params: dict) -> TaskOutput:
    """The holdout starts a market-data session opened by the task would apply."""
    from backend.services import market_data
    with market_data.session() as data:
        return TaskOutput({"holdouts": {f: d.isoformat() for f, d in data.holdouts.items()}}, {})


def l2_mode_task(params: dict) -> TaskOutput:
    """Whether this job process may run L2 replays in the native core."""
    from backend.services import l2_native
    return TaskOutput({"mode": l2_native.mode()}, {})


def environment_task(params: dict) -> TaskOutput:
    """What the job process can see: its environment and the secrets its config holds."""
    from backend import config
    return TaskOutput({"environ": dict(os.environ), "process_role": config.PROCESS_ROLE,
                       "database_url": config.DATABASE_URL, "dsa_key": config.SERVER_DSA_PRIVATE_KEY,
                       "csrf_secret_set": bool(config._setting("CSRF_SECRET"))}, {})
