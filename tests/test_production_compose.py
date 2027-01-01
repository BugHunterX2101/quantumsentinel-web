# Additional terms under AGPL-3.0 section 7: see NOTICE
"""docker-compose.production.yml: which service holds which database credential.

The API connects as qs_app, research workers as qs_research_worker, the
research evaluator as qs_evaluator, the strategy runtime as qs_runtime, the
AI worker as qs_ai_worker, migrations run as qs_migrator, backups as
qs_backup; only postgres and the one-off provision service see the bootstrap
superuser's password. Services that load the production env file blank every
database password variable, so the file cannot leak one into them.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ROOT / "docker-compose.production.yml"
PASSWORDS = ("POSTGRES_PASSWORD", "DB_APP_PASSWORD", "DB_RESEARCH_WORKER_PASSWORD", "DB_EVALUATOR_PASSWORD",
             "DB_RUNTIME_PASSWORD", "DB_AI_WORKER_PASSWORD",
             "DB_MIGRATOR_PASSWORD", "DB_BACKUP_PASSWORD")
# Secrets only the API uses (backend/config.py); a research worker, the
# research evaluator or the strategy runtime holds none.
API_SECRETS = ("JWT_PRIVATE_KEY", "JWT_PUBLIC_KEY", "WEBHOOK_ENCRYPTION_KEY", "PRIVATE_KEY_ENCRYPTION_KEY",
               "REFRESH_TOKEN_SECRET", "CSRF_SECRET", "REDIS_URL")
# The services allowed to receive each password.
HOLDERS = {
    "POSTGRES_PASSWORD": {"postgres", "provision"},
    "DB_APP_PASSWORD": {"quantumsentinel", "provision"},
    "DB_RESEARCH_WORKER_PASSWORD": {"research-worker", "provision"},
    "DB_EVALUATOR_PASSWORD": {"research-evaluator", "provision"},
    "DB_RUNTIME_PASSWORD": {"strategy-runtime", "provision"},
    "DB_AI_WORKER_PASSWORD": {"ai-worker", "provision"},
    "DB_MIGRATOR_PASSWORD": {"migrate", "provision"},
    "DB_BACKUP_PASSWORD": {"backup", "provision"},
}


@pytest.fixture(scope="module")
def services():
    return yaml.safe_load(COMPOSE.read_text())["services"]


def _text(service) -> str:
    return json.dumps({key: service.get(key) for key in ("environment", "command", "entrypoint")})


def test_each_service_connects_as_its_own_role(services):
    def url(name):
        return services[name]["environment"]["DATABASE_URL"]
    assert url("quantumsentinel").startswith("postgresql+psycopg://qs_app:${DB_APP_PASSWORD")
    assert url("research-worker").startswith(
        "postgresql+psycopg://qs_research_worker:${DB_RESEARCH_WORKER_PASSWORD")
    assert url("research-evaluator").startswith("postgresql+psycopg://qs_evaluator:${DB_EVALUATOR_PASSWORD")
    assert url("strategy-runtime").startswith("postgresql+psycopg://qs_runtime:${DB_RUNTIME_PASSWORD")
    assert url("migrate").startswith("postgresql+psycopg://qs_migrator:${DB_MIGRATOR_PASSWORD")
    assert url("provision").startswith("postgresql+psycopg://quantumsentinel:${POSTGRES_PASSWORD")
    assert services["ai-worker"]["environment"]["AI_DATABASE_URL"].startswith(
        "postgresql://qs_ai_worker:${DB_AI_WORKER_PASSWORD")
    backup = services["backup"]["environment"]
    assert (backup["PGHOST"], backup["PGUSER"], backup["PGDATABASE"]) == ("postgres", "qs_backup", "quantumsentinel")
    assert backup["PGPASSWORD"].startswith("${DB_BACKUP_PASSWORD")


def test_each_password_reaches_only_its_holders(services):
    for password, holders in HOLDERS.items():
        referencing = {name for name, service in services.items() if "${" + password in _text(service)}
        assert referencing == holders, password


def test_services_that_load_the_env_file_blank_every_password_variable(services):
    """Their own password reaches them inside DATABASE_URL; the variables
    themselves would otherwise come straight from the env file."""
    loading = [name for name, service in services.items() if "env_file" in service and name != "provision"]
    assert loading == ["migrate", "quantumsentinel", "research-worker", "research-evaluator", "strategy-runtime"]
    for name in loading:
        for password in PASSWORDS:
            assert services[name]["environment"].get(password) == "", (name, password)


def test_the_api_starts_only_after_migrations_succeed(services):
    assert services["quantumsentinel"]["depends_on"]["migrate"] == {"condition": "service_completed_successfully"}
    assert services["migrate"]["restart"] == "no"
    assert services["migrate"]["command"][-1] == "migrate"
    assert services["provision"]["profiles"] == ["provision"]
    assert services["provision"]["command"][-1] == "provision-roles"


def test_every_service_can_start_with_every_capability_dropped(services):
    """Started as root, the postgres and redis entrypoints chown their data and
    switch user, which needs CHOWN, SETUID and SETGID; without them neither
    starts. They run as their images' own users instead. nginx's root master
    hands its temp directories and workers to the nginx user."""
    for name, service in services.items():
        assert service.get("cap_drop") == ["ALL"], name
    assert services["postgres"]["user"] == "postgres"
    assert services["redis"]["user"] == "redis"
    assert set(services["nginx"]["cap_add"]) == {"NET_BIND_SERVICE", "CHOWN", "SETUID", "SETGID"}


@pytest.mark.parametrize("name", ["research-worker", "research-evaluator", "strategy-runtime"])
def test_research_runs_in_its_own_services(services, name):
    assert services["quantumsentinel"]["environment"]["RESEARCH_WORKER_MODE"] == "external"
    assert services[name]["command"] == ["python", "-m", "backend.worker"]
    assert services[name]["depends_on"]["migrate"] == {"condition": "service_completed_successfully"}
    assert services[name]["restart"] == "unless-stopped"


def test_the_database_pools_fit_within_postgres_connections(services):
    """PostgreSQL allows 100 connections by default and keeps 3 for
    superusers. Each API process and worker has a pool of DB_POOL_SIZE
    (default 20, no overflow); the AI worker's role is limited to 8."""
    assert "max_connections" not in str(services["postgres"])
    pools = {name: int(services[name]["environment"].get("DB_POOL_SIZE", 20))
             for name in ("quantumsentinel", "research-worker", "research-evaluator", "strategy-runtime")}
    assert pools["strategy-runtime"] == 5
    assert "DB_MAX_OVERFLOW" not in str(services)
    api_processes = int(services["quantumsentinel"]["environment"]["WEB_CONCURRENCY"].split(":-")[1].rstrip("}"))
    total = pools["quantumsentinel"] * api_processes + sum(
        size for name, size in pools.items() if name != "quantumsentinel") + 8
    assert total == 93 and total <= 100 - 3


@pytest.mark.parametrize("name", ["research-worker", "research-evaluator", "strategy-runtime"])
def test_research_services_hold_none_of_the_apis_secrets(services, name):
    environment = services[name]["environment"]
    assert environment["QS_PROCESS_ROLE"] == name
    for secret in (*API_SECRETS, "REDIS_PASSWORD"):
        assert environment.get(secret) == "", secret
    for secret in API_SECRETS:
        assert environment.get(f"{secret}_FILE") == "", secret


def test_the_database_has_no_route_out_and_no_route_from_nginx():
    compose = yaml.safe_load(COMPOSE.read_text())
    services = compose["services"]
    assert compose["networks"]["data"] == {"internal": True}
    # The research evaluator grades on the sealed holdout and needs no market
    # data: nothing it runs can send the holdout anywhere.
    for name in ("redis", "migrate", "provision", "backup", "research-evaluator"):
        assert services[name]["networks"] == ["data"], name
    assert services["postgres"]["networks"] == ["data", "ai_db"]
    assert services["nginx"]["networks"] == ["edge"]
    # The strategy runtime fetches the bars its paper strategies trade on.
    for name in ("quantumsentinel", "research-worker", "strategy-runtime"):
        assert services[name]["networks"] == ["data", "edge"], name


def test_backups_include_the_dataset_blobs_and_cannot_change_them(services):
    """deploy/backup.sh dumps the database, then copies the blobs; the API
    reads no blob, so only the worker, the strategy runtime and a restore
    write the volume; the research evaluator reads it."""
    assert services["backup"]["entrypoint"] == ["/bin/sh", "/backup.sh", "backup"]
    assert "command" not in services["backup"]
    assert set(services["backup"]["volumes"]) == {
        "postgres_backups:/backups", "datasets:/data/datasets:ro", "./deploy/backup.sh:/backup.sh:ro"}
    mounting = {name: volume for name, service in services.items() for volume in service.get("volumes", [])
                if volume.startswith("datasets:")}
    assert mounting == {"research-worker": "datasets:/data/datasets", "backup": "datasets:/data/datasets:ro",
                        "research-evaluator": "datasets:/data/datasets:ro",
                        "strategy-runtime": "datasets:/data/datasets",
                        "restore-datasets": "datasets:/data/datasets"}


def test_a_restore_writes_blobs_as_the_workers_user_with_nothing_else(services):
    """As the image's app user, so the research worker can write into every
    directory the restore creates; no secret, no network, read-only root."""
    restore = services["restore-datasets"]
    assert restore["profiles"] == ["restore"]
    assert restore["restart"] == "no"
    assert restore["image"] == services["research-worker"]["image"]
    assert "user" not in restore and "env_file" not in restore and "environment" not in restore
    assert restore["network_mode"] == "none"
    assert restore["read_only"] is True
    assert restore["entrypoint"] == ["/bin/sh", "/backup.sh", "restore-datasets"]
    assert set(restore["volumes"]) == {
        "datasets:/data/datasets", "postgres_backups:/backups:ro", "./deploy/backup.sh:/backup.sh:ro"}


def test_only_nginx_is_published_and_on_every_address(services):
    """The deploy-compose CI job publishes nginx on 127.0.0.1 only, so it does not check these."""
    assert services["nginx"]["ports"] == ["80:80", "443:443"]
    assert [name for name, service in services.items() if "ports" in service] == ["nginx"]


def test_nginx_follows_the_api_to_a_new_address():
    """Compose gives a recreated container a new address. nginx resolves an
    upstream name once at startup unless told to re-resolve it."""
    conf = (ROOT / "deploy" / "nginx.conf").read_text()
    assert "resolver 127.0.0.11 " in conf
    assert "server quantumsentinel:8000 resolve;" in conf
    assert "zone quantumsentinel_app " in conf


def test_nginx_replaces_a_client_supplied_x_forwarded_for(services):
    """The API trusts X-Forwarded-For from any peer and uvicorn takes its
    leftmost entry as the client. nginx must replace the header, not append to
    it, or a client picks the address its rate limit and login lockout are
    keyed on (deploy-compose checks this through the running stack)."""
    assert services["quantumsentinel"]["environment"]["FORWARDED_ALLOW_IPS"] == "*"
    assert "ports" not in services["quantumsentinel"]
    conf = (ROOT / "deploy" / "nginx.conf").read_text()
    code = "\n".join(line.split("#", 1)[0] for line in conf.splitlines())
    assert "$proxy_add_x_forwarded_for" not in code
    assert re.findall(r"proxy_set_header\s+X-Forwarded-For\s+([^;]+);", code, re.I) == ["$remote_addr"]
    # A location that sets any proxy_set_header of its own inherits none of
    # the server's, the X-Forwarded-For one included.
    for block in re.findall(r"location[^{]*\{([^}]*)\}", code):
        assert "proxy_set_header" not in block, block

def test_the_ai_worker_reaches_only_postgres_and_the_egress_proxy():
    """ai_db and ai_egress have no route out; smokescreen alone joins ai_out.
    The AI worker shares no network with redis, the API or nginx."""
    compose = yaml.safe_load(COMPOSE.read_text())
    services, networks = compose["services"], compose["networks"]
    assert networks["ai_db"] == {"internal": True}
    assert networks["ai_egress"] == {"internal": True}
    assert services["ai-worker"]["networks"] == ["ai_db", "ai_egress"]
    assert services["smokescreen"]["networks"] == ["ai_egress", "ai_out"]

    def on(network):
        return {name for name, service in services.items() if network in service.get("networks", [])}
    assert on("ai_db") == {"postgres", "ai-worker"}
    assert on("ai_egress") == {"ai-worker", "smokescreen"}
    assert on("ai_out") == {"smokescreen"}


def test_the_ai_worker_loads_no_env_file_and_holds_no_trusted_secret(services):
    """backend/ai/settings.py refuses to start in production while it holds a
    secret of the trusted tier; nothing in the compose file gives it one."""
    worker = services["ai-worker"]
    assert "env_file" not in worker
    environment = worker["environment"]
    assert set(environment) == {"ENVIRONMENT", "QS_PROCESS_ROLE", "AI_DATABASE_URL", "HTTP_PROXY", "HTTPS_PROXY",
                                "AI_OPENALEX_API_KEY"}
    # The OpenAlex key is the AI tier's own, optional, and never has a default.
    assert environment["AI_OPENALEX_API_KEY"] == "${AI_OPENALEX_API_KEY:-}"
    assert environment["QS_PROCESS_ROLE"] == "ai-worker"
    assert environment["HTTP_PROXY"] == environment["HTTPS_PROXY"] == "http://smokescreen:4750"
    assert worker["command"] == ["python", "-m", "backend.ai.worker"]
    assert worker["depends_on"]["smokescreen"] == {"condition": "service_healthy"}
    assert worker["depends_on"]["migrate"] == {"condition": "service_completed_successfully"}
    assert worker["read_only"] is True


def test_smokescreen_is_pinned_and_allows_only_the_research_hosts():
    smokescreen = ROOT / "deploy" / "smokescreen"
    dockerfile = (smokescreen / "Dockerfile").read_text()
    assert "ARG SMOKESCREEN_COMMIT=609eb8931420453daf5893509be0b25b21bd9edb" in dockerfile
    assert 'test "$(git -C /src rev-parse HEAD)" = "$SMOKESCREEN_COMMIT"' in dockerfile
    assert "-mod=vendor" in dockerfile
    assert re.search(r"^USER smokescreen$", dockerfile, re.MULTILINE)
    config = yaml.safe_load((smokescreen / "config.yaml").read_text())
    assert config["acl_file"] == "/etc/smokescreen/acl.yaml"
    assert config["allow_missing_role"] is True
    # smokescreen refuses private, loopback and link-local addresses unless
    # one of these opens a range up.
    assert not {"allow_ranges", "allow_addresses", "unsafe_allow_private_ranges"} & set(config)
    acl = yaml.safe_load((smokescreen / "acl.yaml").read_text())
    assert acl["services"] == []
    assert acl["default"]["action"] == "enforce"
    assert acl["default"]["allowed_domains"] == [
        "oaipmh.arxiv.org", "api.openalex.org", "api.crossref.org", "api.anthropic.com",
    ]
    assert "global_allow_list" not in acl
    assert not {"mitm_domains", "allowed_external_proxies"} & set(acl["default"])


def test_external_research_workers_need_a_worker_service(services):
    """With RESEARCH_WORKER_MODE=external the API starts no worker, so research
    jobs are accepted and never run unless some service runs backend.worker."""
    external = [name for name, service in services.items()
                if (service.get("environment") or {}).get("RESEARCH_WORKER_MODE") == "external"]
    if external:
        assert any("backend.worker" in _text(service) for service in services.values()), external


def _compose_cli() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "compose", "version"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _compose_cli(), reason="needs the Docker Compose CLI (not a running daemon)")
def test_resolved_configuration_confines_each_password(tmp_path):
    """The same check on what Compose itself resolves (anchors, env_file
    merging, overrides), with an env file that holds every password."""
    marks = {password: f"mark{index}{password.lower()}" for index, password in enumerate(PASSWORDS)}
    env = tmp_path / "env"
    api_marks = {name: f"apimark{index}" for index, name in enumerate(API_SECRETS)}
    env.write_text("".join(f"{key}={value}\n" for key, value in {**marks, **api_marks}.items())
                   + "REDIS_PASSWORD=markredis\n"
                   + f"DATABASE_URL=postgresql+psycopg://quantumsentinel:{marks['POSTGRES_PASSWORD']}"
                     "@postgres:5432/quantumsentinel\n")
    resolved = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "--project-directory", str(ROOT), "--env-file", str(env),
         "--profile", "provision", "--profile", "backup", "--profile", "restore", "config", "--format", "json"],
        capture_output=True, text=True, check=True,
        env={**{key: value for key, value in os.environ.items() if key not in PASSWORDS},
             "PRODUCTION_ENV_FILE": str(env)})
    seen = set()
    for name, service in json.loads(resolved.stdout)["services"].items():
        text = _text(service)
        held = {password for password, mark in marks.items() if mark in text}
        allowed = {password for password, holders in HOLDERS.items() if name in holders}
        assert held <= allowed, (name, held - allowed)
        if name in ("research-worker", "research-evaluator", "strategy-runtime", "ai-worker"):
            assert "apimark" not in text and "markredis" not in text
        if name == "quantumsentinel":  # the env file does reach the services that load it
            assert all(api_marks[secret] in text for secret in API_SECRETS if secret != "REDIS_URL")
        seen.add(name)
    assert {"quantumsentinel", "research-worker", "research-evaluator", "strategy-runtime", "ai-worker",
            "migrate", "provision", "backup"} <= seen
