"""Fake-only, local Locust scenarios for the production per-key token bucket."""
import itertools
import os
import random
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

# Locust/gevent must patch before requests imports SSL.
from locust import HttpUser, constant, constant_throughput, events, task
from locust.exception import StopUser
from locust.runners import LocalRunner
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loadtests.limiter_oracle import LimiterModel, evaluate_key, observation_from_headers, render_report
from loadtests.locust_support import PROTOCOL, create_key, finish_run, preflight, revoke_all

ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
MODEL = os.environ.get("LOAD_MODEL", "gemini-3.6-flash")
HEAVY_RPM = int(os.environ.get("LOAD_HEAVY_RPM", "60"))
LIGHT_RPM = int(os.environ.get("LOAD_LIGHT_RPM", "120"))
LIGHT_KEYS = int(os.environ.get("LOAD_LIGHT_KEYS", "5"))
PACED_RPS = float(os.environ.get("LOAD_PACED_RPS", "0.5"))
BURST_FACTOR = float(os.environ.get("LIMITER_BURST_FACTOR", "1.0"))
REFILL_FACTOR = float(os.environ.get("LIMITER_REFILL_FACTOR", "1.0"))
SLACK = float(os.environ.get("LIMITER_SLACK", "2.0"))
HOSTS = [h.strip() for h in os.environ.get("LOAD_HOSTS", "").split(",") if h.strip()]
PAYLOAD = {"model": MODEL, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}


class RunState:
    def __init__(self):
        self.keys = {}
        self.attempted = set()
        self.observations = defaultdict(list)
        self.provisioned = False
        self.host = None
        self.targets = ()


RUN = RunState()
_light_counter = itertools.count()
SESSION = requests.Session()
SESSION.trust_env = False


def _admin(method, host, path, **kwargs):
    return SESSION.request(
        method, f"{host}{path}",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
        timeout=10, allow_redirects=False, **kwargs,
    )


def _fail(environment):
    environment.process_exit_code = 1


def _abort(environment, message):
    RUN.provisioned = False
    print(f"\nLOAD TEST ABORTED: {message}\n")
    _fail(environment)
    if environment.runner is not None:
        environment.runner.quit()


def _revoke_all(host):
    if not RUN.keys and not RUN.attempted:
        return True
    return revoke_all(_admin, host, RUN.keys, RUN.attempted)


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    global RUN
    if RUN.keys or RUN.attempted:
        return _abort(environment, "previous test keys still need cleanup")
    RUN = RunState()
    if not isinstance(environment.runner, LocalRunner):
        return _abort(environment, "only a single local Locust runner is supported")
    if not ADMIN_TOKEN:
        return _abort(environment, "set ADMIN_TOKEN")
    if LIGHT_KEYS < 1 or PACED_RPS <= 0 or REFILL_FACTOR != 1.0:
        return _abort(environment, "invalid pacing or non-production refill settings")
    try:
        for rpm in (HEAVY_RPM, LIGHT_RPM):
            LimiterModel(rpm, rpm * BURST_FACTOR, rpm, SLACK)
        RUN.host, RUN.targets = preflight(_admin, environment.host or "", HOSTS, MODEL)
        run_id = uuid.uuid4().hex[:12]
        create_key(_admin, RUN.host, RUN.keys, RUN.attempted, "heavy", HEAVY_RPM, run_id)
        for index in range(LIGHT_KEYS):
            label = f"light-{index}"
            create_key(_admin, RUN.host, RUN.keys, RUN.attempted, label, LIGHT_RPM, run_id)
    except Exception as exc:
        # Never echo arbitrary exceptions (they may contain credentials).
        if RUN.host:
            _revoke_all(RUN.host)
        return _abort(environment, f"preflight/provisioning failed ({type(exc).__name__})")
    RUN.provisioned = True
    print(f"Fake-only preflight passed; created {len(RUN.keys)} test keys (run {run_id})")


def _evaluate():
    time.sleep(2.5)
    server_counts = {}
    for label, key in RUN.keys.items():
        try:
            resp = _admin("GET", RUN.host, f"/admin/keys/{key.key_id}")
            usage = resp.json().get("usage") if resp.status_code == 200 else None
            server_counts[label] = usage["total"]["requests"] if usage else None
        except Exception:
            server_counts[label] = None
    verdicts = []
    for label, observed in RUN.observations.items():
        key = RUN.keys[label]
        model = LimiterModel(key.rpm, key.rpm * BURST_FACTOR, key.rpm, SLACK)
        verdicts.append(evaluate_key(label, model, observed, expect_limited=label == "heavy"))
    if not verdicts:
        print("No requests were recorded.")
        return False
    print(render_report(verdicts, server_counts))
    return all(v.ok for v in verdicts)


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    was_provisioned = RUN.provisioned
    RUN.provisioned = False
    if was_provisioned:
        if not finish_run(_evaluate, lambda: _revoke_all(RUN.host)):
            _fail(environment)
    elif RUN.host and not _revoke_all(RUN.host):
        _fail(environment)


@events.quitting.add_listener
def on_quitting(environment, **kwargs):
    # Final best-effort retry without erasing an earlier failure verdict.
    if RUN.host and not _revoke_all(RUN.host):
        _fail(environment)
    SESSION.close()


@events.user_error.add_listener
def on_user_error(user_instance, exception, tb, **kwargs):
    _fail(user_instance.environment)


class GatewayUser(HttpUser):
    abstract = True

    def post_chat(self, label: str, group: str) -> None:
        if not RUN.provisioned:
            raise StopUser()
        token = RUN.keys[label].token
        base = random.choice(RUN.targets)
        self.client.trust_env = False
        started = time.monotonic()
        with self.client.post(
            f"{base}/v1/chat/completions", json=PAYLOAD,
            headers={"Authorization": f"Bearer {token}", "X-Gateway-Loadtest": PROTOCOL},
            name=f"chat ({group})", catch_response=True, timeout=30, allow_redirects=False,
        ) as resp:
            finished = time.monotonic()
            error = {}
            if resp.status_code == 429:
                try:
                    body = resp.json()
                    if isinstance(body, dict) and isinstance(body.get("error"), dict):
                        error = body["error"]
                except ValueError:
                    pass
            observation = observation_from_headers(
                resp.status_code, started, finished, resp.headers,
                error_code=error.get("code"), error_type=error.get("type"),
            )
            RUN.observations[label].append(observation)
            if 200 <= resp.status_code < 300 or (
                resp.status_code == 429 and error.get("code") == "rate_limit_exceeded"
                and error.get("type") == "rate_limit_error"
            ):
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")


class BurstUser(GatewayUser):
    """Sends as fast as it can on the shared heavy key."""
    weight = 4
    wait_time = constant(0)

    @task
    def hammer(self):
        self.post_chat("heavy", "heavy key")


class PacedUser(GatewayUser):
    """Paced users should remain below their per-key limits."""
    weight = 1
    wait_time = constant_throughput(PACED_RPS)

    def on_start(self):
        self.label = f"light-{next(_light_counter) % LIGHT_KEYS}"

    @task
    def steady(self):
        self.post_chat(self.label, "light keys")
