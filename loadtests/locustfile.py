"""Locust scenarios for the per-key rate limiter. See loadtests/README.md.

    BurstUser   many users hammer one key (finds races and over-admission)
    PacedUser   users send below their key's limit (any 429 is a false rejection)

Run them alone or together (BurstUser PacedUser checks that a hammered key does not
throttle others). Keys are created through the admin API at the start and revoked at the
end. Each admitted request goes to whatever provider the gateway is configured with:
use the fake provider (docker-compose.fake.yml), never a real API.
"""

import itertools
import os
import random
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import urlparse

import requests
from locust import HttpUser, constant, constant_throughput, events, task

from limiter_oracle import LimiterModel, evaluate_key, observation_from_headers, render_report

ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
MODEL = os.environ.get("LOAD_MODEL", "llama-3.1-8b-instant")  # must route to the fake provider
HEAVY_RPM = int(os.environ.get("LOAD_HEAVY_RPM", "60"))
LIGHT_RPM = int(os.environ.get("LOAD_LIGHT_RPM", "120"))
LIGHT_KEYS = int(os.environ.get("LOAD_LIGHT_KEYS", "5"))
PACED_RPS = float(os.environ.get("LOAD_PACED_RPS", "0.5"))  # per paced user
BURST_FACTOR = float(os.environ.get("LIMITER_BURST_FACTOR", "1.0"))
REFILL_FACTOR = float(os.environ.get("LIMITER_REFILL_FACTOR", "1.0"))
SLACK = float(os.environ.get("LIMITER_SLACK", "2.0"))
HOSTS = [h.strip().rstrip("/") for h in os.environ.get("LOAD_HOSTS", "").split(",") if h.strip()]
ALLOW_REMOTE = os.environ.get("LOAD_ALLOW_REMOTE") == "1"

PAYLOAD = {"model": MODEL, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


@dataclass
class LoadKey:
    label: str
    key_id: str
    token: str
    rpm: int


class RunState:
    def __init__(self):
        self.keys: dict[str, LoadKey] = {}
        self.observations = defaultdict(list)
        self.provisioned = False


RUN = RunState()
_light_counter = itertools.count()


def _admin(method, host, path, **kwargs):
    return requests.request(
        method,
        f"{host}{path}",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
        timeout=10,
        **kwargs,
    )


def _abort(environment, message):
    print(f"\nLOAD TEST ABORTED: {message}\n")
    environment.process_exit_code = 1
    if environment.runner is not None:
        environment.runner.quit()


def _create_key(host, label, rpm, run_id):
    resp = _admin(
        "POST", host, "/admin/keys", json={"name": f"loadtest-{run_id}-{label}", "rate_limit": rpm}
    )
    if resp.status_code != 201:
        raise RuntimeError(f"creating key '{label}' failed: {resp.status_code} {resp.text[:200]}")
    body = resp.json()
    return LoadKey(label, body["id"], body["key"], rpm)


def _revoke_all(host):
    for key in RUN.keys.values():
        try:
            _admin("POST", host, f"/admin/keys/{key.key_id}/revoke")
        except Exception as exc:  # cleanup must never hide the result
            print(f"could not revoke key {key.label} ({key.key_id}): {type(exc).__name__}")


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    host = (environment.host or "").rstrip("/")
    if not host:
        return _abort(environment, "pass --host, for example --host http://localhost:8000")
    for test_host in (host, *HOSTS):
        if urlparse(test_host).hostname not in LOCAL_HOSTS and not ALLOW_REMOTE:
            return _abort(
                environment,
                f"{test_host} is not a local address. "
                "Load tests must not target a shared or production gateway.",
            )
    if not ADMIN_TOKEN:
        return _abort(
            environment, "set ADMIN_TOKEN (the gateway's admin token) so test keys can be created"
        )
    run_id = uuid.uuid4().hex[:8]
    try:
        RUN.keys["heavy"] = _create_key(host, "heavy", HEAVY_RPM, run_id)
        for index in range(LIGHT_KEYS):
            label = f"light-{index}"
            RUN.keys[label] = _create_key(host, label, LIGHT_RPM, run_id)
    except Exception as exc:
        _revoke_all(host)
        return _abort(environment, str(exc))
    RUN.provisioned = True
    print(f"created {len(RUN.keys)} test keys (run {run_id})")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    if not RUN.provisioned:
        return
    host = (environment.host or "").rstrip("/")
    time.sleep(2.5)  # let the usage logger flush its batch before reading server-side counts

    server_counts = {}
    for label, key in RUN.keys.items():
        try:
            resp = _admin("GET", host, f"/admin/keys/{key.key_id}")
            usage = resp.json().get("usage") if resp.status_code == 200 else None
            server_counts[label] = usage["total"]["requests"] if usage else None
        except Exception:
            server_counts[label] = None

    verdicts = []
    for label, observed in RUN.observations.items():
        key = RUN.keys[label]
        model = LimiterModel(
            rpm=key.rpm,
            burst=key.rpm * BURST_FACTOR,
            refill_per_minute=key.rpm * REFILL_FACTOR,
            slack=SLACK,
        )
        verdicts.append(evaluate_key(label, model, observed, expect_limited=label == "heavy"))

    if not verdicts:
        print("\nNo requests were recorded.")
        environment.process_exit_code = 1
    else:
        print(render_report(verdicts, server_counts))
        environment.process_exit_code = 0 if all(v.ok for v in verdicts) else 1
    _revoke_all(host)


class GatewayUser(HttpUser):
    abstract = True

    def post_chat(self, label: str, group: str) -> None:
        token = RUN.keys[label].token
        base = random.choice(HOSTS) if HOSTS else ""
        started = time.monotonic()
        with self.client.post(
            f"{base}/v1/chat/completions",
            json=PAYLOAD,
            headers={"Authorization": f"Bearer {token}"},
            name=f"chat ({group})",
            catch_response=True,
        ) as resp:
            finished = time.monotonic()
            RUN.observations[label].append(
                observation_from_headers(resp.status_code, started, finished, resp.headers)
            )
            # A 429 is the limiter doing its job, so it is not a failure in Locust's own stats.
            if resp.status_code == 429 or 200 <= resp.status_code < 300:
                resp.success()
            else:
                resp.failure(f"unexpected status {resp.status_code}")


class BurstUser(GatewayUser):
    """Sends as fast as it can on the shared 'heavy' key."""

    weight = 4
    wait_time = constant(0)

    @task
    def hammer(self):
        self.post_chat("heavy", "heavy key")


class PacedUser(GatewayUser):
    """Sends at a steady pace well below its key's limit: it must never see a 429."""

    weight = 1
    wait_time = constant_throughput(PACED_RPS)

    def on_start(self):
        self.label = f"light-{next(_light_counter) % LIGHT_KEYS}"

    @task
    def steady(self):
        self.post_chat(self.label, "light keys")
