"""Pure lifecycle and fake-provider tests; no Locust dependency or real provider calls."""
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.config import Settings
from app.errors import GatewayError
from app.loadtest_safety import (
    PROTOCOL, require_fake_loadtest, validate_fake_settings, verify_fake_provider,
)
from loadtests.locust_support import (
    LoadKey, create_key, finish_run, local_origin, preflight, revoke_all,
)


class Reply:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.body = body

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


@pytest.mark.parametrize("url", [
    "http://example.invalid", "http://localhost.evil.test", "http://127.0.0.1@evil.test",
    "http://u:p@127.0.0.1", "http://127.0.0.1/path", "http://127.0.0.1?x=1",
    "http://127.0.0.1#fragment", "http://127.0.0.1:0", "http://127.0.0.1:65536",
])
def test_invalid_host_is_rejected_before_request(url):
    with pytest.raises(ValueError):
        preflight(lambda *a, **k: pytest.fail("unexpected network"), "http://127.0.0.1", [url], "m")


def test_localhost_is_normalized_to_literal_loopback():
    assert local_origin("http://localhost:8000") == "http://127.0.0.1:8000"


@pytest.mark.parametrize("bad", [
    Reply(503, {}), Reply(302, {}), Reply(200, {"fake_only": False}),
    Reply(200, {"fake_only": True, "protocol": PROTOCOL, "model": "wrong"}),
    Reply(200, ValueError("invalid JSON")),
])
def test_all_hosts_must_pass_before_creating_keys(bad):
    calls = []
    def admin(method, host, path, **kwargs):
        calls.append((method, host, path))
        if host.endswith(":8001"):
            return bad
        return Reply(200, {"fake_only": True, "protocol": PROTOCOL, "model": "m"})

    with pytest.raises((RuntimeError, ValueError)):
        preflight(admin, "http://localhost:8000", ["http://localhost:8001"], "m")
    assert [c[0] for c in calls] == ["GET", "GET"]


def test_successful_preflight_includes_primary_and_secondary():
    calls = []
    def admin(method, host, path, **kwargs):
        calls.append(host)
        return Reply(200, {"fake_only": True, "protocol": PROTOCOL, "model": "m"})
    primary, targets = preflight(admin, "http://localhost:8000", ["http://localhost:8001"], "m")
    assert calls == [primary, *targets]


@pytest.mark.parametrize("bad", [
    Reply(401, {}), Reply(500, {}), Reply(200, ValueError("bad JSON")),
    Reply(200, {"revoked": False}), Reply(200, {"revoked": "true"}),
    Reply(200, {"revoked": True, "id": "wrong"}),
])
def test_revoke_failure_retained_but_all_other_keys_attempted(bad):
    first, second = str(uuid4()), str(uuid4())
    keys = {"first": LoadKey("first", first, "private", 60),
            "second": LoadKey("second", second, "private", 60)}
    calls = []
    def admin(method, host, path):
        calls.append(path)
        if first in path:
            return bad
        return Reply(200, {"revoked": True, "id": second})
    assert not revoke_all(admin, "local", keys, set())
    assert set(keys) == {"first"} and len(calls) == 2


def test_cleanup_runs_when_analysis_raises():
    events = []
    def fail():
        events.append("evaluate")
        raise RuntimeError("test")
    assert not finish_run(fail, lambda: events.append("cleanup") or True)
    assert events == ["evaluate", "cleanup"]
    assert not finish_run(lambda: True, lambda: False)


def test_partial_provisioning_records_id_before_validation():
    key_id = str(uuid4())
    keys, attempted = {}, set()
    with pytest.raises(RuntimeError):
        create_key(lambda *a, **k: Reply(201, {"id": key_id}), "local", keys, attempted, "heavy", 60, "run")
    assert keys["heavy"].key_id == key_id
    assert revoke_all(lambda *a: Reply(200, {"id": key_id, "revoked": True}), "local", keys, attempted)


def test_ambiguous_creation_recovered_by_unique_name():
    key_id = str(uuid4())
    keys, attempted = {}, {"loadtest-unique-heavy"}
    def admin(method, host, path, **kwargs):
        if method == "GET":
            return Reply(200, {"data": [{"name": "loadtest-unique-heavy", "id": key_id}], "has_more": False})
        return Reply(200, {"id": key_id, "revoked": True})
    assert revoke_all(admin, "local", keys, attempted)
    assert not keys and not attempted


def fake_settings(**overrides):
    values = dict(loadtest_fake_only=True, gemini_base_url="http://fake-provider:9000/v1beta",
                  groq_base_url="http://fake-provider:9000/v1",
                  gemini_api_key="fake-gemini-only", groq_api_key="fake-groq-only")
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize("overrides", [
    {"gemini_base_url": "https://generativelanguage.googleapis.com/v1beta"},
    {"groq_base_url": "http://fake-provider:9000.evil/v1"},
    {"groq_base_url": "http://127.0.0.1:9001/v1"},
    {"groq_api_key": "real-key"}, {"gemini_api_key": ""},
])
def test_fake_mode_rejects_non_fake_configuration(overrides):
    with pytest.raises(ValueError):
        validate_fake_settings(fake_settings(**overrides))


def test_default_mode_preserves_normal_configuration():
    validate_fake_settings(Settings(_env_file=None, loadtest_fake_only=False))
    validate_fake_settings(fake_settings())


def test_marked_chat_rejected_when_gateway_not_fake_only():
    request = SimpleNamespace(
        headers={"X-Gateway-Loadtest": PROTOCOL}, app=SimpleNamespace(state=SimpleNamespace())
    )
    with pytest.raises(GatewayError) as error:
        require_fake_loadtest(request)
    assert error.value.code == "loadtest_not_safe"
    request.headers = {}
    require_fake_loadtest(request)


@pytest.mark.parametrize("status,body,expected", [
    (200, {"behavior": {}, "stats": {"total": 0}}, True),
    (200, {"status": "ok"}, False), (302, {}, False), (503, {}, False),
])
async def test_preflight_checks_control_endpoint_without_completion(status, body, expected):
    calls = []
    def handle(request):
        calls.append((request.method, str(request.url)))
        return httpx.Response(status, json=body)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), trust_env=False, follow_redirects=False
    ) as client:
        state = SimpleNamespace(
            loadtest_fake_only=True,
            providers={
                "gemini": SimpleNamespace(base_url="http://fake-provider:9000/v1beta",
                                          api_key="fake-gemini-only", client=client),
                "groq": SimpleNamespace(base_url="http://fake-provider:9000/v1",
                                        api_key="fake-groq-only", client=client),
            },
            router=SimpleNamespace(resolve=lambda model: [SimpleNamespace(provider="gemini")]),
        )
        assert await verify_fake_provider(state, "m") is expected
        assert calls == [("GET", "http://fake-provider:9000/_control")]
        state.providers["groq"].base_url = "https://example.invalid/v1"
        assert not await verify_fake_provider(state, "m")
        assert len(calls) == 1


async def test_admin_preflight_requires_admin_auth_and_never_returns_credentials(monkeypatch):
    from fastapi import FastAPI
    from app import admin

    calls = []

    async def check(state, model):
        calls.append(model)
        return model == "safe"

    monkeypatch.setattr(admin.settings, "admin_token", "a" * 32)
    monkeypatch.setattr(admin, "verify_fake_provider", check)
    app = FastAPI()
    admin.register_admin(app)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/admin/loadtest/preflight", params={"model": "safe"})
        assert resp.status_code == 401 and not calls
        headers = {"Authorization": "Bearer " + "a" * 32}
        resp = await client.get("/admin/loadtest/preflight", params={"model": "bad"}, headers=headers)
        assert resp.status_code == 503
        resp = await client.get("/admin/loadtest/preflight", params={"model": "safe"}, headers=headers)
        assert resp.status_code == 200
        assert resp.json() == {"fake_only": True, "protocol": PROTOCOL, "model": "safe"}
        assert resp.headers["cache-control"] == "no-store"


async def test_invalid_fake_settings_fail_startup_before_database(monkeypatch):
    from fastapi import FastAPI
    from app import main

    monkeypatch.setattr(main.settings, "loadtest_fake_only", True)
    monkeypatch.setattr(main.settings, "gemini_base_url", "https://example.invalid/v1beta")
    with pytest.raises(ValueError, match="LOADTEST_FAKE_ONLY"):
        async with main.lifespan(FastAPI()):
            pytest.fail("invalid fake configuration started")


async def test_marked_chat_refuses_non_fake_gateway_before_provider_call(monkeypatch):
    from app import main

    monkeypatch.setattr(main.app.state, "loadtest_fake_only", False, raising=False)
    monkeypatch.setitem(main.app.dependency_overrides, main.require_budgeted_key, lambda: None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions", headers={"X-Gateway-Loadtest": PROTOCOL},
                                     json={"model": "default", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "loadtest_not_safe"


def test_revoke_transport_exception_does_not_skip_later_keys():
    first, second = str(uuid4()), str(uuid4())
    keys = {"first": LoadKey("first", first, "private", 60),
            "second": LoadKey("second", second, "private", 60)}
    def admin(method, host, path):
        if first in path:
            raise OSError("connection lost")
        return Reply(200, {"revoked": True, "id": second})
    assert not revoke_all(admin, "local", keys, set())
    assert set(keys) == {"first"}
