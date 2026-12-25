from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.cache_rules import CacheControlError, CacheRules, parse_cache_control
from app.config import settings
from app.semantic import SemanticHook, request_context, start_semantic
from tests.helpers.semantic_stub import SemanticStub
from tests.test_cache import Clock, make_cache, req, resp


def test_no_semantic_flag_is_strict():
    assert parse_cache_control("NO-SEMANTIC, ttl=5") == CacheRules(ttl=5, no_semantic=True)
    with pytest.raises(CacheControlError):
        parse_cache_control("no-semantic=1")


def test_context_keeps_prompt_identity_and_other_parameters():
    key = str(uuid4())
    a = req("  first question ", temperature=0)
    b = req("same question", temperature=0)
    prompt, digest = request_context(a, key, 2000)
    assert prompt == "  first question "
    assert request_context(b, key, 2000)[1] == digest
    assert request_context(b, str(uuid4()), 2000)[1] != digest
    assert request_context(req("same question", temperature=0, max_tokens=10), key, 2000)[1] != digest
    assert request_context(a, key, 2) is None
    assert request_context(req([{"type": "text", "text": "hello"}]), key, 2000) is None


@pytest.mark.asyncio
async def test_startup_never_selects_unapproved_model(monkeypatch):
    monkeypatch.setattr(settings, "semantic_cache_enabled", True)
    app = SimpleNamespace(state=SimpleNamespace())
    await start_semantic(app)
    assert app.state.semantic is None


@pytest.mark.asyncio
async def test_pointer_context_freshness_and_cooldown():
    clock = Clock()
    exact = make_cache(clock=clock)
    backend = SemanticStub()
    hook = SemanticHook(backend, clock=clock)
    key = str(uuid4())
    a = req("first question", temperature=0)
    b = req("same question", temperature=0)
    rules = CacheRules()
    first = await exact.lookup(a, key, rules)
    sem = await hook.lookup(exact, a, key, rules, first)
    assert sem.status == "MISS"
    assert await exact.store(first.key, resp(), "p", "m", "provider", semantic_context=sem.context)
    await hook.index(sem, first.key, 60)
    second = await exact.lookup(b, key, rules)
    match = await hook.lookup(exact, b, key, rules, second)
    assert match.status == "HIT" and match.entry.key == first.key
    assert await exact.fetch(first.key, "other-context", rules) is None
    assert await exact.fetch("breaker:unrelated", sem.context, rules) is None
    clock.advance(10)
    stale = await hook.lookup(exact, b, key, CacheRules(max_age=10), second)
    assert stale.status == "MISS"
    skip = await hook.lookup(exact, b, key, CacheRules(no_semantic=True), second)
    assert skip.status == "SKIP"
    backend.error = ConnectionError()
    failure = await hook.lookup(exact, b, key, rules, second)
    assert failure.status == "SKIP"
    calls = backend.calls
    await hook.lookup(exact, b, key, rules, second)
    assert backend.calls == calls
    backend.error = None
    clock.advance(10)
    assert (await hook.lookup(exact, b, key, rules, second)).status == "HIT"
    await exact.purge()
    assert (await hook.lookup(exact, b, key, rules, second)).status == "MISS"


@pytest.mark.asyncio
async def test_refresh_reindexes_without_search():
    exact = make_cache()
    backend = SemanticStub()
    hook = SemanticHook(backend)
    key = str(uuid4())
    request = req("first question", temperature=0)
    rules = CacheRules(no_cache=True, ttl=5)
    lookup = await exact.lookup(request, key, rules)
    prepared = await hook.lookup(exact, request, key, rules, lookup)
    assert prepared.refresh and backend.calls == 0
    assert await exact.store(lookup.key, resp(), "p", "m", "provider",
                             ttl=5, semantic_context=prepared.context)
    await hook.index(prepared, lookup.key, 5)
    assert len(backend.rows) == 1

    no_store = CacheRules(no_store=True)
    bypass = await exact.lookup(request, key, no_store)
    result = await hook.lookup(exact, request, key, no_store, bypass)
    assert result.context is None
    assert backend.calls == 0
