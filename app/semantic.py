"""Experimental semantic pointer hook; no production embedding model is selected."""
import asyncio
import hashlib
import logging
import math
import time
from dataclasses import dataclass
from uuid import UUID

from app.cache import CachedEntry, canonical_json, normalize_request
from app.config import settings

log = logging.getLogger("gateway.semantic")
POINTER_TYPE = "gateway-exact-pointer-v1"


def request_context(req, namespace: str, max_chars: int):
    # Do not flatten multipart messages or alter the original prompt identity.
    if not req.messages or req.messages[-1].role != "user":
        return None
    prompt = req.messages[-1].content
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > max_chars:
        return None
    material = normalize_request(req, "key:" + namespace)
    del material["messages"][-1]["content"]
    return prompt, hashlib.sha256(canonical_json(material)).hexdigest()


@dataclass(frozen=True)
class SemanticLookup:
    status: str
    reason: str | None = None
    entry: CachedEntry | None = None
    similarity: float | None = None
    namespace: str | None = None
    scope: object = None
    prompt: str | None = None
    context: str | None = None
    embedding: object = None
    refresh: bool = False


class SemanticHook:
    """Use the reviewed Day 2 backend without reimplementing its nearest-match policy."""

    def __init__(self, backend, *, max_chars=2000, timeout=0.25, clock=time.monotonic):
        self.backend = backend
        self.max_chars = max_chars
        self.timeout = timeout
        self.clock = clock
        if max_chars < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid semantic hook limits")
        self.unavailable_until = float("-inf")

    def _unavailable(self, exc):
        self.unavailable_until = self.clock() + 10
        log.warning("semantic_unavailable error=%s; bypassing for 10s", type(exc).__name__)
        return SemanticLookup("SKIP", "unavailable")

    async def lookup(self, exact, req, key_id, rules, lookup):
        if rules.no_semantic or rules.no_store:
            return SemanticLookup("SKIP", "directive")
        if lookup.status not in ("MISS", "REFRESH") or lookup.key is None:
            return SemanticLookup("SKIP", "exact_ineligible")
        if exact.scope != "key":
            return SemanticLookup("SKIP", "scope")
        if self.clock() < self.unavailable_until:
            return SemanticLookup("SKIP", "unavailable")
        try:
            namespace = str(UUID(key_id))
            fields = request_context(req, namespace, self.max_chars)
        except (ValueError, TypeError, AttributeError):
            return SemanticLookup("SKIP", "context")
        if fields is None:
            return SemanticLookup("SKIP", "context")
        prompt, digest = fields
        try:
            scope = self.backend.make_scope(req.model, params={
                "kind": POINTER_TYPE, "context": digest,
            })
            context = scope.digest
            base = dict(namespace=namespace, scope=scope, prompt=prompt, context=context)
            if lookup.status == "REFRESH":
                return SemanticLookup("SKIP", "refresh", refresh=True, **base)
            async with asyncio.timeout(self.timeout):
                found = await self.backend.lookup(namespace, scope, prompt)
                if found.embedding is None:
                    raise RuntimeError("semantic lookup unavailable")
                base["embedding"] = found.embedding
                hit = found.hit
                if hit is not None:
                    score = float(hit.score)
                    payload = hit.response
                    if (math.isfinite(score) and self.backend.threshold <= score <= 1.0
                            and isinstance(payload, dict)
                            and payload.get("type") == POINTER_TYPE
                            and payload.get("namespace") == namespace
                            and payload.get("context") == context):
                        entry = await exact.fetch(payload.get("ref"), context, rules)
                        if entry is not None:
                            return SemanticLookup("HIT", entry=entry, similarity=score)
                best = found.best_score
                if (not isinstance(best, (int, float)) or isinstance(best, bool)
                        or not math.isfinite(best) or not -1 <= best <= 1):
                    best = None
                return SemanticLookup("MISS", similarity=best, **base)
        except Exception as exc:
            # CancelledError is not caught: client cancellation must propagate.
            return self._unavailable(exc)

    async def index(self, prepared, ref, ttl):
        if prepared.context is None or self.clock() < self.unavailable_until:
            return
        if prepared.embedding is None and not prepared.refresh:
            return
        payload = {"type": POINTER_TYPE, "ref": ref,
                   "namespace": prepared.namespace, "context": prepared.context}
        kwargs = {} if prepared.refresh else {"embedding": prepared.embedding}
        try:
            async with asyncio.timeout(self.timeout):
                stored = await self.backend.store(
                    prepared.namespace, prepared.scope, prepared.prompt, payload,
                    ttl_s=ttl, **kwargs,
                )
                if stored is None:
                    raise RuntimeError("semantic write unconfirmed")
        except Exception as exc:
            self._unavailable(exc)

    async def purge(self):
        return await self.backend.purge_pointers()


def apply_semantic_headers(response, lookup):
    response.headers["X-Gateway-Cache-Semantic"] = lookup.status
    if lookup.status == "MISS" and lookup.similarity is not None:
        response.headers["X-Gateway-Cache-Similarity"] = f"{lookup.similarity:.6f}"
    if lookup.reason:
        response.headers["X-Gateway-Cache-Semantic-Reason"] = lookup.reason


async def start_semantic(app):
    app.state.semantic = None
    if settings.semantic_cache_enabled:
        log.warning("semantic cache remains disabled: no approved production embedding model")


async def stop_semantic(app):
    # The experimental backend borrows its pool; its test fixture owns cleanup.
    app.state.semantic = None
