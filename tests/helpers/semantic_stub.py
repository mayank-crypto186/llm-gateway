"""Controlled semantic backend for request-path tests, not an embedding model."""
import hashlib
from types import SimpleNamespace


class SemanticStub:
    threshold = 0.95

    def __init__(self):
        self.rows = {}
        self.calls = 0
        self.error = None

    def make_scope(self, model, params):
        return SimpleNamespace(digest=hashlib.sha256(repr((model, params)).encode()).hexdigest())

    async def lookup(self, namespace, scope, prompt):
        self.calls += 1
        if self.error is not None:
            raise self.error
        # Only explicitly supplied test paraphrases are treated as alike.
        hit = self.rows.get((namespace, scope.digest))
        if prompt not in ("first question", "same question"):
            hit = None
        return SimpleNamespace(hit=hit, embedding=[1], best_score=hit.score if hit else None)

    async def store(self, namespace, scope, prompt, response, **kwargs):
        self.rows[(namespace, scope.digest)] = SimpleNamespace(score=0.98, response=response)
        return 1

    async def purge_pointers(self):
        count = len(self.rows)
        self.rows.clear()
        return count
