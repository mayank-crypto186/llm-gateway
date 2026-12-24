import asyncio
import fnmatch


class FakeRedis:
    """Just enough of redis.asyncio for the cache: get, set(ex=...), scan_iter and unlink."""

    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.ttls: dict[str, int | None] = {}
        self.calls: list[tuple] = []
        self.deleted_batches: list[int] = []
        self.error: Exception | None = None  # raised by every call when set
        self.delay: float = 0.0  # seconds every call takes

    async def _before(self, *call):
        self.calls.append(call)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error

    async def get(self, name):
        await self._before("get", name)
        return self.data.get(name)

    async def set(self, name, value, ex=None, **kwargs):
        await self._before("set", name)
        self.data[name] = value if isinstance(value, bytes) else str(value).encode("utf-8")
        self.ttls[name] = ex
        return True

    async def scan_iter(self, match=None, count=None):
        await self._before("scan_iter", match)
        for name in list(self.data):
            if match is None or fnmatch.fnmatchcase(name, match):
                yield name.encode("utf-8")  # real Redis returns bytes

    async def unlink(self, *names):
        await self._before("unlink", len(names))
        self.deleted_batches.append(len(names))
        removed = 0
        for name in names:
            key = name.decode("utf-8") if isinstance(name, bytes) else name
            if self.data.pop(key, None) is not None:
                self.ttls.pop(key, None)
                removed += 1
        return removed

    delete = unlink