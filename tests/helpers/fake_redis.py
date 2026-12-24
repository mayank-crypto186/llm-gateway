import asyncio


class FakeRedis:
    """Just enough of redis.asyncio for the cache: get and set(ex=...)."""

    def __init__(self):
        self.data: dict[str, bytes] = {}
        self.ttls: dict[str, int | None] = {}
        self.calls: list[tuple] = []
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