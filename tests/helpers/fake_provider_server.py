"""Runs the fake provider as a real HTTP server in a background thread.

A real server (not an in-process mock) means it works with ANY adapter or client code:
just point the adapter's base URL at `fake.base_url`.
"""
import socket
import threading
import time

import httpx
import uvicorn

from tools.fake_provider.main import app as default_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeProvider:
    def __init__(self, app=None):
        self.port = _free_port()
        self.app = app or default_app
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    def start(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return
            time.sleep(0.05)
        raise RuntimeError("fake provider did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=3)

    # --- control helpers (sync, safe to call from async tests) ---
    def set(self, **settings):
        r = httpx.post(f"{self.base_url}/_control", json=settings)
        r.raise_for_status()

    def reset(self):
        httpx.post(f"{self.base_url}/_control/reset").raise_for_status()

    async def wait_until_held(self, timeout: float = 5.0) -> bool:
        """Wait until a request reaches a fake provider configured with hold_response."""
        import asyncio

        event = self.app.state.fake_provider.request_started
        return await asyncio.to_thread(event.wait, timeout)

    def release_held_request(self):
        """Release a request blocked by the hold_response test control."""
        self.app.state.fake_provider.release_request.set()

    def stats(self) -> dict:
        return httpx.get(f"{self.base_url}/_control").json()["stats"]

    @property
    def calls(self) -> int:
        return self.stats()["total"]
