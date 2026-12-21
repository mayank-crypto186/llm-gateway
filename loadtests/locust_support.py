"""Testable, dependency-free lifecycle helpers for Locust."""
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

PROTOCOL = "fake-only-v1"


@dataclass
class LoadKey:
    label: str
    key_id: str
    token: str
    rpm: int


def local_origin(raw):
    """Require a plain loopback HTTP origin; never follow remote target overrides."""
    try:
        url = urlsplit(raw)
        if (
            url.scheme != "http"
            or url.hostname not in ("localhost", "127.0.0.1", "::1")
            or url.username is not None or url.password is not None
            or url.path not in ("", "/") or url.query or url.fragment
            or (url.port is not None and not 1 <= url.port <= 65535)
        ):
            raise ValueError("invalid origin")
        host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
        return f"http://{host}" + (f":{url.port}" if url.port is not None else "")
    except ValueError:
        raise ValueError("Load tests require a loopback HTTP origin without credentials or paths") from None


def preflight(admin, host, other_hosts, model):
    """Validate EVERY destination before the first state-changing HTTP call."""
    primary = local_origin(host)
    targets = tuple(dict.fromkeys(local_origin(h) for h in other_hosts)) or (primary,)
    for target in dict.fromkeys((primary, *targets)):
        response = admin("GET", target, "/admin/loadtest/preflight", params={"model": model})
        if response.status_code != 200:
            raise RuntimeError(f"Fake-provider preflight rejected at {target}: HTTP {response.status_code}")
        body = response.json()
        if (
            not isinstance(body, dict) or body.get("fake_only") is not True
            or body.get("protocol") != PROTOCOL or body.get("model") != model
        ):
            raise RuntimeError(f"Fake-provider preflight not verified at {target}")
    return primary, targets


def create_key(admin, host, keys, attempted, label, rpm, run_id):
    name = f"loadtest-{run_id}-{label}"
    attempted.add(name)
    response = admin("POST", host, "/admin/keys", json={"name": name, "rate_limit": rpm})
    if response.status_code != 201:
        raise RuntimeError(f"creating key {label} failed: HTTP {response.status_code}")
    body = response.json()
    key_id = str(UUID(body["id"]))
    # Record the UUID before checking the remaining fields, so partial responses
    # cannot strand a known key. Never print the raw key or response body.
    keys[label] = LoadKey(label, key_id, "", rpm)
    attempted.discard(name)
    token = body.get("key")
    if not isinstance(token, str) or not token or body.get("revoked") is not False:
        raise RuntimeError(f"creating key {label} returned incomplete data")
    keys[label].token = token


def recover_unknown_keys(admin, host, keys, attempted):
    """Best-effort lookup by exact, unique run names after an ambiguous create."""
    if not attempted:
        return True
    try:
        offset = 0
        while True:
            response = admin("GET", host, "/admin/keys", params={"limit": 200, "offset": offset})
            if response.status_code != 200:
                return False
            body = response.json()
            data = body["data"]
            if not isinstance(data, list):
                return False
            for row in data:
                name = row.get("name")
                if name in attempted:
                    key_id = str(UUID(row["id"]))
                    keys[name] = LoadKey(name, key_id, "", 0)
                    attempted.discard(name)
            if not attempted or body.get("has_more") is not True:
                break
            if not data:
                return False
            offset += len(data)
    except Exception:
        return False
    return not attempted


def revoke_all(admin, host, keys, attempted, report=print):
    """Attempt every known key; retain failures for a final retry."""
    success = True
    if not recover_unknown_keys(admin, host, keys, attempted):
        success = False
        report(f"Could not confirm creation/cleanup of test keys: {', '.join(sorted(attempted))}")
    for label, key in list(keys.items()):
        try:
            response = admin("POST", host, f"/admin/keys/{key.key_id}/revoke")
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            body = response.json()
            if not isinstance(body, dict) or body.get("revoked") is not True or body.get("id") != key.key_id:
                raise ValueError("revocation was not confirmed")
        except Exception as exc:
            report(f"Could not confirm revocation of {label} ({key.key_id}): {type(exc).__name__}")
            success = False
        else:
            del keys[label]
            report(f"Verified revocation of {label} ({key.key_id})")
    return success


def finish_run(evaluate, cleanup, report=print):
    """Always execute cleanup even when analysis or reporting raises."""
    success = False
    try:
        success = bool(evaluate())
    except Exception as exc:
        report(f"Load-test evaluation failed: {type(exc).__name__}")
    finally:
        try:
            cleaned = cleanup()
        except Exception as exc:
            report(f"Load-test cleanup failed: {type(exc).__name__}")
            cleaned = False
    return success and cleaned
