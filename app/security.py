"""API key generation and hashing.

Raw keys are shown to the user exactly once. Only the SHA-256 hash is stored.
SHA-256 (no salt, no slow KDF) is fine here because gateway keys are long random
strings, unlike human passwords, so they cannot be brute-forced or looked up in
rainbow tables.
"""
import hashlib
import secrets

KEY_PREFIX = "gw_"
PREFIX_DISPLAY_LEN = 8  # chars of the key kept in the DB for display/logging


def generate_api_key() -> str:
    """Return a new random key like 'gw_Xk3...' (about 43 random chars after the prefix)."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of the key. This is what goes in api_keys.key_hash."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def display_prefix(raw_key: str) -> str:
    """Short, safe-to-log prefix of the key (stored in api_keys.key_prefix)."""
    return raw_key[:PREFIX_DISPLAY_LEN]
