from app.security import display_prefix, generate_api_key, hash_api_key


def test_key_has_prefix_and_is_long():
    key = generate_api_key()
    assert key.startswith("gw_")
    assert len(key) > 40


def test_keys_are_unique():
    assert len({generate_api_key() for _ in range(1000)}) == 1000


def test_hash_is_deterministic_and_hex():
    key = "gw_example"
    h = hash_api_key(key)
    assert h == hash_api_key(key)
    assert len(h) == 64
    int(h, 16)  # valid hex


def test_hash_differs_for_different_keys():
    assert hash_api_key("gw_a") != hash_api_key("gw_b")


def test_hash_does_not_contain_raw_key():
    key = generate_api_key()
    assert key not in hash_api_key(key)


def test_display_prefix_is_short_and_part_of_key():
    key = generate_api_key()
    p = display_prefix(key)
    assert key.startswith(p)
    assert len(p) == 8
