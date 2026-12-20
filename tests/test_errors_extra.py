from app.errors import error_body


def test_error_body_without_extra_is_unchanged():
    assert error_body("m", "t", "c") == {"error": {"message": "m", "type": "t", "code": "c"}}


def test_error_body_merges_extra_fields():
    body = error_body("m", "t", "c", {"budget": "daily"})
    assert body["error"]["budget"] == "daily" and body["error"]["code"] == "c"
