import io
import json
import logging

from app.logging_setup import JsonFormatter, request_id_var, setup_logging


def test_response_has_generated_request_id(client, auth_headers):
    r = client.get("/v1/models", headers=auth_headers)
    rid = r.headers["x-request-id"]
    assert len(rid) == 32  # uuid4 hex


def test_each_request_gets_a_different_id(client, auth_headers):
    a = client.get("/v1/models", headers=auth_headers).headers["x-request-id"]
    b = client.get("/v1/models", headers=auth_headers).headers["x-request-id"]
    assert a != b


def test_client_supplied_id_is_kept(client, auth_headers):
    r = client.get("/v1/models", headers={**auth_headers, "X-Request-ID": "trace-abc-12345"})
    assert r.headers["x-request-id"] == "trace-abc-12345"


def test_unsafe_client_id_is_replaced(client, auth_headers):
    r = client.get("/v1/models", headers={**auth_headers, "X-Request-ID": "bad id with spaces!!"})
    assert r.headers["x-request-id"] != "bad id with spaces!!"
    assert len(r.headers["x-request-id"]) == 32


def test_error_responses_also_carry_request_id(client):
    r = client.get("/v1/models")  # no key -> 401
    assert r.status_code == 401
    assert "x-request-id" in r.headers


def test_access_log_has_request_id_and_status(client, auth_headers, caplog):
    setup_logging()
    with caplog.at_level(logging.INFO, logger="gateway"):
        r = client.get("/v1/models", headers=auth_headers)
    records = [rec for rec in caplog.records if rec.name == "gateway.access"]
    assert len(records) == 1
    rec = records[0]
    assert rec.request_id == r.headers["x-request-id"]
    assert rec.status == 200
    assert rec.path == "/v1/models"
    assert rec.duration_ms >= 0


def test_json_formatter_output_is_valid_json_with_extras():
    stream = io.StringIO()
    logger = setup_logging(stream=stream)
    # setup_logging only adds one handler per process; use a fresh logger for isolation
    test_logger = logging.getLogger("gateway.test")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.INFO)
    token = request_id_var.set("req-123456")
    try:
        test_logger.info("provider call", extra={"provider": "groq", "latency_ms": 12.5})
    finally:
        request_id_var.reset(token)
    line = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert line["msg"] == "provider call"
    assert line["request_id"] == "req-123456"
    assert line["provider"] == "groq"
    assert line["latency_ms"] == 12.5
    assert line["level"] == "INFO"
