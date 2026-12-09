# Fake provider

OpenAI-compatible fake LLM backend with failure injection. Run it:

```bash
uvicorn tools.fake_provider.main:app --port 9000
```

## Control it

```bash
# fail the next 2 requests with 503
curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"fail_next":2,"error_status":503}'

# scripted sequence: 500, then 429 (with Retry-After: 2), then success
curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"script":["500","429","ok"],"retry_after":2}'

# 30% random failures (repeatable), 200ms +/- 50ms latency
curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"error_rate":0.3,"seed":1,"latency_ms":200,"jitter_ms":50}'

# cut streams after 2 chunks / make one request hang
curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"stream_cut_after":2}'
curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"script":["hang"],"hang_seconds":10}'

curl localhost:9000/_control            # current settings + call counts
curl -X POST localhost:9000/_control/reset
```

Per-request overrides: header `X-Fake-Status: 429`, header `X-Fake-Latency-Ms: 500`.

## Settings

| Setting | Meaning |
|---|---|
| latency_ms, jitter_ms | delay before answering |
| error_rate, error_status, seed | random failures (seed makes them repeatable) |
| fail_next | next N requests fail |
| script | list of outcomes used in order: "ok", a status like "500", or "hang" |
| retry_after | Retry-After header on 429 responses |
| hang_seconds | how long a "hang" lasts |
| stream_cut_after, stream_chunk_delay_ms | stream faults |
| reply_text | the text it answers with |

## In tests

The `fake_provider` fixture starts a real server on a free port and resets it between tests:

```python
async def test_retries_then_succeeds(fake_provider):
    fake_provider.set(fail_next=2, error_status=503)
    # point your adapter's base URL at fake_provider.base_url, call it, then:
    assert fake_provider.calls == 3
```
