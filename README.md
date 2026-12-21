# LLM Gateway

A multi-provider LLM gateway built with FastAPI. It provides an OpenAI-compatible API for accessing Groq and Gemini models.

## Features

- [x] OpenAI-compatible chat completions endpoint
- [x] Streaming chat responses
- [x] API-key authentication
- [x] Model listing endpoint
- [x] Groq and Gemini provider integrations
- [x] PostgreSQL-backed API key management
- [x] Docker Compose setup
- [x] Automated test suite

## Prerequisites

- Docker Desktop with Docker Compose and BuildKit enabled
- A Groq API key and/or Gemini API key for real provider requests

## Setup

Clone the repository:

```bash
git clone https://github.com/mayank-crypto186/llm-gateway.git
cd llm-gateway
```

Create a local environment file if one does not already exist:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For local testing without real credentials, skip to [Fake providers](#fake-providers).
For live requests, add your provider API key(s) to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API keys private. Do not commit `.env`.

Build and start the services:

```bash
docker compose up -d --build
docker compose ps
```

The API is available at `http://localhost:8000`.

### Fake providers

Use a fresh local setup with ports 8000, 9000, 5432 and 6379 free. The two modes share
container names and volumes. Check for existing services first and avoid running
`up` against a stack you need to preserve. Leave provider keys blank in `.env`.

```bash
docker ps -a
docker compose -f docker-compose.yml -f docker-compose.fake.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.fake.yml ps
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:8000/ready
```

The override routes Groq and Gemini to the local fake provider using dummy keys.
Use both `-f` arguments whenever starting fake mode. Starting with the base file
alone selects the live provider configuration. Create a gateway key below and send
chat requests to port 8000. Inspect fake call counts at `GET http://127.0.0.1:9000/_control`.
The [fake-provider guide](tools/fake_provider/README.md) describes failure injection.

## API Key Management

Create an API key:

```bash
docker compose exec app python -m scripts.manage_keys create --name demo
```

The raw key is displayed only once. Save it securely.

List API keys:

```bash
docker compose exec app python -m scripts.manage_keys list
```

Revoke a key:

```bash
docker compose exec app python -m scripts.manage_keys revoke --id YOUR_KEY_ID
```

Use the generated key as a Bearer token when calling protected endpoints.

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### List Available Models

```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer YOUR_GATEWAY_API_KEY"
```

### Chat Completion

This live example uses `openai/gpt-oss-20b` and requires a Groq API key.
If you only have a Gemini key, choose a Gemini model or a route configured for Gemini
in [the routing table](app/model_routes.yaml).

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_GATEWAY_API_KEY" \
  -d '{
    "model": "openai/gpt-oss-20b",
    "messages": [
      {"role": "user", "content": "Say hello in one sentence."}
    ]
  }'
```

Example response shape (illustrative; actual output depends on the provider):

```json
{
  "id": "chatcmpl-example",
  "object": "chat.completion",
  "model": "openai/gpt-oss-20b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ]
}
```

### Streaming

Add `"stream": true` to the chat completion request body and use `curl -N` to view streamed output without buffering.

## Reliability

- Transient errors get up to two retries per target by default, with exponential
  backoff, jitter and support for numeric `Retry-After` values.
- Use `"model": "default"` for ordered fallback across eligible targets in
  [the routing table](app/model_routes.yaml). After streaming begins, failures
  produce an SSE error without `[DONE]`. The gateway does not restart the stream.
- Per-provider circuit breakers skip failing providers and allow a recovery
  probe after cooldown. Redis shares breaker state across gateway processes.
- `GET /ready` checks PostgreSQL and configured Redis connectivity.
  `GET /v1/providers/status` requires a gateway key and reports observed
  provider health and breaker state.

## Running Tests

Day 7 verification on main (`fbc7130`) recorded **357 passing tests**.
From the repository root, build the dedicated test image and run it in isolation.
No running Compose services, provider credentials or environment file are required.

```bash
docker build --target test -t llm-gateway-tests:day7 .
docker run --rm --network none llm-gateway-tests:day7
```

The default Docker build produces the runtime image. For local development,
run these commands in a fresh virtual environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m pyflakes app tests
```

## Stopping the Services

For fake mode, stop the stack with both Compose files:

```bash
docker compose -f docker-compose.yml -f docker-compose.fake.yml stop
```

For the standard stack:

```bash
docker compose down
```

To also remove persisted database volumes:

```bash
docker compose down -v
```

**Warning:** `docker compose down -v` deletes the persisted database data.

### Model availability and migration

The Week 3 Day 2 update removes two model IDs that are no
longer available through our current provider setup.

| Removed model | Recommended replacement |
|---|---|
| `gemini-3.7-flash` | `gemini-3.8-flash` |
| `llama-3.1-8b-instant` | `openai/gpt-oss-20b` |

This is a breaking change for clients explicitly requesting
the removed model IDs.

Existing requests for these models return HTTP 404 with
the `model_not_found` error code.

Clients should update their configured model names or query
`GET /v1/models` to discover supported models.

The `default` model group remains available for automatic
provider routing and fallback.

Removed models are not silently mapped to replacement models,
because their capabilities, behavior and pricing may differ.

## Load Testing

The gateway includes Locust-based concurrency tests for per-key
rate-limiter correctness, including burst, steady, isolation,
and multi-instance scenarios.

See [Load Testing Guide](loadtests/README.md) for setup,
execution instructions and result interpretation.