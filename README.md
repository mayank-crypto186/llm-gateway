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

- Docker Desktop with Docker Compose
- A Groq API key and/or Gemini API key for real provider requests

## Setup

Clone the repository:

```bash
git clone https://github.com/mayank-crypto186/llm-gateway.git
cd llm-gateway
```

Create your environment file:

```powershell
Copy-Item .env.example .env
```

Add your provider API key(s) to `.env`:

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

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_GATEWAY_API_KEY" \
  -d '{
    "model": "llama-3.3-70b-versatile",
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
  "model": "llama-3.3-70b-versatile",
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

## Running Tests

Run the test suite inside the application container:

```bash
docker compose exec app pytest -q
```

The current test suite contains 66 passing tests.

## Stopping the Services

```bash
docker compose down
```

To also remove persisted database volumes:

```bash
docker compose down -v
```

**Warning:** `docker compose down -v` deletes the persisted database data.