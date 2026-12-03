import asyncio

from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.schemas import ChatCompletionRequest, ChatMessage

MODELS = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
ATTEMPTS_PER_MODEL = 4
WAIT_SECONDS = 15


async def main():
    provider = GeminiProvider()
    for model in MODELS:
        req = ChatCompletionRequest(
            model=model,
            messages=[
                ChatMessage(role="system", content="Answer in one short sentence."),
                ChatMessage(role="user", content="What is an LLM gateway?"),
            ],
        )
        for attempt in range(1, ATTEMPTS_PER_MODEL + 1):
            try:
                resp = await provider.chat(req)
                print(f"SUCCESS with {model} on attempt {attempt}:")
                print(resp.model_dump_json(indent=2))
                await provider.aclose()
                return
            except ProviderError as e:
                print(f"{model} attempt {attempt}: {e.code} ({e.status_code}) - {e.message[:80]}")
                if not e.retryable:
                    break  # no point retrying a client or auth error
                await asyncio.sleep(WAIT_SECONDS)
    print("No model answered. Google looks congested right now; try again later.")
    await provider.aclose()


asyncio.run(main())