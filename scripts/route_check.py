"""Show which tier a prompt would be routed to, without calling any provider.

    python -m scripts.route_check "What is the capital of France?"
    python -m scripts.route_check --file prompts.txt          # one prompt per line, with a summary
    python -m scripts.route_check --explain "Write a function that parses CSV"
    python -m scripts.route_check --override strong "hi"      # what an X-Gateway-Route header would do

Uses app/model_routes.yaml and app/routing_rules.yaml (or --models and --rules). Exit code 0 on
success, 1 on a bad option or configuration.
"""

import argparse
import sys
from pathlib import Path

from app.config import settings
from app.router import RouterConfigError, load_router
from app.routing import RoutingConfigError, UnknownTierError, decide, explain, extract_features, load_routing
from app.schemas import ChatCompletionRequest, ChatMessage

KNOWN_PROVIDERS = {"groq", "gemini"}


def _clip(text: str, width: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def build_request(model: str, text: str, system: str | None) -> ChatCompletionRequest:
    messages = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=text))
    return ChatCompletionRequest(model=model, messages=messages)


def _use_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv=None) -> int:
    if argv is None:
        _use_utf8()
    parser = argparse.ArgumentParser(prog="python -m scripts.route_check", description=__doc__.split("\n\n")[0])
    parser.add_argument("prompts", nargs="*", help="prompts to route")
    parser.add_argument("--file", help="a file with one prompt per line")
    parser.add_argument("--model", default="auto", help="the routed model (default: auto)")
    parser.add_argument("--system", help="a system prompt to include")
    parser.add_argument("--models", help="model_routes.yaml (default: the configured one)")
    parser.add_argument("--rules", help="routing_rules.yaml (default: the configured one)")
    parser.add_argument("--override", help="a tier, as an X-Gateway-Route header would send")
    parser.add_argument("--disabled", action="store_true", help="as if ROUTING_ENABLED=false")
    parser.add_argument("--explain", action="store_true", help="show which conditions of each rule fail")
    args = parser.parse_args(argv)

    try:
        router = load_router(KNOWN_PROVIDERS, args.models)
        table = load_routing(router, args.rules)
    except (RouterConfigError, RoutingConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    config = table.routes.get(args.model)
    if config is None:
        names = ", ".join(table.names()) or "none"
        print(f"error: '{args.model}' is not a routed model (routed models: {names})", file=sys.stderr)
        return 1

    prompts = list(args.prompts)
    if args.file:
        try:
            lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            print(f"error: cannot read {args.file}: {exc.strerror or exc}", file=sys.stderr)
            return 1
        prompts += [line.strip() for line in lines if line.strip()]
    if not prompts:
        print("error: give at least one prompt, or --file", file=sys.stderr)
        return 1

    override = (args.override.strip().lower() or None) if args.override and settings.routing_allow_override else None
    counts: dict = {}
    print(f"{'tier':<10}{'rule':<24}{'chars':>6}  prompt")
    for text in prompts:
        request = build_request(args.model, text, args.system)
        try:
            decision = decide(config, request, override=override, enabled=settings.routing_enabled and not args.disabled)
        except UnknownTierError as exc:
            print(f"error: unknown tier (valid tiers: {', '.join(exc.tiers)})", file=sys.stderr)
            return 1
        counts[decision.tier] = counts.get(decision.tier, 0) + 1
        print(f"{decision.tier:<10}{decision.rule:<24}{extract_features(request).chars:>6}  {_clip(text)}")
        if args.explain:
            for entry in explain(config, request):
                failed = entry["failed"]
                outcome = "matches" if not failed else "fails " + ", ".join(failed)
                print(f"    rule '{entry['rule']}' -> {entry['tier']}: {outcome}")

    total = len(prompts)
    summary = ", ".join(
        f"{tier} {count} ({count / total * 100:.0f}%)" for tier, count in sorted(counts.items())
    )
    print(f"\nSummary for '{args.model}' ({total} prompts): {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
