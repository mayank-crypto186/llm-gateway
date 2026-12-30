"""Routing rules: choose a model tier from the content of a request.

A routed model (for example "auto", defined in app/routing_rules.yaml) has named tiers, each
pointing at a model or group from app/model_routes.yaml, an ordered list of rules, and a default
tier. The first rule whose conditions all hold picks the tier; if none does, the default tier is
used (normally the strong one). A request therefore goes to the cheap tier only when a rule
explicitly says it is simple enough.

Rules are plain heuristics on the text, so they are deterministic and explainable: the same
request always gets the same tier. Size conditions count all message text. Keyword conditions look
at the LAST USER MESSAGE (what is being asked now) and match as lowercase substrings ("analy"
matches analyse, analysis and analyze). A keyword that matches by accident sends the request to
the strong tier, which is the safe direction. Keyword lists are English: prompts in other
languages are routed on size alone.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from app.config import settings
from app.providers.base import ProviderError

logger = logging.getLogger("gateway.routing")

DEFAULT_RULES_PATH = Path(__file__).with_name("routing_rules.yaml")
ROUTE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
TIER_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
RULE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}")
RESERVED_RULE_NAMES = ("default", "override", "disabled")  # what a decision reports when no rule decided
MAX_RULES = 20
MAX_KEYWORDS = 50
MAX_KEYWORD_LENGTH = 64

_INT_CONDITIONS = ("max_chars", "min_chars", "max_messages", "min_messages")
_LIST_CONDITIONS = ("contains_any", "contains_none")
_BOOL_CONDITIONS = ("code_block", "non_text", "has_system")
KNOWN_CONDITIONS = (*_INT_CONDITIONS, *_LIST_CONDITIONS, *_BOOL_CONDITIONS)


class RoutingConfigError(ValueError):
    """The routing rules file is invalid."""


class UnknownTierError(ValueError):
    """An override named a tier that the route does not have."""

    def __init__(self, tiers):
        super().__init__("unknown tier")
        self.tiers = tuple(tiers)


@dataclass(frozen=True)
class Rule:
    name: str
    tier: str
    conditions: dict


@dataclass(frozen=True)
class RouteConfig:
    name: str
    default: str
    tiers: dict  # tier name -> the model or group it points at
    rules: tuple


# ---------- validating the configuration ----------
def _whole_number(label, key, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RoutingConfigError(f"{label}: '{key}' must be a whole number, 0 or more")
    return value


def _words(label, key, value):
    if not isinstance(value, list) or not value:
        raise RoutingConfigError(f"{label}: '{key}' must be a non-empty list of words or phrases")
    if len(value) > MAX_KEYWORDS:
        raise RoutingConfigError(f"{label}: '{key}' has more than {MAX_KEYWORDS} entries")
    words = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise RoutingConfigError(
                f"{label}: '{key}' entries must be non-empty text "
                "(quote the words no, yes, on and off in YAML)"
            )
        word = item.strip().lower()
        if len(word) > MAX_KEYWORD_LENGTH:
            raise RoutingConfigError(
                f"{label}: an entry of '{key}' is longer than {MAX_KEYWORD_LENGTH} characters"
            )
        if word not in words:
            words.append(word)
    return tuple(words)


def _parse_conditions(label, when) -> dict:
    if not isinstance(when, dict) or not when:
        raise RoutingConfigError(
            f"{label}: 'when' must list at least one condition "
            "(use the route's 'default' tier for a catch-all)"
        )
    conditions = {}
    for key, value in when.items():
        key = str(key)
        if key in _INT_CONDITIONS:
            conditions[key] = _whole_number(label, key, value)
        elif key in _LIST_CONDITIONS:
            conditions[key] = _words(label, key, value)
        elif key in _BOOL_CONDITIONS:
            if not isinstance(value, bool):
                raise RoutingConfigError(f"{label}: '{key}' must be true or false")
            conditions[key] = value
        else:
            raise RoutingConfigError(
                f"{label}: unknown condition '{key}' (known: {', '.join(KNOWN_CONDITIONS)})"
            )
    for low, high in (("min_chars", "max_chars"), ("min_messages", "max_messages")):
        if low in conditions and high in conditions and conditions[low] > conditions[high]:
            raise RoutingConfigError(f"{label}: {low} is greater than {high}, so it can never match")
    return conditions


def parse_route(name: str, data, is_target: Callable[[str], bool]) -> RouteConfig:
    """Validate one route. `is_target(name)` says whether a model or group of that name exists."""
    if not isinstance(name, str) or not ROUTE_NAME.fullmatch(name):
        raise RoutingConfigError("Route names must be non-empty identifiers without #")
    where = f"Route '{name}'"
    if not isinstance(data, dict):
        raise RoutingConfigError(f"{where} must be a mapping")
    unknown = sorted(str(key) for key in set(data) - {"default", "tiers", "rules"})
    if unknown:
        raise RoutingConfigError(f"{where} has unknown settings: {', '.join(unknown)}")

    raw_tiers = data.get("tiers")
    if not isinstance(raw_tiers, dict) or not raw_tiers:
        raise RoutingConfigError(f"{where} needs a 'tiers' mapping (tier name -> model or group)")
    tiers = {}
    for tier, target in raw_tiers.items():
        if not isinstance(tier, str) or not TIER_NAME.fullmatch(tier):
            raise RoutingConfigError(
                f"{where}: tier names use lowercase letters, digits, - and _ (at most 32): '{tier}'"
            )
        if not isinstance(target, str) or not is_target(target):
            raise RoutingConfigError(
                f"{where}: tier '{tier}' must point to a model or group defined in model_routes.yaml"
            )
        tiers[tier] = target

    default = data.get("default")
    if not isinstance(default, str) or default not in tiers:
        raise RoutingConfigError(f"{where}: 'default' must name one of its tiers ({', '.join(tiers)})")

    raw_rules = data.get("rules")
    if raw_rules is None:
        raw_rules = []
    if not isinstance(raw_rules, list) or len(raw_rules) > MAX_RULES:
        raise RoutingConfigError(f"{where}: 'rules' must be a list of at most {MAX_RULES} rules")
    rules, seen = [], set()
    for index, raw in enumerate(raw_rules, start=1):
        label = f"{where} rule {index}"
        if not isinstance(raw, dict) or set(raw) - {"name", "tier", "when"}:
            raise RoutingConfigError(f"{label} must be a mapping with only 'name', 'tier' and 'when'")
        rule_name = raw.get("name")
        if not isinstance(rule_name, str) or not RULE_NAME.fullmatch(rule_name):
            raise RoutingConfigError(
                f"{label}: needs a 'name' made of letters, digits, spaces and - _ . (at most 64)"
            )
        if rule_name in seen or rule_name in RESERVED_RULE_NAMES:
            raise RoutingConfigError(f"{label}: the name '{rule_name}' is already used or reserved")
        seen.add(rule_name)
        tier = raw.get("tier")
        if not isinstance(tier, str) or tier not in tiers:
            raise RoutingConfigError(
                f"{label}: 'tier' must name one of the route's tiers ({', '.join(tiers)})"
            )
        conditions = _parse_conditions(f"{label} ('{rule_name}')", raw.get("when"))
        rules.append(Rule(rule_name, tier, conditions))
    return RouteConfig(name, default, tiers, tuple(rules))


# ---------- reading a request ----------
@dataclass(frozen=True)
class Features:
    chars: int  # characters of text in all messages
    messages: int
    last_user: str  # the last user message, lowercase
    code_block: bool  # a ``` fence appears somewhere
    non_text: bool  # a message has content other than text (images...)
    has_system: bool


def _text_of(content) -> tuple[str, bool]:
    """(the text of a message's content, whether it also has non-text parts)."""
    if content is None:
        return "", False
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        texts, other = [], False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            else:
                other = True
        return "\n".join(texts), other
    return "", True


def extract_features(req) -> Features:
    chars, non_text, code_block, has_system = 0, False, False, False
    last_user = ""
    for message in req.messages:
        text, other = _text_of(message.content)
        chars += len(text)
        non_text = non_text or other
        code_block = code_block or "```" in text
        has_system = has_system or message.role == "system"
        if message.role == "user":
            last_user = text
    return Features(chars, len(req.messages), last_user.lower(), code_block, non_text, has_system)


_CHECKS = {
    "max_chars": lambda f, v: f.chars <= v,
    "min_chars": lambda f, v: f.chars >= v,
    "max_messages": lambda f, v: f.messages <= v,
    "min_messages": lambda f, v: f.messages >= v,
    "contains_any": lambda f, v: any(word in f.last_user for word in v),
    "contains_none": lambda f, v: not any(word in f.last_user for word in v),
    "code_block": lambda f, v: f.code_block == v,
    "non_text": lambda f, v: f.non_text == v,
    "has_system": lambda f, v: f.has_system == v,
}


def failed_conditions(conditions: dict, features: Features) -> list:
    """The names of the conditions that do not hold (an empty list: the rule matches)."""
    return [key for key, value in conditions.items() if not _CHECKS[key](features, value)]


# ---------- deciding ----------
@dataclass(frozen=True)
class Decision:
    tier: str
    rule: str  # a rule's name, or "default", "override" or "disabled"
    target: str  # the model or group the tier points at
    features: Features | None = None


def decide(route: RouteConfig, req, *, override: str | None = None, enabled: bool = True) -> Decision:
    """Pick the tier for a request. Raises UnknownTierError if `override` is not one of the tiers."""
    if not enabled:
        return Decision(route.default, "disabled", route.tiers[route.default])
    if override is not None:
        if override not in route.tiers:
            raise UnknownTierError(route.tiers)
        return Decision(override, "override", route.tiers[override])
    features = extract_features(req)
    for rule in route.rules:
        if not failed_conditions(rule.conditions, features):
            return Decision(rule.tier, rule.name, route.tiers[rule.tier], features)
    return Decision(route.default, "default", route.tiers[route.default], features)


def explain(route: RouteConfig, req) -> list:
    """For each rule, which conditions fail (an empty list means it matches)."""
    features = extract_features(req)
    return [
        {"rule": rule.name, "tier": rule.tier, "failed": failed_conditions(rule.conditions, features)}
        for rule in route.rules
    ]


# ---------- routing a request ----------
@dataclass(frozen=True)
class Routed:
    targets: list  # what to call, in fallback order
    tier: str | None = None  # set for a routed model
    rule: str | None = None
    cache_model: str = ""  # the model name the response cache keys on ("auto#cheap" for a routed model)


class RoutingTable:
    def __init__(self, routes: dict):
        self.routes = routes

    def names(self) -> list:
        return sorted(self.routes)

    def route(self, router, req, *, override: str | None = None, enabled: bool = True) -> Routed:
        """Resolve the targets for a request. A model that is not routed resolves as before
        (and ignores `override`); an unknown model raises the router's 404."""
        config = self.routes.get(req.model)
        if config is None:
            return Routed(router.resolve(req.model), cache_model=req.model)
        if override is not None:
            override = override.strip().lower() or None
        try:
            decision = decide(config, req, override=override, enabled=enabled)
        except UnknownTierError as exc:
            raise ProviderError(
                400,
                "invalid_route_override",
                f"Unknown route tier for model '{config.name}'. Valid tiers: {', '.join(exc.tiers)}.",
                False,
            ) from None
        targets = router.resolve(decision.target)
        features = decision.features
        logger.info(
            "route_decision model=%s tier=%s rule=%s chars=%s messages=%s",
            config.name,
            decision.tier,
            decision.rule,
            features.chars if features else "-",
            features.messages if features else "-",
        )
        return Routed(targets, decision.tier, decision.rule, f"{config.name}#{decision.tier}")


def build_routing(data, router) -> RoutingTable:
    """Validate the parsed routing rules against the models and groups the router knows."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise RoutingConfigError("The routing rules must be a mapping with a 'routes' section")
    unknown = sorted(str(key) for key in set(data) - {"routes"})
    if unknown:
        raise RoutingConfigError(f"Unknown sections in the routing rules: {', '.join(unknown)}")
    raw_routes = data.get("routes")
    if raw_routes is None:
        raw_routes = {}
    if not isinstance(raw_routes, dict):
        raise RoutingConfigError("'routes' must be a mapping")
    known = set(router.models) | set(router.groups)
    routes = {}
    for name, entry in raw_routes.items():
        config = parse_route(name, entry, lambda target: target in known)
        if name in known:
            raise RoutingConfigError(f"Route '{name}' has the same name as a model or group")
        for tier in config.tiers:
            if f"{name}#{tier}" in known:
                raise RoutingConfigError(f"Route '{name}' tier '{tier}' collides with a model or group cache identity")
        routes[name] = config
    return RoutingTable(routes)


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in result:
                    raise yaml.constructor.ConstructorError(
                        None, None, "duplicate mapping key", key_node.start_mark
                    )
                result[key] = self.construct_object(value_node, deep=deep)
            except TypeError as exc:
                raise yaml.constructor.ConstructorError(
                    None, None, "invalid mapping key", key_node.start_mark
                ) from exc
        return result


def load_routing(router, path=None) -> RoutingTable:
    """Load the routing rules (settings.routing_rules_path, else the default file)."""
    file = Path(path or settings.routing_rules_path or DEFAULT_RULES_PATH)
    try:
        data = yaml.load(file.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except OSError as exc:
        raise RoutingConfigError(f"Cannot read the routing rules {file}: {exc.strerror or exc}") from exc
    except (yaml.YAMLError, UnicodeError) as exc:
        raise RoutingConfigError(f"The routing rules {file} are not valid YAML: {exc}") from exc
    try:
        return build_routing(data, router)
    except RoutingConfigError as exc:
        raise RoutingConfigError(f"{file}: {exc}") from None


def route_request(state, req, *, override: str | None = None, enabled: bool = True) -> Routed:
    """What the endpoint calls: route through app.state.routing if it exists, else just resolve."""
    table = getattr(state, "routing", None)
    if table is None:
        return Routed(state.router.resolve(req.model), cache_model=req.model)
    return table.route(state.router, req, override=override, enabled=enabled)


def apply_route_headers(response, routed: Routed) -> None:
    """Say which tier answered and why (only for a routed model). Works for any response object."""
    if routed.tier is not None:
        response.headers["X-Gateway-Route-Tier"] = routed.tier
        response.headers["X-Gateway-Route-Rule"] = routed.rule or ""
