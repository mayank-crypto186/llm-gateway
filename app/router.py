from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import settings
from app.providers.base import ProviderError

DEFAULT_ROUTES_PATH = Path(__file__).with_name("model_routes.yaml")


class RouterConfigError(ValueError):
    """The routing config is missing or invalid. Raised at startup."""


@dataclass(frozen=True)
class Target:
    """One place to send a request: a provider and the model name it understands."""

    provider: str
    model: str


class Router:
    def __init__(self, models: dict[str, str], groups: dict[str, list[Target]]):
        self.models = models  # model name -> provider
        self.groups = groups  # group name -> ordered targets

    def resolve(self, name: str) -> list[Target]:
        """Return the ordered targets for a requested model name.

        A group returns its whole chain, a direct model returns one target, and
        anything else is a 404 model_not_found.
        """
        if name in self.groups:
            return list(self.groups[name])
        if name in self.models:
            return [Target(self.models[name], name)]
        raise ProviderError(
            404,
            "model_not_found",
            f"The model '{name}' does not exist or is not supported",
            False,
        )

    def names(self) -> list[str]:
        """Every name a client can use (direct models and groups)."""
        return sorted({*self.models, *self.groups})


def build_router(data, known_providers: set[str]) -> Router:
    """Validate a parsed config and build a Router. Raises RouterConfigError."""
    if not isinstance(data, dict):
        raise RouterConfigError(
            "Routing config must be a mapping with 'models' and/or 'groups'"
        )
    models_raw = data.get("models") or {}
    groups_raw = data.get("groups") or {}
    if not isinstance(models_raw, dict) or not isinstance(groups_raw, dict):
        raise RouterConfigError("'models' and 'groups' must both be mappings")

    def check_provider(provider, where: str) -> str:
        if provider not in known_providers:
            raise RouterConfigError(
                f"{where} uses unknown provider {provider!r} "
                f"(known: {sorted(known_providers)})"
            )
        return provider

    models: dict[str, str] = {}
    for name, provider in models_raw.items():
        models[str(name)] = check_provider(provider, f"Model '{name}'")

    groups: dict[str, list[Target]] = {}
    for name, entries in groups_raw.items():
        name = str(name)
        if name in models:
            raise RouterConfigError(
                f"Group '{name}' has the same name as a model; names must be unique"
            )
        if not isinstance(entries, list) or not entries:
            raise RouterConfigError(f"Group '{name}' must be a non-empty list of targets")
        targets = []
        for i, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or not entry.get("provider")
                or not entry.get("model")
            ):
                raise RouterConfigError(
                    f"Group '{name}' target {i} needs both 'provider' and 'model'"
                )
            provider = check_provider(entry["provider"], f"Group '{name}' target {i}")
            targets.append(Target(provider, str(entry["model"])))
        groups[name] = targets

    if not models and not groups:
        raise RouterConfigError("Routing config defines no models or groups")
    return Router(models, groups)


def load_router(known_providers: set[str], path: str | Path | None = None) -> Router:
    """Load the routing YAML (settings.model_routes_path, else the default file)."""
    file = Path(path or settings.model_routes_path or DEFAULT_ROUTES_PATH)
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except OSError as e:
        raise RouterConfigError(f"Cannot read routing config {file}: {e}") from e
    except yaml.YAMLError as e:
        raise RouterConfigError(f"Routing config {file} is not valid YAML: {e}") from e
    try:
        return build_router(data, known_providers)
    except RouterConfigError as e:
        raise RouterConfigError(f"{file}: {e}") from e