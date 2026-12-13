import pytest

from app.config import settings
from app.providers.base import ProviderError
from app.router import RouterConfigError, Target, build_router, load_router

KNOWN = {"groq", "gemini"}

CONFIG = {
    "models": {"gemini-a": "gemini", "llama-a": "groq"},
    "groups": {
        "chain": [
            {"provider": "gemini", "model": "gemini-a"},
            {"provider": "groq", "model": "llama-a"},
        ]
    },
}


def test_direct_model_resolves_to_a_single_target():
    router = build_router(CONFIG, KNOWN)
    assert router.resolve("gemini-a") == [Target("gemini", "gemini-a")]
    assert router.resolve("llama-a") == [Target("groq", "llama-a")]


def test_group_resolves_to_ordered_targets():
    router = build_router(CONFIG, KNOWN)
    assert router.resolve("chain") == [
        Target("gemini", "gemini-a"),
        Target("groq", "llama-a"),
    ]


def test_unknown_model_is_404_model_not_found():
    router = build_router(CONFIG, KNOWN)
    with pytest.raises(ProviderError) as exc:
        router.resolve("no-such-model")
    assert exc.value.status_code == 404
    assert exc.value.code == "model_not_found"
    assert exc.value.retryable is False
    assert "no-such-model" in exc.value.message
    assert exc.value.to_dict()["error"]["type"] == "invalid_request_error"


def test_names_lists_models_and_groups():
    router = build_router(CONFIG, KNOWN)
    assert router.names() == ["chain", "gemini-a", "llama-a"]


@pytest.mark.parametrize(
    "bad",
    [
        [],  # not a mapping
        {},  # defines nothing
        {"models": {"x": "openai"}},  # unknown provider in models
        {"groups": {"g": [{"provider": "openai", "model": "x"}]}},  # unknown provider in group
        {"groups": {"g": []}},  # empty group
        {"groups": {"g": "gemini"}},  # group is not a list
        {"groups": {"g": [{"provider": "gemini"}]}},  # target without a model
        {"models": {"same": "gemini"}, "groups": {"same": [{"provider": "groq", "model": "m"}]}},  # name collision
    ],
)
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(RouterConfigError):
        build_router(bad, KNOWN)


def test_load_router_from_a_file(tmp_path):
    file = tmp_path / "routes.yaml"
    file.write_text(
        "models:\n  gemini-a: gemini\n"
        "groups:\n  chain:\n    - {provider: gemini, model: gemini-a}\n"
    )
    router = load_router(KNOWN, file)
    assert router.resolve("chain") == [Target("gemini", "gemini-a")]


def test_load_router_missing_file(tmp_path):
    with pytest.raises(RouterConfigError):
        load_router(KNOWN, tmp_path / "nope.yaml")


def test_load_router_invalid_yaml(tmp_path):
    file = tmp_path / "routes.yaml"
    file.write_text("models: [unclosed")
    with pytest.raises(RouterConfigError):
        load_router(KNOWN, file)


def test_shipped_config_is_valid(monkeypatch):
    monkeypatch.setattr(settings, "model_routes_path", "")
    router = load_router(KNOWN)
    assert "default" in router.groups
    assert len(router.names()) > 1