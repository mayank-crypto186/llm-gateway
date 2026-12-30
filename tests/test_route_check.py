import pytest

from scripts.route_check import main

MODELS_YAML = """models:
  gemini-a: gemini
  llama-a: groq
groups:
  chain:
    - {provider: gemini, model: gemini-a}
    - {provider: groq, model: llama-a}
"""
RULES_YAML = """routes:
  auto:
    default: strong
    tiers:
      cheap: llama-a
      strong: chain
    rules:
      - name: short
        tier: cheap
        when:
          max_chars: 40
          contains_none: [code]
"""


@pytest.fixture
def files(tmp_path):
    models = tmp_path / "models.yaml"
    rules = tmp_path / "rules.yaml"
    models.write_text(MODELS_YAML, encoding="utf-8")
    rules.write_text(RULES_YAML, encoding="utf-8")
    return ["--models", str(models), "--rules", str(rules)]


def test_prompts_are_routed_and_summarized(files, capsys):
    code = main([*files, "What is the capital of France?", "Please write some code for me"])
    out = capsys.readouterr().out
    assert code == 0
    lines = out.splitlines()
    assert lines[0].split()[:2] == ["tier", "rule"]
    assert lines[1].split()[:2] == ["cheap", "short"]
    assert lines[2].split()[:2] == ["strong", "default"]
    assert "Summary for 'auto' (2 prompts): cheap 1 (50%), strong 1 (50%)" in out


def test_prompts_can_come_from_a_file(files, tmp_path, capsys):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello there\n\n  write code now  \nwhat is 2+2\n", encoding="utf-8")
    assert main([*files, "--file", str(prompts)]) == 0
    assert "(3 prompts): cheap 2 (67%), strong 1 (33%)" in capsys.readouterr().out


def test_explain_shows_why_a_rule_did_not_match(files, capsys):
    assert main([*files, "--explain", "write some code"]) == 0
    assert "rule 'short' -> cheap: fails contains_none" in capsys.readouterr().out


def test_an_override_and_disabled_routing(files, capsys):
    assert main([*files, "--override", "strong", "hi"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["strong", "override"]
    assert main([*files, "--disabled", "hi"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["strong", "disabled"]


def test_a_system_prompt_counts_toward_the_size(files, capsys):
    assert main([*files, "--system", "x" * 50, "hi"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["strong", "default"]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--override", "nonsense", "hi"], "unknown tier"),
        (["--model", "nope", "hi"], "not a routed model"),
        ([], "give at least one prompt"),
        (["--file", "does-not-exist.txt"], "cannot read"),
    ],
)
def test_bad_input_is_a_clear_error(files, capsys, extra, message):
    assert main([*files, *extra]) == 1
    assert message in capsys.readouterr().err


def test_a_missing_or_broken_config_is_a_clear_error(tmp_path, files, capsys):
    assert main(["--models", str(tmp_path / "missing.yaml"), "hi"]) == 1
    assert "error:" in capsys.readouterr().err
    broken = tmp_path / "broken.yaml"
    broken.write_text("routes:\n  auto: nope\n", encoding="utf-8")
    assert main([files[0], files[1], "--rules", str(broken), "hi"]) == 1
    assert "broken.yaml" in capsys.readouterr().err

def test_offline_cli_respects_operator_switches(files, capsys, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "routing_allow_override", False)
    assert main([*files, "--override", "unknown", "hi"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["cheap", "short"]
    monkeypatch.setattr(settings, "routing_enabled", False)
    assert main([*files, "hi"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["strong", "disabled"]
