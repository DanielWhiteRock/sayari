"""Choosing adapters from settings."""

import pytest

from docpipe.entrypoints.wiring import build_classifier, owner_id
from docpipe.infrastructure.llm.anthropic_classifier import AnthropicClassifier
from docpipe.infrastructure.llm.claude_cli_classifier import ClaudeCliClassifier
from docpipe.infrastructure.llm.stub_classifier import StubClassifier
from docpipe.infrastructure.settings import Settings

URL = "postgresql+psycopg://u:p@localhost/db"


def settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url=URL, **values)  # type: ignore[arg-type,call-arg]


@pytest.mark.parametrize(
    ("provider", "kind"),
    [
        ("stub", StubClassifier),
        ("claude_cli", ClaudeCliClassifier),
        ("anthropic", AnthropicClassifier),
    ],
)
def test_build_classifier_follows_the_provider_setting(provider: str, kind: type) -> None:
    built = build_classifier(settings(llm_provider=provider, anthropic_api_key="sk-ant-test"))
    assert isinstance(built, kind)


def test_build_classifier_rejects_unknown_provider() -> None:
    odd = Settings.model_construct(database_url=URL, llm_provider="gpt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gpt"):
        build_classifier(odd)


def test_anthropic_without_a_key_fails_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_classifier(settings(llm_provider="anthropic"))


def test_owner_id_names_host_and_process() -> None:
    host, _, pid = owner_id().rpartition(":")
    assert host and pid.isdigit()
