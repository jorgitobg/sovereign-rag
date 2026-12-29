"""Demo options --model-url/--model. The model class is replaced: no sockets are opened."""

from collections.abc import Sequence

import pytest

from sovereign_rag.adapters.openai_compatible import ModelError, OpenAICompatibleModel
from sovereign_rag.demo import SAMPLE_QUESTIONS, main
from sovereign_rag.domain.models import Chunk

FLAGS = ["--model-url", "http://localhost:11434/v1", "--model", "m"]


def test_demo_uses_the_model_with_the_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str | None] = []

    def fake(self: OpenAICompatibleModel, question: str, passages: Sequence[Chunk]) -> str:
        seen.append(self._api_key)  # pyright: ignore[reportPrivateUsage]
        return "Inventado sin cita"

    monkeypatch.setenv("SOVEREIGN_RAG_API_KEY", "k-test")
    monkeypatch.setattr(OpenAICompatibleModel, "answer", fake)
    assert main([*FLAGS, SAMPLE_QUESTIONS[0]]) == 0
    out, err = capsys.readouterr()
    assert seen == ["k-test"] and "uncited_output" in out
    assert "Inventado" not in out and "k-test" not in out + err


def test_demo_reports_a_provider_error_and_prints_no_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(self: OpenAICompatibleModel, question: str, passages: Sequence[Chunk]) -> str:
        raise ModelError("model request timed out")

    monkeypatch.setattr(OpenAICompatibleModel, "answer", fail)
    assert main([*FLAGS, SAMPLE_QUESTIONS[0]]) == 1
    out, err = capsys.readouterr()
    assert err == "error: model request timed out\n" and "A:" not in out


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "m"],
        ["--model-url", "http://localhost/v1"],
        ["--model-url", "http://example.org/v1", "--model", "m"],
    ],
)
def test_demo_rejects_incomplete_or_unsafe_model_options(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    assert "model" in capsys.readouterr().err
