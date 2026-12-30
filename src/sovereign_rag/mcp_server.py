"""The ``ask`` MCP tool over ``answer_question``. Importing this module requires ``mcp``."""

from __future__ import annotations

import re
from typing import Annotated, TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from sovereign_rag.adapters.extractive import ExtractiveModel
from sovereign_rag.application.answer import answer_question
from sovereign_rag.domain.models import Answer
from sovereign_rag.domain.ports import ModelClient, Retriever

MAX_QUESTION_CHARS = 500


class CitationResult(TypedDict):
    id: str
    title: str
    url: str
    quote: str


class AskResult(TypedDict):
    answer: str
    abstained: bool
    reason: str
    citations: list[CitationResult]


def _to_result(answer: Answer) -> AskResult:
    """List each cited passage once and renumber the markers so ``[n]`` is ``citations[n - 1]``.

    The core numbers markers by retrieved passage and returns one citation per marker, in order.
    """
    citations: dict[str, CitationResult] = {}
    numbers: list[str] = []
    for c in answer.citations:
        citations.setdefault(
            c.chunk_id, {"id": c.chunk_id, "title": c.title, "url": c.url, "quote": c.quote}
        )
        numbers.append(f"[{list(citations).index(c.chunk_id) + 1}]")
    renumbered = iter(numbers)
    return {
        "answer": re.sub(r"\[\d+\]", lambda _: next(renumbered), answer.text),
        "abstained": answer.abstained,
        "reason": answer.reason,
        "citations": list(citations.values()),
    }


def build_server(retriever: Retriever, model: ModelClient | None = None) -> MCPServer:
    server = MCPServer("sovereign-rag", log_level="WARNING")
    client = model or ExtractiveModel()

    # Async on purpose: a sync tool would run in a worker thread, and the SQLite
    # connection behind the retriever is bound to the thread that created it.
    @server.tool()
    async def ask(  # pyright: ignore[reportUnusedFunction]
        question: Annotated[str, Field(max_length=MAX_QUESTION_CHARS)],
    ) -> AskResult:
        """Answer a question (in Spanish) from the indexed BOE documents, with citations.

        Returns abstained=true and a reason when the corpus holds no supporting evidence.
        """
        if not question.strip():
            raise ToolError("question is empty")
        return _to_result(answer_question(question, retriever, client))

    return server
