"""The ``ask`` MCP tool over ``answer_question``. Importing this module requires ``mcp``."""

from __future__ import annotations

from typing import Annotated, TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from sovereign_rag.adapters.extractive import ExtractiveModel
from sovereign_rag.application.answer import answer_question
from sovereign_rag.domain.ports import Retriever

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


def build_server(retriever: Retriever) -> MCPServer:
    server = MCPServer("sovereign-rag", log_level="WARNING")
    model = ExtractiveModel()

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
        result = answer_question(question, retriever, model)
        citations: dict[str, CitationResult] = {
            c.chunk_id: {"id": c.chunk_id, "title": c.title, "url": c.url, "quote": c.quote}
            for c in result.citations
        }
        return {
            "answer": result.text,
            "abstained": result.abstained,
            "reason": result.reason,
            "citations": list(citations.values()),
        }

    return server
