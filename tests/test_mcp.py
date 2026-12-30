"""SR11: cited BOE answering as an MCP tool over stdio. Needs the ``[mcp]`` extra, offline."""

import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import CallToolResult, Tool

from sovereign_rag import mcp_cli

SRC = Path(__file__).parents[1] / "src"
FIXTURES = Path(__file__).parent / "fixtures" / "boe"
CITED = "¿Cuántas plazas de Subalterno convoca el Ayuntamiento de Torrox?"
UNKNOWN = "¿Cuál es la capital de Francia?"

# The server is a child process, out of reach of the conftest network guard: repeat it there.
SERVER = """
import socket, sys
def blocked(*_a, **_k):
    raise AssertionError("network access attempted by the server")
socket.socket.connect = blocked
socket.getaddrinfo = blocked
from sovereign_rag.mcp_cli import main
raise SystemExit(main(sys.argv[1:]))
"""


def server_args(corpus: Path) -> list[str]:
    return ["-c", SERVER, "--corpus", str(corpus)]


def call(*questions: str) -> tuple[list[Tool], list[CallToolResult]]:
    async def session_run() -> tuple[list[Tool], list[CallToolResult]]:
        params = StdioServerParameters(
            command=sys.executable, args=server_args(FIXTURES), env={"PYTHONPATH": str(SRC)}
        )
        with anyio.fail_after(60):
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                return tools, [await session.call_tool("ask", {"question": q}) for q in questions]

    return anyio.run(session_run)


def payload(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


def test_stdio_cited_answer_and_abstention() -> None:
    tools, (cited, abstained) = call(CITED, UNKNOWN)

    assert [t.name for t in tools] == ["ask"]
    assert tools[0].input_schema["properties"]["question"]["maxLength"] == 500

    answer = payload(cited)
    assert answer["abstained"] is False
    assert answer["reason"] == ""
    assert "8 plazas [1]" in answer["answer"]
    [citation] = answer["citations"]
    assert set(citation) == {"id", "title", "url", "quote"}
    assert citation["id"].startswith("BOE-A-2026-23041#")
    assert "Torrox" in citation["title"]
    assert citation["url"] == "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-23041"
    assert "8 plazas" in citation["quote"]

    nothing = payload(abstained)
    assert nothing["abstained"] is True
    assert nothing["reason"] == "no_evidence"
    assert nothing["citations"] == []


def test_stdio_rejects_overlong_and_blank_questions() -> None:
    _, (too_long, blank) = call("a" * 501, "   ")
    assert too_long.is_error
    assert "500" in str(too_long.content)
    assert blank.is_error
    assert "empty" in str(blank.content)


def test_stdout_carries_only_protocol_even_with_ingest_warnings(tmp_path: Path) -> None:
    for xml in FIXTURES.glob("*.xml"):
        (tmp_path / xml.name).write_bytes(xml.read_bytes())
    (tmp_path / "broken.xml").write_text("<not-xml", encoding="utf-8")
    messages: list[dict[str, Any]] = [
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        {"method": "notifications/initialized"},
        {
            "id": 2,
            "method": "tools/call",
            "params": {"name": "ask", "arguments": {"question": "x"}},
        },
    ]
    with subprocess.Popen(
        [sys.executable, *server_args(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        text=True,
        encoding="utf-8",
    ) as proc:
        assert proc.stdin and proc.stdout
        for message in messages:
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        proc.stdin.flush()
        lines = [proc.stdout.readline(), proc.stdout.readline()]
        rest, errors = proc.communicate(timeout=30)
    frames = [json.loads(line) for line in [*lines, *rest.splitlines()]]
    assert {f["id"] for f in frames} == {1, 2}
    assert all(f["jsonrpc"] == "2.0" for f in frames)
    assert "warning: skipped broken.xml" in errors


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (None, "corpus directory not found"),
        ({}, "no usable BOE XML"),
        ({"broken.xml": "<not-xml"}, "no usable BOE XML"),
    ],
)
def test_missing_or_empty_corpus_is_an_explicit_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    files: dict[str, str] | None,
    expected: str,
) -> None:
    corpus = tmp_path / "corpus"
    if files is not None:
        corpus.mkdir()
        for name, text in files.items():
            (corpus / name).write_text(text, encoding="utf-8")
    assert mcp_cli.main(["--corpus", str(corpus)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert f"error: {expected}" in err


def test_missing_extra_is_an_explicit_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.delitem(sys.modules, "sovereign_rag.mcp_server", raising=False)
    for name in [m for m in sys.modules if m.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, name)
    assert mcp_cli.main(["--corpus", str(FIXTURES)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "pip install -e '.[mcp]'" in err and "clone" in err
    assert "sovereign-rag[mcp]" not in err


def test_core_imports_without_mcp() -> None:
    code = (
        "import sys; sys.modules['mcp'] = None; sys.modules['pydantic'] = None\n"
        "import sovereign_rag.demo, sovereign_rag.eval, sovereign_rag.mcp_cli\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(SRC)})


def test_tool_in_process() -> None:
    from mcp import Client

    from sovereign_rag.mcp_server import build_server
    from sovereign_rag.wiring import build_retriever

    retriever, _ = build_retriever(FIXTURES)

    async def run() -> tuple[CallToolResult, CallToolResult]:
        async with Client(build_server(retriever)) as client:
            return (
                await client.call_tool("ask", {"question": CITED}),
                await client.call_tool("ask", {"question": " "}),
            )

    ok, blank = anyio.run(run)
    assert payload(ok)["citations"]
    assert blank.is_error


def assert_markers_index_citations(answer: dict[str, Any]) -> None:
    markers = [int(n) for n in re.findall(r"\[(\d+)\]", answer["answer"])]
    # first appearances number the citations 1..len, so [n] is citations[n - 1]
    assert list(dict.fromkeys(markers)) == list(range(1, len(answer["citations"]) + 1))


def test_stdio_markers_match_citation_order() -> None:
    _, (result,) = call("Qué tribunal conoce el recurso contencioso-administrativo 2067/2026")
    answer = payload(result)
    assert answer["abstained"] is False
    assert_markers_index_citations(answer)


def test_repeated_and_reordered_markers_are_renumbered() -> None:
    from mcp import Client

    from sovereign_rag.domain.models import Chunk
    from sovereign_rag.mcp_server import build_server
    from sovereign_rag.wiring import build_retriever

    seen: list[Chunk] = []

    class Model:
        def answer(self, question: str, passages: Sequence[Chunk]) -> str:
            seen.extend(passages)
            first, second = (p.text.replace("[", "(") for p in passages[:2])
            return f"{second} [2] {first} [1] {second} [2]"

    retriever, _ = build_retriever(FIXTURES)

    async def run() -> CallToolResult:
        async with Client(build_server(retriever, Model())) as client:
            return await client.call_tool("ask", {"question": "Ayuntamiento convocatoria plazas"})

    answer = payload(anyio.run(run))
    assert_markers_index_citations(answer)
    assert [c["id"] for c in answer["citations"]] == [seen[1].id, seen[0].id]
    assert re.findall(r"\[\d\]", answer["answer"]) == ["[1]", "[2]", "[1]"]


def run_server(corpus: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *server_args(corpus)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        text=True,
        timeout=20,
    )


def assert_refused(done: subprocess.CompletedProcess[str], *expected: str) -> None:
    assert done.returncode == 2, done.stderr
    assert done.stdout == ""
    assert "Traceback" not in done.stderr
    for text in expected:
        assert text in done.stderr


def test_unknown_xml_encoding_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "bad.xml").write_text('<?xml version="1.0" encoding="nope"?><a/>')
    assert_refused(run_server(tmp_path), "warning: skipped bad.xml", "no usable BOE XML")


def test_non_regular_files_are_skipped(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe.xml")
    (tmp_path / "dir.xml").mkdir()
    assert_refused(
        run_server(tmp_path),
        "skipped pipe.xml: not a regular file",
        "skipped dir.xml: not a regular file",
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
@pytest.mark.parametrize(
    ("locked", "mode"), [("corpus", 0o000), ("parent", 0o000), ("file", 0o000)]
)
def test_unreadable_corpus_reports_the_os_error(tmp_path: Path, locked: str, mode: int) -> None:
    corpus = tmp_path / "parent" / "corpus"
    corpus.mkdir(parents=True)
    xml = corpus / "a.xml"
    xml.write_text("<a/>")
    target = {"corpus": corpus, "parent": corpus.parent, "file": xml}[locked]
    before = target.stat().st_mode
    target.chmod(mode)
    try:
        assert_refused(run_server(corpus), "Permission denied")
    finally:
        target.chmod(before)
