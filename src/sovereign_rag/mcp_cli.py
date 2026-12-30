"""MCP stdio server for cited BOE answers: ``sovereign-rag-mcp`` (needs the ``[mcp]`` extra).

This module is standard library only; the MCP SDK is imported when the server starts.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sovereign_rag.wiring import build_retriever, default_corpus_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Serve on stdio until the client disconnects. stdout belongs to the protocol."""
    ap = argparse.ArgumentParser(prog="sovereign-rag-mcp", description=__doc__)
    ap.add_argument("--corpus", type=Path, default=None, help="directory with BOE XML files")
    args = ap.parse_args(argv)
    try:
        from sovereign_rag.mcp_server import build_server
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        print(
            "error: the MCP server needs the optional extra; "
            "from a clone of the repository run: pip install -e '.[mcp]'",
            file=sys.stderr,
        )
        return 2
    corpus: Path = args.corpus or default_corpus_dir()
    try:
        retriever, issues = build_retriever(corpus)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for issue in issues:
        print(f"warning: skipped {issue.ref}: {issue.reason}", file=sys.stderr)
    if retriever.is_empty():
        print(f"error: no usable BOE XML documents in corpus: {corpus}", file=sys.stderr)
        return 2
    build_server(retriever).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
