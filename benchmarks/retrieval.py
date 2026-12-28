"""Retrieval-only benchmark: ``python -m benchmarks.retrieval`` (from a source checkout).

Ranks documents by their best chunk. ``--write`` updates ``results.json``; ``--markdown``
renders the committed JSON as the README table without measuring anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any

from sovereign_rag.adapters.boe_xml import parse_boe
from sovereign_rag.adapters.fts5 import SqliteFtsRetriever
from sovereign_rag.application.ingest import ingest_files

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "boe" / "corpus"
QUERIES = ROOT / "boe" / "queries.jsonl"
RESULTS = ROOT / "results.json"
SCHEMA_VERSION = 1


def load_queries() -> list[tuple[str, str, set[str]]]:
    lines = QUERIES.read_text(encoding="utf-8").splitlines()
    return [(r["id"], r["question"], set(r["gold_docs"])) for r in map(json.loads, lines)]


def measure() -> dict[str, Any]:
    start = time.perf_counter()
    chunks, issues = ingest_files(CORPUS.glob("*.xml"), parse_boe)
    retriever = SqliteFtsRetriever()
    retriever.index(chunks)
    index_seconds = time.perf_counter() - start
    if issues:
        raise ValueError(f"unparsable corpus files: {issues}")

    cases: list[dict[str, Any]] = []
    latencies: list[float] = []
    for qid, question, gold in load_queries():
        start = time.perf_counter()
        hits = retriever.search(question, len(chunks))
        ranked = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        latencies.append((time.perf_counter() - start) * 1000)
        rank = next((i for i, d in enumerate(ranked, 1) if d in gold), None)
        cases.append({"id": qid, "gold_rank": rank, "top5": ranked[:5]})

    n = len(cases)
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": {
            "documents": len({c.doc_id for c in chunks}),
            "chunks": len(chunks),
            "queries": n,
            "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(
                (ROOT / "boe/manifest.json").read_bytes()
            ).hexdigest(),
        },
        "quality": {
            "hit_at_1": sum(c["gold_rank"] == 1 for c in cases),
            "hit_at_5": sum(c["gold_rank"] is not None and c["gold_rank"] <= 5 for c in cases),
            "mrr": round(sum(1 / c["gold_rank"] for c in cases if c["gold_rank"]) / n, 4),
        },
        "cases": cases,
        "timing": {
            "index_seconds": round(index_seconds, 3),
            "query_ms_median": round(statistics.median(latencies), 2),
            "query_ms_p95": round(statistics.quantiles(latencies, n=20)[-1], 2),
            "machine": f"{platform.machine()} {platform.system()}, {os.cpu_count()} CPU cores, "
            f"Python {platform.python_version()}, SQLite {sqlite3.sqlite_version}",
        },
    }


def markdown(report: dict[str, Any]) -> str:
    d, q, t = report["dataset"], report["quality"], report["timing"]
    n = d["queries"]
    rows = [
        ("documents / chunks", f"{d['documents']} / {d['chunks']}"),
        ("queries", str(n)),
        ("hit@1", f"{q['hit_at_1']}/{n} = {q['hit_at_1'] / n:.1%}"),
        ("hit@5", f"{q['hit_at_5']}/{n} = {q['hit_at_5'] / n:.1%}"),
        ("MRR", f"{q['mrr']:.3f}"),
        ("index time (parse, chunk, index)", f"{t['index_seconds']} s"),
        ("query latency, median / p95", f"{t['query_ms_median']} / {t['query_ms_p95']} ms"),
        ("machine (latency only)", t["machine"]),
    ]
    return "| measure | value |\n|---|---|\n" + "".join(f"| {a} | {b} |\n" for a, b in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="update results.json")
    group.add_argument("--markdown", action="store_true", help="render results.json as a table")
    args = parser.parse_args()
    if args.markdown:
        print(markdown(json.loads(RESULTS.read_text(encoding="utf-8"))), end="")
        return
    text = json.dumps(measure(), indent=1) + "\n"
    if args.write:
        RESULTS.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
