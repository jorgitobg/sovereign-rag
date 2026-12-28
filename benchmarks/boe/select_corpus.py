"""Deterministic rebuild of the retrieval benchmark corpus from BOE open data.

Usage: ``python -I benchmarks/boe/select_corpus.py RAW_DIR [--out DIR]``

``RAW_DIR`` caches the downloads (untrusted data: use an empty directory outside the
repository). Network is only used for files missing from the cache.

Rule: for each date in ``DATES``, every section II.B item of the daily summary whose title
says "referente a la convocatoria para proveer" (job-call extracts by public bodies), minus
``EXCLUDED``. Each file keeps id, title, department, date, notes and body paragraphs;
signature paragraphs (which carry office-holders' names) are removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, cast

DATES = (
    "20261125",
    "20261126",
    "20261127",
    "20261128",
    "20261130",
    "20261201",
)
# Documents dropped after the manual privacy review (see SOURCES.md).
EXCLUDED: frozenset[str] = frozenset()
MARKER = "referente a la convocatoria para proveer"
BASE = "https://www.boe.es"
# "Town, 3 de noviembre de 2026.-El Alcalde, Name Surname." (any dash)
SIGNATURE = re.compile(r"^[^\d]{1,120}, \d{1,2} de [a-z]+ de \d{4}\s*\.\s*[–—-]")  # noqa: RUF001
ID = re.compile(r"BOE-A-\d{4}-\d+")


def fetch(url: str, target: Path, accept: str) -> bytes:
    if not target.exists():
        request = urllib.request.Request(url, headers={"Accept": accept})
        with urllib.request.urlopen(request, timeout=30) as response:
            target.write_bytes(response.read(2_000_000))
        time.sleep(0.3)
    return target.read_bytes()


def matching_ids(node: object) -> list[str]:
    """Ids of matching items under the II.B section of a parsed summary."""
    found: list[str] = []

    def walk(value: object, in_section: bool) -> None:
        if isinstance(value, dict):
            item = cast("dict[str, Any]", value)
            in_section = in_section or item.get("codigo") == "2B"
            ident, title = item.get("identificador"), item.get("titulo")
            if in_section and isinstance(ident, str) and MARKER in str(title):
                if not ID.fullmatch(ident):
                    raise ValueError(f"unexpected identifier: {ident!r}")
                found.append(ident)
            for child in item.values():
                walk(child, in_section)
        elif isinstance(value, list):
            for child in cast("list[object]", value):
                walk(child, in_section)

    walk(node, False)
    return sorted(set(found))


def reduce_document(payload: bytes) -> bytes:
    source = ET.fromstring(payload)
    out = ET.Element("documento")
    meta = ET.SubElement(out, "metadatos")
    for tag in ("identificador", "departamento", "titulo", "fecha_publicacion"):
        ET.SubElement(meta, tag).text = source.findtext(f"metadatos/{tag}")
    notes = ET.SubElement(ET.SubElement(out, "analisis"), "notas")
    for note in source.findall("analisis/notas/nota"):
        ET.SubElement(notes, "nota").text = "".join(note.itertext())
    body = ET.SubElement(out, "texto")
    for p in source.findall("texto/p"):
        text = "".join(p.itertext()).replace("\u00a0", " ").strip()
        if not text or p.get("class", "").startswith("firma") or SIGNATURE.match(text):
            continue
        ET.SubElement(body, "p").text = text
    ET.indent(out)
    return ET.tostring(out, encoding="utf-8", xml_declaration=True) + b"\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "corpus")
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    for day in DATES:
        summary = fetch(
            f"{BASE}/datosabiertos/api/boe/sumario/{day}",
            args.raw / f"s{day}.json",
            "application/json",
        )
        for ident in matching_ids(json.loads(summary)):
            if ident in EXCLUDED:
                continue
            raw = fetch(
                f"{BASE}/diario_boe/xml.php?id={ident}",
                args.raw / f"{ident}.xml",
                "application/xml",
            )
            data = reduce_document(raw)
            (args.out / f"{ident}.xml").write_bytes(data)
            manifest[ident] = hashlib.sha256(data).hexdigest()
    for stale in args.out.glob("*.xml"):
        if stale.stem not in manifest:
            stale.unlink()
    (args.out.parent / "manifest.json").write_text(
        json.dumps({"dates": list(DATES), "documents": manifest}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"documents: {len(manifest)}")


if __name__ == "__main__":
    main()
