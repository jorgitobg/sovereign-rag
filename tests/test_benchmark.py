"""Offline guards for the retrieval benchmark: integrity, privacy, metric drift, README."""

import hashlib
import json
import re

from benchmarks.retrieval import CORPUS, RESULTS, ROOT, markdown, measure

README = ROOT.parent / "README.md"
PERSONAL = re.compile(
    r"[\w.+-]+@[\w-]+\.\w+|\b[XYZ]?\d{7,8}-?[A-Z]\b|\*{3}\d|\bES\d{2} ?\d{4}|"
    r"\bD\.\s|\b(?:Don|Doña|Sra?\.)\s|(?i:lista de admitidos|lista de excluidos|aspirantes)"
)


def test_corpus_matches_manifest() -> None:
    manifest = json.loads((ROOT / "boe/manifest.json").read_text(encoding="utf-8"))["documents"]
    actual = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in CORPUS.glob("*.xml")}
    assert actual == manifest


def test_corpus_has_no_personal_data_patterns() -> None:
    for path in CORPUS.glob("*.xml"):
        assert not PERSONAL.search(path.read_text(encoding="utf-8")), path.name


def test_quality_metrics_have_not_drifted() -> None:
    committed = json.loads(RESULTS.read_text(encoding="utf-8"))
    current = measure()
    for key in ("schema_version", "dataset", "quality", "cases"):
        assert current[key] == committed[key], key


def test_readme_table_is_rendered_from_results() -> None:
    committed = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert markdown(committed) in README.read_text(encoding="utf-8")
