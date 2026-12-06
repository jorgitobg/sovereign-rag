"""US3: cited answers or an honest abstention.

Policy (spec 0001): the model is only called when retrieved passages cover the question; its
output is returned only if every claim is followed by ``[n]`` markers that resolve to a passage
that lexically supports the claim. Anything else becomes an abstention with a reason.
"""

from __future__ import annotations

import re

from sovereign_rag.adapters.fts5 import fold, query_terms
from sovereign_rag.application.synonyms import canonical
from sovereign_rag.domain.models import Answer, Chunk, Citation
from sovereign_rag.domain.ports import ModelClient, Retriever

ABSTENTION_TEXT = "Sin evidencia en el corpus para responder a esta pregunta."
MIN_COVERAGE = 0.75  # share of question content stems a passage must contain to count as evidence
MIN_CLAIM_SUPPORT = 0.5  # share of a claim's content stems that must appear in its cited passage
QUOTE_CHARS = 240

_QUESTION_WORDS = frozenset(
    {
        "cual", "cuales", "cuanto", "cuanta", "cuantos", "cuantas",
        "como", "donde", "quien", "quienes", "cuando", "que", "cuesta",
    }
)  # fmt: skip
_MARKER = re.compile(r"\[(\d+)\]")


def stems(text: str) -> set[str]:
    """Crude Spanish normalisation: drop plural -s, map listed synonyms, keep a 6-letter prefix."""
    out: set[str] = set()
    for t in query_terms(text):
        if t in _QUESTION_WORDS:
            continue
        t = t[:-1] if len(t) > 3 and t.endswith("s") else t
        out.add(canonical(t)[:6])
    return out


def proper_nouns(question: str) -> set[str]:
    """Capitalised words after the first token (places, institutions): all must be in a passage."""
    words = re.findall(r"\w+", question)[1:]
    return {w for w in words if w[0].isupper() and len(w) > 2 and fold(w) not in _QUESTION_WORDS}


def passage_stems(chunk: Chunk) -> set[str]:
    return stems(f"{chunk.title} {chunk.text}")


def _abstain(reason: str) -> Answer:
    return Answer(ABSTENTION_TEXT, (), True, reason)


def _quote(chunk: Chunk) -> str:
    text = chunk.text
    return text if len(text) <= QUOTE_CHARS else text[:QUOTE_CHARS].rstrip() + "…"


def answer_question(
    question: str,
    retriever: Retriever,
    model: ModelClient,
    *,
    k: int = 5,
    max_passages: int = 3,
) -> Answer:
    q = stems(question)
    if not q:
        return _abstain("no_evidence")
    names = [s for s in (stems(w) for w in sorted(proper_nouns(question))) if s]
    passages: list[Chunk] = []
    for hit in retriever.search(question, k):
        have = passage_stems(hit.chunk)
        covered = len(q & have)
        if covered >= MIN_COVERAGE * len(q) and all(n <= have for n in names):
            passages.append(hit.chunk)
        if len(passages) == max_passages:
            break
    if not passages:
        return _abstain("no_evidence")

    wanted = _attribute(question)
    if wanted and not any(_body_has_evidence(wanted, c) for c in passages):
        return _abstain("missing_requested_attribute")  # before invoking the model

    text = model.answer(question, passages).strip()
    if not text:
        return _abstain("empty_output")
    markers = list(_MARKER.finditer(text))
    if not markers:
        return _abstain("uncited_output")
    if _MARKER.sub("", text[markers[-1].end() :]).strip():
        return _abstain("uncited_output")  # trailing claim with no marker
    citations: list[Citation] = []
    evidenced = not wanted
    start = 0
    for m in markers:
        n = int(m.group(1))
        if not 1 <= n <= len(passages):
            return _abstain("invalid_citation")
        claim = _MARKER.sub("", text[start : m.start()]).strip()
        start = m.end()
        chunk = passages[n - 1]
        cs = stems(claim)
        if not cs or len(cs & passage_stems(chunk)) < MIN_CLAIM_SUPPORT * len(cs):
            return _abstain("unsupported_claim")
        if _has_evidence(wanted, claim, cs):
            evidenced = True
        citations.append(
            Citation(chunk.id, chunk.doc_id, chunk.title, chunk.url, claim, _quote(chunk))
        )
    if not evidenced:
        return _abstain("missing_requested_attribute")
    return Answer(text, tuple(citations), False)


# --- S05: explicit requested-attribute evidence (finite, hand-written; no ontology) ---
# Detects what fact the question asks *for* (salary / deadline / quantity of posts) and
# requires the cited claim itself to contain evidence of that fact, not merely overlap.
# Deliberately finite: paraphrases outside these word lists get no extra protection.

# Stems here are the exact 6-character prefixes `stems()` produces for the advertised
# words (e.g. "sueldo" -> "sueldo", not "sueld"); `tiempo` folds to canonical "plazo".
_SALARY_INTENT = frozenset({"cobra", "sueldo", "salari", "retrib", "remune"})
_SALARY_EVIDENCE = frozenset({"sueldo", "salari", "retrib", "remune"})
# `complemento` is pay evidence but its 6-letter prefix `comple` also matches `completa`,
# `completo`, `complementaria`...; match the whole word on the folded text instead.
_PAY_COMPONENT = re.compile(r"\bcomplementos?\b")
_DEADLINE_INTENT = frozenset({"plazo"})
# Deadline questions that never say `plazo`/`tiempo`. A finite list of whole phrases matched on
# the folded question; single words (`hasta`, `ultimo`, `fecha`) alone are not intent.
_DEADLINE_PHRASES = re.compile(
    r"\b(?:hasta cuando|hasta que (?:dia|fecha)|fecha (?:limite|maxima)|ultimo dia)\b"
)
_DEADLINE_EVIDENCE = frozenset({"plazo", "dia", "mes"})
# `habil`/`natura` were 6-letter prefixes that also matched `hábil` (skilled), `naturaleza`,
# `naturalización`, `recursos naturales`...; a working/calendar-day count is matched as a whole
# word after a number instead (`dia(s) habiles/naturales` already counts via the `dia` stem).
_COUNT_NOUNS = frozenset({"plaza", "puesto", "vacant"})
_CARDINALS = frozenset(
    {
        "un", "uno", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho",
        "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciseis",
        "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidos",
        "veintitres", "veinticuatro", "veinticinco", "treinta", "cuarenta", "cincuenta",
        "sesenta", "setenta", "ochenta", "noventa", "cien",
    }
)  # fmt: skip
_DEADLINE_PERIOD = re.compile(
    r"\b(?:\d+|" + "|".join(sorted(_CARDINALS)) + r")\s+(?:habiles|naturales)\b"
)
_POST_NOUN = r"(?:plazas?|puestos?|vacantes?)"
_NUMBER = r"(?:\d+|" + "|".join(sorted(_CARDINALS)) + r")"
# A number only counts as quantity evidence next to a post-count noun: "ocho plazas",
# "8 nuevas plazas" (up to two filler words, never "de"/"del" so "8 de noviembre" cannot
# bridge to a later noun) or "plazas: 8". A bare date or id is not a count.
_POST_COUNT = re.compile(
    r"\b" + _NUMBER + r"(?:\s*\(\d+\))?\s+(?:(?!del?\b)\w+\s+){0,2}" + _POST_NOUN + r"\b"
    r"|\b" + _POST_NOUN + r"\s*[:=]\s*" + _NUMBER + r"\b"
)
_MONEY = re.compile(r"\d[\d.,]*\s*(?:euros|€)|€\s*\d[\d.,]*", re.IGNORECASE)


def _body_has_evidence(attribute: str, chunk: Chunk) -> bool:
    """Conservative prefilter on the passage *body* (never the title); salary/deadline only."""
    if attribute not in ("salary", "deadline"):
        return True
    return _has_evidence(attribute, chunk.text, stems(chunk.text))


def _attribute(question: str) -> str:
    """The requested fact class, or ``""`` when no explicit rule matches."""
    q = stems(question)
    if q & _SALARY_INTENT:
        return "salary"
    if q & _DEADLINE_INTENT or _DEADLINE_PHRASES.search(fold(question)):
        return "deadline"
    if "cuant" in fold(question) and q & _COUNT_NOUNS:
        return "quantity"
    return ""


def _has_evidence(attribute: str, claim: str, claim_stems: set[str]) -> bool:
    if attribute == "salary":
        return (
            bool(claim_stems & _SALARY_EVIDENCE)
            or bool(_PAY_COMPONENT.search(fold(claim)))
            or bool(_MONEY.search(claim))
        )
    if attribute == "deadline":
        return bool(claim_stems & _DEADLINE_EVIDENCE) or bool(_DEADLINE_PERIOD.search(fold(claim)))
    if attribute == "quantity":
        # Evidence is a number adjacent to a post-count noun (see `_POST_COUNT`); the
        # claim is folded and monetary amounts are blanked first so "1.200 euros" and
        # "8 de noviembre" never qualify. Cardinals match on raw tokens, so retrieval
        # stopwords ("un", "una") cannot erase them.
        return bool(_POST_COUNT.search(_MONEY.sub(" ", fold(claim))))
    return True
