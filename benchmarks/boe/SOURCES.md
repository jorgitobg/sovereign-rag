# Retrieval benchmark corpus: provenance

131 job-call extracts by public bodies from section II.B of the BOE, issues of 2026-11-25, 26, 27, 28, 30 and 2026-12-01. Downloaded 2026-12-29 from the BOE open-data daily summaries (`https://www.boe.es/datosabiertos/api/boe/sumario/YYYYMMDD`) and `https://www.boe.es/diario_boe/xml.php?id=<ID>`. `manifest.json` lists every identifier with the SHA-256 of the committed file.

Rebuild: `python -I benchmarks/boe/select_corpus.py <empty-cache-dir>` (rule and dates are in the script). BOE may later update a document, which would change its hash.

**Modified from the original:** each file keeps identifier, department, title, date, notes and body paragraphs only; signature paragraphs (and with them office-holders' names) are removed. The wording of the kept text is unchanged.

Licence: reuse under the BOE standard reuse licence (https://www.boe.es/informacion/aviso_legal/index.php), attribution to the Agencia Estatal Boletín Oficial del Estado.

Privacy review (manual, 2026-12-29): every distinct title, note and body sentence of the 131 files was read (sentences differing only in numbers or month names were shown once). No candidate lists, DNI fragments or names of individuals were found, so no document was excluded. `tests/test_benchmark.py` adds pattern checks; they do not replace the reading.

`queries.jsonl`: 42 questions with one gold document each, written by the author who had read the corpus, gold checked by plain text search, and committed before the first retrieval run.
