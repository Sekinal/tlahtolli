# Nahuatl OCR Traces (`data/ocr_traces/`)

Every scanned Nahuatl PDF page OCR'd by a teacher VLM / Codex agent is logged here via
`tlahtolli.ocr_traces.run_codex_page_ocr`:

- `images/<pdf>_p<page>_<sha12>.png` — content-addressed rasterized page image (gitignored).
- `traces.jsonl` — `OcrTraceRecord` entries linking image SHA-256, DPI, teacher model,
  prompt version, layout type, diacritic/saltillo/long-s flags, raw transcription, optional
  human-verified gold transcription, and SPDX license.

These traces double as the distillation corpus for training a dedicated Nahuatl-adapted OCR model.
