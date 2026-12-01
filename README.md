# Tlahtolli

**Publishable, variant-aware, Apache-2.0 Nahuatl translation corpus and dataset engineering pipeline.**

> *Tlahtolli* — word, speech, language.

## Why Tlahtolli Exists
Most existing Nahuatl translation datasets fail in three predictable ways:
1. **Silent dialect blending** — mixing 16th-century Classical Nahuatl (`nci`) with modern Huasteca (`nhe`/`nhw`), Guerrero (`ngu`), and Puebla (`azz`) into an undifferentiated bucket.
2. **Orthographic chaos** — conflating INALI (`k, w, s, ts, tl, h`), SEP (`k, w, s, ts, tl, j`), ACK/IDIEZ (`c/qu, hu, tz, h` + macrons), and folk spellings without tracking or preserving saltillos.
3. **License contamination** — mixing Public Domain, CC-BY-SA, CC-BY-NC-ND, and copyrighted sources without per-record SPDX provenance.

Tlahtolli enforces **variant tagging (ISO 639-3)**, **orthography hygiene**, **cross-orthography deduplication**, **zero-leakage document-group splits**, and **strict SPDX license gating** from Day 1 so the resulting release can be published cleanly under **Apache 2.0**.

## Quickstart
```bash
uv sync
make check           # ruff lint + basedpyright strict + pytest + hypothesis
uv run tlahtolli sources
uv run tlahtolli sources --profile apache2
uv run tlahtolli normalize "In ihcuāc cuāuhtli"
```

## Architecture
- `src/tlahtolli/schema.py` — Strictly typed Pydantic v2 models (`DatasetRecord`, `NahuatlVariant`, `Orthography`, `SpdxLicense`, `ReleaseProfile`).
- `src/tlahtolli/orthography.py` — Mojibake/Unicode repair, orthography detector, lossless INALI ↔ SEP conversion, Traditional/ACK → INALI normalization, and cross-orthography `dedup_key`.
- `src/tlahtolli/quality.py` — Character-ratio & Spanish-overlap diagnostics, priority-preserving exact + MinHash LSH near-dedup, and zero-leakage document-grouped train/dev/test splitting.
- `src/tlahtolli/registry.py` — License-audited registry of upstream Nahuatl corpora.
- `src/tlahtolli/pipeline.py` — Reproducible release builder emitting HuggingFace-ready Parquet, JSONL, `manifest.json`, and an auto-generated Dataset Card.

## License
Code and original Tlahtolli dataset contributions are licensed under the **Apache License 2.0** (see `LICENSE` and `NOTICE`).
