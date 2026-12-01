# Tlahtolli Gold & Holdout Guidelines

All files committed to `data/gold/` MUST:
1. Be authored or verified by a fluent/native speaker or specialist for the explicitly tagged ISO 639-3 `variant`.
2. Carry `license: "Apache-2.0"` (or `CC0-1.0` / `CC-BY-4.0`) with clean provenance.
3. Follow one explicit `orthography` per file/record (default for modern living variants: **INALI** `k, kw, w, s, ts, tl, ch, h`, never omitting saltillos; default for Classical `nci`: **ACK**).
4. Set `quality.human_verified: true` and assign a meaningful `doc_group` so multi-sentence passages stay together during splits.
