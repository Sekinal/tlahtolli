"""Google SMOL GATITOS (`CC-BY-4.0`) bilingual lexicon ingestor.

Parses `google/smol` GATITOS JSONL files (`en_nhe.jsonl`, `nhe_en.jsonl`) into
Apache-2.0-compatible `Tier.LEXICAL_MORPH` records (`CC-BY-4.0`, attribution preserved).

Each JSONL line has the form:
    {"src": "...", "trgs": ["...", ...], "sl": "en", "tl": "nhe", "is_source_orig": true|false}
When `is_source_orig` is False (e.g., `nhe_en.jsonl`), `src` holds the Nahuatl lemma
and `trgs` holds English glosses; both directions are normalized to `EN -> NAH` and
deduplicated cleanly by lowercase `(en, nah)` pair.
"""

from __future__ import annotations

import json
from pathlib import Path

from tlahtolli.orthography import normalize_text
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

_GATITOS_ATTRIBUTION = (
    "Google Research SMOL / GATITOS (Jones et al., 2023; Caswell et al., 2025; CC-BY-4.0)."
)


def ingest_google_smol_gatitos(
    jsonl_paths: list[Path],
    *,
    variant: NahuatlVariant = NahuatlVariant.NHE,
    source: str = "google_smol_gatitos_nhe",
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Ingest one or more `google/smol` GATITOS JSONL files into `EN -> NAH` lexical records."""
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str]] = []

    for path in jsonl_paths:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            src = normalize_text(str(row.get("src") or "")).strip()
            trgs_raw = row.get("trgs") or []
            is_src_orig = bool(row.get("is_source_orig", True))
            if not src or not isinstance(trgs_raw, list):
                continue

            for trg_item in trgs_raw:
                trg = normalize_text(str(trg_item or "")).strip()
                if not trg:
                    continue
                en_text, nah_text = (src, trg) if is_src_orig else (trg, src)
                key = (en_text.lower(), nah_text.lower())
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((en_text, nah_text))

    records: list[DatasetRecord] = []
    for idx, (en_text, nah_text) in enumerate(pairs):
        records.append(
            DatasetRecord(
                doc_group=f"{source}:blk_{idx // group_size:04d}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=en_text,
                tgt_text=nah_text,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=_GATITOS_ATTRIBUTION,
                license=SpdxLicense.CC_BY_4_0,
            )
        )
    return records
