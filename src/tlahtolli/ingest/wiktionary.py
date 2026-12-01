"""Kaikki / Wiktextract Wiktionary JSONL ingestor (`CC-BY-SA-4.0`) for Nahuatl variants.

Parses structured Wiktionary JSONL dumps (e.g., Classical `nci`, Central `nhn`,
Eastern Huasteca `nhe`) into:
- `Tier.LEXICAL_MORPH`: lemma <-> English glosses with POS and etymology in `morph_gloss`
- `Tier.PARALLEL_SILVER`: bilingual usage examples (`en <-> nah`) when present

All records carry `SpdxLicense.CC_BY_SA_4_0` (included in `--profile open_share_alike`,
strictly excluded from `--profile apache2`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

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

WIKTIONARY_ATTRIBUTION = "Wiktionary Contributors via Kaikki.org / Wiktextract (CC-BY-SA-4.0)"


def parse_wiktionary_entry(
    entry: dict[str, Any],
    *,
    variant: NahuatlVariant,
    source: str = "wiktionary_nah",
) -> list[DatasetRecord]:
    """Convert one Kaikki/Wiktextract JSON object into lexical + example records."""
    word = normalize_text(str(entry.get("word", ""))).strip()
    if not word:
        return []

    pos = str(entry.get("pos", "")).strip()
    etym = normalize_text(str(entry.get("etymology_text", ""))).strip()
    senses = entry.get("senses") or []
    if not isinstance(senses, list):
        return []

    glosses: list[str] = []
    examples: list[tuple[str, str]] = []
    for sense in senses:
        if not isinstance(sense, dict):
            continue
        raw_glosses = sense.get("glosses") or []
        if isinstance(raw_glosses, list):
            for g in raw_glosses:
                cleaned_g = normalize_text(str(g)).strip()
                if cleaned_g and cleaned_g not in glosses:
                    glosses.append(cleaned_g)
        raw_examples = sense.get("examples") or []
        if isinstance(raw_examples, list):
            for ex in raw_examples:
                if not isinstance(ex, dict):
                    continue
                nah_ex = normalize_text(str(ex.get("text", ""))).strip()
                en_ex = normalize_text(
                    str(ex.get("english") or ex.get("translation") or "")
                ).strip()
                if nah_ex and en_ex:
                    examples.append((en_ex, nah_ex))

    doc_group = f"wiktionary:{variant.value}:{word[0].lower()}"
    records: list[DatasetRecord] = []

    if glosses:
        combined_gloss = "; ".join(glosses[:4])
        morph_parts: list[str] = []
        if pos:
            morph_parts.append(f"pos={pos}")
        if etym:
            morph_parts.append(f"etym={etym[:180]}")
        morph_gloss = " | ".join(morph_parts) if morph_parts else None

        records.append(
            DatasetRecord(
                doc_group=doc_group,
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=combined_gloss,
                tgt_text=word,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=WIKTIONARY_ATTRIBUTION,
                license=SpdxLicense.CC_BY_SA_4_0,
                morph_gloss=morph_gloss,
            )
        )

    for en_ex, nah_ex in examples:
        records.append(
            DatasetRecord(
                doc_group=doc_group,
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=en_ex,
                tgt_text=nah_ex,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=WIKTIONARY_ATTRIBUTION,
                license=SpdxLicense.CC_BY_SA_4_0,
                morph_gloss=f"headword={word}" + (f" | pos={pos}" if pos else ""),
            )
        )

    return records


def ingest_wiktionary_jsonl(
    jsonl_path: Path,
    *,
    variant: NahuatlVariant,
    source: str = "wiktionary_nah",
) -> list[DatasetRecord]:
    """Stream-parse a Kaikki Wiktionary JSONL dump into canonical `CC-BY-SA-4.0` records."""
    records: list[DatasetRecord] = []
    with jsonl_path.open("rb") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            entry = orjson.loads(stripped)
            if isinstance(entry, dict):
                records.extend(parse_wiktionary_entry(entry, variant=variant, source=source))
    return records
