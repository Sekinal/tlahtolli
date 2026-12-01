"""Mozilla Common Voice (`CC0-1.0`) TSV ingestor for modern spoken Nahuatl variants.

Supports standard Common Voice sentence exports (`validated_sentences.tsv`, `validated.tsv`,
`other.tsv`, `train.tsv`, `dev.tsv`, `test.tsv`) for locales such as:
- `nhi`: Western Sierra Puebla Nahuatl
- `ncx`: Central Puebla Nahuatl
"""

from __future__ import annotations

import csv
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

COMMON_VOICE_ATTRIBUTION = "Mozilla Common Voice Contributors (CC0-1.0)"

_LOCALE_TO_VARIANT: dict[str, NahuatlVariant] = {
    "nhi": NahuatlVariant.NHI,
    "ncx": NahuatlVariant.NCX,
    "nhe": NahuatlVariant.NHE,
    "nhw": NahuatlVariant.NHW,
    "ngu": NahuatlVariant.NGU,
    "azz": NahuatlVariant.AZZ,
    "nhn": NahuatlVariant.NHN,
}


def ingest_common_voice_dir(
    locale_dir: Path,
    locale: str,
    *,
    tsv_names: tuple[str, ...] = (
        "validated_sentences.tsv",
        "validated.tsv",
        "other.tsv",
        "train.tsv",
        "dev.tsv",
        "test.tsv",
    ),
    group_size: int = 25,
) -> list[DatasetRecord]:
    """Ingest unique CC0-1.0 sentences from a Common Voice locale directory."""
    variant = _LOCALE_TO_VARIANT.get(locale.lower(), NahuatlVariant.UNKNOWN)
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    unique_rows: list[tuple[str, str]] = []

    for fname in tsv_names:
        path = locale_dir / fname
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                sent_raw = row.get("sentence") or ""
                sentence = normalize_text(sent_raw).strip()
                if not sentence:
                    continue
                sent_id = (row.get("sentence_id") or "").strip()
                if sent_id and sent_id in seen_ids:
                    continue
                lower_key = sentence.lower()
                if lower_key in seen_texts:
                    continue
                if sent_id:
                    seen_ids.add(sent_id)
                seen_texts.add(lower_key)
                source_tag = (row.get("source") or fname).strip()
                unique_rows.append((sentence, source_tag))

    records: list[DatasetRecord] = []
    for idx, (sentence, _source_tag) in enumerate(unique_rows):
        records.append(
            DatasetRecord(
                doc_group=f"common_voice_{locale.lower()}:blk_{idx // group_size:04d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=sentence,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.CONVERSATIONAL,
                source=f"common_voice_{locale.lower()}",
                attribution=COMMON_VOICE_ATTRIBUTION,
                license=SpdxLicense.CC0_1_0,
            )
        )
    return records
