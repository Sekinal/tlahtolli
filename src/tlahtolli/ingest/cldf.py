"""CLDF Wordlist (`CC-BY-4.0`) ingestor for multi-dialect Nahuan comparative lexicons.

Supports standard Lexibank CLDF repositories (`languages.csv`, `parameters.csv`, `forms.csv`)
such as `lexibank/davletshinaztecan` (Davletshin 2012, CC-BY-4.0), mapping ISO 639-3 codes
directly to `NahuatlVariant` and preserving segmented phonological transcriptions in `morph_gloss`.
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

_ISO_TO_VARIANT: dict[str, NahuatlVariant] = {v.value: v for v in NahuatlVariant}


def ingest_cldf_wordlist(
    cldf_dir: Path,
    *,
    source: str,
    attribution: str,
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_4_0,
) -> list[DatasetRecord]:
    """Ingest a Lexibank CLDF wordlist directory into Tier B `LEXICAL_MORPH` records.

    Only rows whose language ISO 639-3 code maps to a registered `NahuatlVariant` are kept
    (proto-languages and non-Nahuan sister languages are skipped).
    """
    lang_map: dict[str, tuple[NahuatlVariant, str]] = {}
    with (cldf_dir / "languages.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            iso = (row.get("ISO639P3code") or "").strip().lower()
            variant = _ISO_TO_VARIANT.get(iso)
            if variant is not None and variant != NahuatlVariant.UNKNOWN:
                lang_id = (row.get("ID") or "").strip()
                lang_name = (row.get("Name") or iso).strip()
                if lang_id:
                    lang_map[lang_id] = (variant, lang_name)

    param_map: dict[str, str] = {}
    with (cldf_dir / "parameters.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("ID") or "").strip()
            raw_concept = row.get("Name") or row.get("Concepticon_Gloss") or ""
            concept = normalize_text(raw_concept).strip()
            if pid and concept:
                param_map[pid] = concept

    records: list[DatasetRecord] = []
    with (cldf_dir / "forms.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            lang_id = (row.get("Language_ID") or "").strip()
            if lang_id not in lang_map:
                continue
            variant, lang_name = lang_map[lang_id]
            pid = (row.get("Parameter_ID") or "").strip()
            concept = param_map.get(pid, "")
            form = normalize_text(row.get("Form") or row.get("Value") or "").strip()
            # Skip reconstructed forms or empty entries
            if not concept or not form or form.startswith("*"):
                continue
            segments = (row.get("Segments") or "").strip()
            morph_parts = [f"variety={lang_name}"]
            if segments:
                morph_parts.append(f"segments={segments}")

            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{variant.value}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=concept,
                    tgt_text=form,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=" | ".join(morph_parts),
                )
            )

    return records
