"""Tests for Google SMOL GATITOS (`CC-BY-4.0`) ingestor."""

from __future__ import annotations

import json
from pathlib import Path

from tlahtolli.ingest.gatitos import ingest_google_smol_gatitos
from tlahtolli.schema import (
    LanguageCode,
    NahuatlVariant,
    ReleaseProfile,
    SpdxLicense,
    Tier,
)


def test_ingest_google_smol_gatitos_deduplicates_both_directions(tmp_path: Path) -> None:
    en_nhe = tmp_path / "en_nhe.jsonl"
    nhe_en = tmp_path / "nhe_en.jsonl"

    en_nhe.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "src": "Hello",
                        "trgs": ["Piali", "Niltze"],
                        "sl": "en",
                        "tl": "nhe",
                        "is_source_orig": True,
                    }
                ),
                json.dumps(
                    {
                        "src": "water",
                        "trgs": ["atl"],
                        "sl": "en",
                        "tl": "nhe",
                        "is_source_orig": True,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    nhe_en.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "src": "atl",
                        "trgs": ["water", "liquid"],
                        "sl": "en",
                        "tl": "nhe",
                        "is_source_orig": False,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    records = ingest_google_smol_gatitos([en_nhe, nhe_en], variant=NahuatlVariant.NHE)
    # 2 ("Hello"->"Piali", "Hello"->"Niltze") + 1 ("water"->"atl") + 1 ("liquid"->"atl")
    assert len(records) == 4
    pairs = {(r.src_text, r.tgt_text) for r in records}
    assert ("Hello", "Piali") in pairs
    assert ("water", "atl") in pairs
    assert ("liquid", "atl") in pairs
    assert all(r.tier == Tier.LEXICAL_MORPH for r in records)
    assert all(r.src_lang == LanguageCode.EN and r.tgt_lang == LanguageCode.NAH for r in records)
    assert all(r.license == SpdxLicense.CC_BY_4_0 for r in records)
    assert all(r.allowed_in(ReleaseProfile.APACHE2) for r in records)
