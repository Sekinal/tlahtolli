"""Unit tests for the Tatoeba CC-BY-2.0-FR parallel sentence ingestor."""

from __future__ import annotations

from tlahtolli.ingest.tatoeba import parse_tatoeba_sentence_payload
from tlahtolli.schema import LanguageCode, NahuatlVariant, SpdxLicense, Tier


def test_parse_tatoeba_prefers_direct_and_preserves_attribution() -> None:
    payload = {
        "id": 3553240,
        "text": "Tejua amo ti conetl.",
        "lang": "ngu",
        "license": "CC BY 2.0 FR",
        "owner": "isaias",
        "is_unapproved": False,
        "translations": [
            {
                "id": 1,
                "text": "Indirect English.",
                "lang": "eng",
                "license": "CC BY 2.0 FR",
                "owner": "u1",
                "is_unapproved": False,
                "is_direct": False,
            },
            {
                "id": 69737,
                "text": "You are no longer a baby.",
                "lang": "eng",
                "license": "CC BY 2.0 FR",
                "owner": "CK",
                "is_unapproved": False,
                "is_direct": True,
            },
            {
                "id": 455697,
                "text": "Ya no eres ningún bebé.",
                "lang": "spa",
                "license": "CC BY 2.0 FR",
                "owner": "Shishir",
                "is_unapproved": False,
                "is_direct": False,
            },
        ],
    }

    recs = parse_tatoeba_sentence_payload(payload)
    assert len(recs) == 2

    en_rec = next(r for r in recs if r.src_lang == LanguageCode.EN)
    es_rec = next(r for r in recs if r.src_lang == LanguageCode.ES)
    assert en_rec.src_text == "You are no longer a baby."
    assert en_rec.variant == NahuatlVariant.NGU
    assert en_rec.tier == Tier.PARALLEL_SILVER
    assert en_rec.license == SpdxLicense.CC_BY_2_0_FR
    assert "isaias" in en_rec.attribution
    assert "CK" in en_rec.attribution
    assert es_rec.src_text == "Ya no eres ningún bebé."


def test_parse_tatoeba_skips_unapproved_and_unknown_license() -> None:
    unapproved = {
        "id": 10,
        "text": "Cualli tonalli.",
        "lang": "nah",
        "license": "CC BY 2.0 FR",
        "owner": "user",
        "is_unapproved": True,
        "translations": [],
    }
    bad_license = {
        "id": 11,
        "text": "Cualli tonalli.",
        "lang": "nah",
        "license": "All Rights Reserved",
        "owner": "user",
        "is_unapproved": False,
        "translations": [
            {
                "id": 12,
                "text": "Buenos días.",
                "lang": "spa",
                "license": "CC BY 2.0 FR",
                "owner": "u2",
                "is_unapproved": False,
                "is_direct": True,
            }
        ],
    }
    assert parse_tatoeba_sentence_payload(unapproved) == []
    assert parse_tatoeba_sentence_payload(bad_license) == []
