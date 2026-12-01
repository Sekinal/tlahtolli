"""Unit tests for the Kaikki / Wiktextract Wiktionary JSONL ingestor."""

from __future__ import annotations

from tlahtolli.ingest.wiktionary import parse_wiktionary_entry
from tlahtolli.schema import LanguageCode, NahuatlVariant, ReleaseProfile, SpdxLicense, Tier


def test_parse_wiktionary_entry_emits_lexical_and_example_records() -> None:
    entry = {
        "word": "kalli",
        "pos": "noun",
        "etymology_text": "From Proto-Nahuan *kali.",
        "senses": [
            {
                "glosses": ["house", "building"],
                "examples": [
                    {
                        "text": "Ni kalli ueyi.",
                        "translation": "This house is big.",
                    }
                ],
            }
        ],
    }

    recs = parse_wiktionary_entry(entry, variant=NahuatlVariant.NHE)
    assert len(recs) == 2

    lex = recs[0]
    assert lex.tier == Tier.LEXICAL_MORPH
    assert lex.src_lang == LanguageCode.EN
    assert lex.tgt_lang == LanguageCode.NAH
    assert lex.tgt_text == "kalli"
    assert lex.src_text == "house; building"
    assert lex.license == SpdxLicense.CC_BY_SA_4_0
    assert lex.allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is True
    assert lex.allowed_in(ReleaseProfile.APACHE2) is False
    assert lex.morph_gloss == "pos=noun | etym=From Proto-Nahuan *kali."

    ex = recs[1]
    assert ex.tier == Tier.PARALLEL_SILVER
    assert ex.src_text == "This house is big."
    assert ex.tgt_text == "Ni kalli ueyi."
