"""Unit tests for the Kaikki / Wiktextract Wiktionary JSONL ingestor."""

from __future__ import annotations

from pathlib import Path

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


def test_ingest_eswiktionary_and_nahwiktionary_extract_spanish_glosses(tmp_path: Path) -> None:
    import bz2
    import json

    from tlahtolli.ingest.wiktionary import (
        ingest_eswiktionary_kaikki_jsonl,
        ingest_nahwiktionary_xml_bz2,
    )

    es_jsonl = tmp_path / "eswikt.jsonl"
    es_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "word": "kalli",
                        "lang_code": "nch",
                        "pos": "noun",
                        "senses": [{"glosses": ["Casa."]}],
                    }
                ),
                # Identical loanword should be skipped
                json.dumps(
                    {
                        "word": "Japón",
                        "lang_code": "nch",
                        "pos": "name",
                        "senses": [{"glosses": ["Japón."]}],
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    es_recs = ingest_eswiktionary_kaikki_jsonl(es_jsonl)
    assert len(es_recs) == 1
    assert es_recs[0].src_lang == LanguageCode.ES
    assert es_recs[0].variant == NahuatlVariant.NCH
    assert es_recs[0].src_text == "Casa."
    assert es_recs[0].tgt_text == "kalli"

    xml = (
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">'
        "<page><title>pájaro</title><ns>0</ns><revision><text>"
        "{{-es-}}\n{{-noun-es-}}\n;1: '''[[tototl]]'''\n"
        "</text></revision></page></mediawiki>"
    )
    bz = tmp_path / "nahwikt.xml.bz2"
    bz.write_bytes(bz2.compress(xml.encode("utf-8")))
    nah_recs = ingest_nahwiktionary_xml_bz2(bz)
    assert len(nah_recs) == 1
    assert nah_recs[0].src_text == "pájaro"
    assert nah_recs[0].tgt_text == "tototl"
    assert nah_recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is True
    assert nah_recs[0].allowed_in(ReleaseProfile.APACHE2) is False
