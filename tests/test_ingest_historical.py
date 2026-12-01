"""Unit tests for Molina (1571) OCR lexical parser and Brinton (1887) ingestors."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.historical import (
    parse_brinton_anp_vocabulary,
    parse_molina_ocr_trace,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.quality import enrich_record, passes_quality_gate
from tlahtolli.schema import LanguageCode, NahuatlVariant, Orthography, SpdxLicense, Tier


def test_parse_molina_part2_extracts_valence_and_preterite() -> None:
    trace = OcrTraceRecord(
        source="molina_1571_vocabulario",
        source_pdf="molina_1571_vocabulario.pdf",
        page_number=275,
        dpi=130,
        image_relpath="images/p0275.jpg",
        image_sha256="a" * 64,
        teacher_model="gpt-6.2-sol",
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        raw_markdown=(
            "A ANTE T. 8\n\n"
            "Atilia. nitla. derretir algo, o frechar arco. Preterito. onitlaatili.\n"
            "Atl. agua, orines, guerra, o la mollera de la cabeça.\n"
            "Atlacatlatoani. idem.\n"
            "Atlacayotica. inhumanamente. aduerbio.\n"
        ),
    )

    records = parse_molina_ocr_trace(trace)
    assert len(records) == 3

    atilia = records[0]
    assert atilia.tier == Tier.LEXICAL_MORPH
    assert atilia.src_lang == LanguageCode.ES
    assert atilia.tgt_lang == LanguageCode.NAH
    assert atilia.tgt_text == "Atilia"
    assert atilia.src_text == "derretir algo, o frechar arco"
    assert atilia.morph_gloss == "valence=nitla. | preterito=onitlaatili"

    atl = enrich_record(records[1])
    assert atl.tgt_text == "Atl"
    assert passes_quality_gate(atl) is True

    adv = records[2]
    assert adv.tgt_text == "Atlacayotica"
    assert adv.src_text == "inhumanamente"
    assert adv.morph_gloss == "pos=adv"


def test_parse_molina_part1_joins_indented_lines_and_skips_assi_refs() -> None:
    trace = OcrTraceRecord(
        source="molina_1571_vocabulario",
        source_pdf="molina_1571_vocabulario.pdf",
        page_number=20,
        dpi=130,
        image_relpath="images/p0020.jpg",
        image_sha256="b" * 64,
        teacher_model="gpt-6.2-sol",
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        raw_markdown=(
            "## A ANTE D.\n\n"
            "Adereçado assi. tlaixamini.\n"
            "Adereçar y componer lo que esta mal puesto y des-\n"
            "  concertado. nitla, uelteca.\n"
            "Adiue. coyotl.\n"
        ),
    )

    records = parse_molina_ocr_trace(trace)
    assert len(records) == 2
    assert records[0].src_text == "Adereçar y componer lo que esta mal puesto y desconcertado"
    assert records[0].tgt_text == "nitla, uelteca"
    assert records[1].src_text == "Adiue"
    assert records[1].tgt_text == "coyotl"


def test_parse_brinton_vocabulary_handles_continuations_and_skips_see_refs(tmp_path: Path) -> None:
    sample = (
        ("x" * 100_005)
        + "\nVOCABULARY.\n\n\nIntro paragraph.\n\n"
        + "A, _adv_. No, not, in comp.\n"
        + "ACALLI, _n_. A boat, of any kind.\n"
        + "AMEYALLI, _n_. A fountain, a stream; _lit_., flowing\n"
        + "      water.\n"
        + "AMOXTECATL, _n_. See XXV, 8, note.\n"
        + "ACOHUETZI, _v_. To console, to make glad. I, 3.\n"
        + "\n\nINDEX OF NAHUATL PROPER NAMES, WITH EXPLANATIONS.\n"
    )
    txt = tmp_path / "anp.txt"
    txt.write_text(sample, encoding="utf-8")

    records = parse_brinton_anp_vocabulary(txt)
    lemmas = [r.tgt_text for r in records]
    assert "acalli" in lemmas
    assert "ameyalli" in lemmas
    assert "acohuetzi" in lemmas
    assert "amoxtecatl" not in lemmas

    ameyalli = next(r for r in records if r.tgt_text == "ameyalli")
    assert ameyalli.src_text == "A fountain, a stream; lit., flowing water"
    assert ameyalli.morph_gloss == "pos=n | etymology_in_gloss"

    acohuetzi = next(r for r in records if r.tgt_text == "acohuetzi")
    assert acohuetzi.src_text == "To console, to make glad"


def test_ingest_wikisource_pd_nahuatl_strips_markup(tmp_path: Path) -> None:
    import json

    from tlahtolli.ingest.historical import ingest_wikisource_pd_nahuatl
    from tlahtolli.schema import ReleaseProfile, SpdxLicense, Tier

    sample = [
        {
            "title": "1610 petition by don Gerónimo Márquez",
            "wikitext": (
                "<small>{{nahuatl-page}}</small>\n\n"
                "''The following is an editorial note.''\n\n"
                "&nbsp; Nomahuitztlatocatzine mixpatzico onihualla in nehuatl "
                "nicnotlacatl in nican ipan altepetl Cuauhnahuac.\n"
                "[[Category:Nahuatl]]"
            ),
        }
    ]
    p = tmp_path / "ws.json"
    p.write_text(json.dumps(sample), encoding="utf-8")

    records = ingest_wikisource_pd_nahuatl(p)
    assert len(records) == 1
    assert records[0].tier == Tier.CPT_MONO
    assert records[0].license == SpdxLicense.PUBLIC_DOMAIN
    assert records[0].allowed_in(ReleaseProfile.APACHE2)
    assert "Nomahuitztlatocatzine" in records[0].src_text
    assert "editorial note" not in records[0].src_text
