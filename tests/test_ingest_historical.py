"""Unit tests for Molina (1571) OCR lexical parser and Brinton (1887) ingestors."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.historical import (
    parse_arenas_1728_ocr_traces,
    parse_brinton_anp_vocabulary,
    parse_brinton_rig_veda_glossary,
    parse_colonial_confessionario_ocr_traces,
    parse_molina_ocr_trace,
    parse_simeon_1885_ocr_traces,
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


def test_parse_brinton_rig_veda_and_simeon_1885_pd(tmp_path: Path) -> None:
    rva_txt = tmp_path / "rva.txt"
    rva_txt.write_text(
        "GLOSSARY.\n\nAcatl, III, 5. Reed, cane.\nAmo, _adv._, no, not, negative.\nINDEX.\n",
        encoding="utf-8",
    )
    rva_recs = parse_brinton_rig_veda_glossary(rva_txt)
    assert len(rva_recs) == 2
    assert rva_recs[0].tgt_text == "acatl"
    assert rva_recs[0].src_text == "Reed, cane"
    assert rva_recs[0].license == SpdxLicense.PUBLIC_DOMAIN

    sim_trace = OcrTraceRecord(
        source="simeon_1885_dictionnaire_pd",
        source_pdf="simeon_1885_dictionnaire.pdf",
        page_number=92,
        dpi=130,
        image_relpath="images/p0092.jpg",
        image_sha256="c" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "6 DICTIONNAIRE DE LA LANGUE NAHUATL.\n\n"
            "**ACAMAPILLI**, s. Roseau, baguette. RR. *acatl, mapilli*.\n\n"
            "**AACANA**, p. ᴏᴀᴀᴄᴀɴ, fréq. de ᴀᴄᴀɴᴀ : vanner, nettoyer.\n"
        ),
    )
    sim_recs = parse_simeon_1885_ocr_traces([sim_trace])
    assert len(sim_recs) == 2
    assert sim_recs[0].src_lang == LanguageCode.FR
    assert sim_recs[0].tgt_text == "acamapilli"
    assert sim_recs[0].morph_gloss == "pos=s. | roots=acatl, mapilli"
    assert "oaacan" in sim_recs[1].src_text
    assert sim_recs[0].license == SpdxLicense.PUBLIC_DOMAIN

    arenas_p1 = OcrTraceRecord(
        source="arenas_1611_vocabulario_manual_pd",
        source_pdf="arenas_1728_vocabulario_manual.pdf",
        page_number=30,
        dpi=130,
        image_relpath="images/p0030.jpg",
        image_sha256="d" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "| donde estuvistes- | campa oancatca |\n| diez mil- | çenxiquipilli macui-<br>li |"
        ),
    )
    arenas_p2 = OcrTraceRecord(
        source="arenas_1611_vocabulario_manual_pd",
        source_pdf="arenas_1728_vocabulario_manual.pdf",
        page_number=125,
        dpi=130,
        image_relpath="images/p0125.jpg",
        image_sha256="e" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown="| AHMO ximo-<br>mauhti | No tengas miedo |",
    )
    ar_recs = parse_arenas_1728_ocr_traces([arenas_p1, arenas_p2])
    assert len(ar_recs) == 3
    assert ar_recs[0].src_text == "donde estuvistes"
    assert ar_recs[0].tgt_text == "campa oancatca"
    assert ar_recs[1].tgt_text == "çenxiquipilli macuili"
    assert ar_recs[2].src_text == "No tengas miedo"
    assert ar_recs[2].tgt_text == "AHMO ximomauhti"
    assert ar_recs[2].license == SpdxLicense.PUBLIC_DOMAIN

    conf = OcrTraceRecord(
        source="molina_1565_confessionario_breve_pd",
        source_pdf="molina_1565.pdf",
        page_number=16,
        dpi=130,
        image_relpath="images/p0016.jpg",
        image_sha256="f" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "**Nahuatl**\n\n"
            "¶ Cuix ticneltocac in temictli?\n\n"
            "¶ Cuix ica oticqua tlacatecolotl yuen?\n\n"
            "**Castellano**\n\n"
            "¶ Creiste en los sueños de la noche?\n\n"
            "¶ Comiste alguna vez la ofrenda del demonio?\n"
        ),
    )
    conf_recs = parse_colonial_confessionario_ocr_traces(
        [conf], source="molina_1565_pd", attribution="Molina 1565"
    )
    assert len(conf_recs) == 2
    assert conf_recs[0].tier == Tier.PARALLEL_SILVER
    assert "sueños" in conf_recs[0].src_text
    assert "temictli" in (conf_recs[0].tgt_text or "")
    assert conf_recs[0].license == SpdxLicense.PUBLIC_DOMAIN
