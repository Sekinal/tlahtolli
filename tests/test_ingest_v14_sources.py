"""Tests for Tlahtolli v1.4 living-variant & Robelo 1904 parsers."""

from __future__ import annotations

from tlahtolli.ingest.historical import parse_robelo_1904_ocr_traces
from tlahtolli.ingest.v14_sources import (
    parse_bold_parallel_ocr_traces,
    parse_facing_page_lines_ocr_traces,
    parse_mdc_trs_xml,
    parse_sil_brewer_nhg_ocr_traces,
    parse_tlalocan_numbered_text,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import (
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)


def _trace(page: int, md: str, *, variant: NahuatlVariant = NahuatlVariant.NCI) -> OcrTraceRecord:
    return OcrTraceRecord(
        source="test",
        source_pdf="test.pdf",
        page_number=page,
        dpi=130,
        image_relpath=f"images/p{page:04d}.jpg",
        image_sha256="a" * 64,
        teacher_model="claude-haiku-5-5",
        variant=variant,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        raw_markdown=md,
    )


def test_parse_robelo_1904_ocr_traces_extracts_aztequismos_and_toponyms() -> None:
    md = (
        "**Ahuatepec** ........ AHUA-TEPE-C: *ahuatl*, encino; *tepetl*, cerro; *c*, en: "
        "«En el cerro de los encinos.»\n\n"
        "**Amesquite** ....... (A-MIZQUITL: *atl*, agua; *mizquitl*, mezquite (V.)). "
        "Árbol mexicano del género amate. (4)."
    )
    recs = parse_robelo_1904_ocr_traces([_trace(69, md)])
    assert len(recs) == 2
    assert recs[0].tgt_text == "Ahuatepec"
    assert recs[0].src_text == "En el cerro de los encinos"
    assert recs[0].morph_gloss is not None
    assert "AHUA-TEPE-C" in recs[0].morph_gloss
    assert recs[1].tgt_text == "Amesquite"
    assert recs[1].src_text == "Árbol mexicano del género amate"
    assert recs[1].license == SpdxLicense.PUBLIC_DOMAIN


def test_parse_mdc_trs_xml_decodes_latin1_and_cleans_tags() -> None:
    xml_str = (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n'
        '<!DOCTYPE Trans SYSTEM "trans-14.dtd">\n'
        '<Trans><Episode><Section><Turn startTime="0" endTime="5">'
        '<Sync time="0"/>¿Neh, kwali tine:chtapowi:s *pues** ta:taman sese:k te:in tiki:xmati?'
        '<Comment desc="Nota del lingüista"/> wa:n nochi totlakwal.'
        "</Turn></Section></Episode></Trans>"
    )
    recs = parse_mdc_trs_xml(
        xml_str.encode("latin-1"),
        doc_id="omitl_frio",
        source="mdc_zacatlan_nhi_trs",
        variant=NahuatlVariant.NHI,
        orthography=Orthography.INALI,
        license_spdx=SpdxLicense.CC_BY_ND_4_0,
        attribution="Amith et al.",
    )
    assert len(recs) == 1
    assert recs[0].tier == Tier.CPT_MONO
    assert "Nota del lingüista" not in recs[0].src_text
    assert "*pues**" not in recs[0].src_text
    assert "tine:chtapowi:s" in recs[0].src_text
    assert recs[0].license == SpdxLicense.CC_BY_ND_4_0


def test_parse_tlalocan_numbered_text_aligns_trilingual_blocks() -> None:
    nah_sents = " ".join(
        f"({i}) Nopa chapoli nemiyaya tsakatsala kampa xiwitl." for i in range(1, 13)
    )
    es_sents = " ".join(
        f"({i}) El chapulín andaba debajo del pasto en el campo." for i in range(1, 13)
    )
    en_sents = " ".join(
        f"({i}) The cricket was walking on the grass in the field." for i in range(1, 13)
    )
    recs = parse_tlalocan_numbered_text(
        f"{nah_sents}\n\n{es_sents}\n\n{en_sents}",
        doc_slug="551_chapoli",
        source="unam_tlalocan_551_nhe",
        variant=NahuatlVariant.NHE,
        orthography=Orthography.INALI,
        license_spdx=SpdxLicense.CC_BY_NC_SA_4_0,
        attribution="UNAM Tlalocan",
    )
    # 12 distinct numbers, deduped to 1 unique ES-NAH + 1 unique EN-NAH since text repeats
    assert len(recs) == 2
    langs = {r.src_lang for r in recs}
    assert langs == {LanguageCode.ES, LanguageCode.EN}
    assert all(r.tier == Tier.PARALLEL_GOLD for r in recs)


def test_parse_sil_brewer_nhg_and_phrasebooks() -> None:
    brewer_p1 = _trace(
        38,
        "**cueva** *ustutl*\n  no tengas cuidado *amo xicpia cuiröro*",
        variant=NahuatlVariant.NHG,
    )
    brewer_p2 = _trace(180, "öpöntli (pl: öpönme) zanja\nöpöto pato", variant=NahuatlVariant.NHG)
    b_recs = parse_sil_brewer_nhg_ocr_traces([brewer_p1, brewer_p2])
    assert len(b_recs) == 4
    assert any(r.src_text == "cueva" and r.tgt_text == "ustutl" for r in b_recs)
    assert any(r.src_text == "zanja" and r.tgt_text == "öpöntli" for r in b_recs)

    ngu_page = _trace(
        41, "**In telpochtli *paki.***\nEste joven *está feliz.*", variant=NahuatlVariant.NGU
    )
    ngu_recs = parse_bold_parallel_ocr_traces(
        [ngu_page],
        source="sil_ngu_puede_hablar",
        variant=NahuatlVariant.NGU,
        attribution="SIL",
    )
    assert len(ngu_recs) == 1
    assert ngu_recs[0].src_text == "Este joven está feliz."
    assert ngu_recs[0].tgt_text == "In telpochtli paki."

    nch_p1 = _trace(
        32, "# NÁHUAT\n\nHuejcatzontzi ni mesa.\nAmo onca at.", variant=NahuatlVariant.NCH
    )
    nch_p2 = _trace(
        33, "# ESPAÑOL\n\nLa mesa no está pesada.\nNo hay agua.", variant=NahuatlVariant.NCH
    )
    nch_recs = parse_facing_page_lines_ocr_traces(
        [nch_p1, nch_p2],
        source="sil_nch_hablamos",
        variant=NahuatlVariant.NCH,
        attribution="SIL",
    )
    assert len(nch_recs) == 2
    assert nch_recs[1].src_text == "No hay agua."
    assert nch_recs[1].tgt_text == "Amo onca at."
