"""Tests for UNAM IIH open-access books & SIL Wolgemuth Mecayapan ingestors."""

from __future__ import annotations

from tlahtolli.ingest.unam_sil import (
    extract_numbered_blocks,
    parse_brockway_interlinear_ocr_traces,
    parse_generic_book_ocr_traces,
    parse_numbered_bilingual_ocr_traces,
    parse_thouvenot_text,
    parse_wolgemuth_mecayapan_text,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import (
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    ReleaseProfile,
    SpdxLicense,
    Tier,
)


def test_parse_thouvenot_text_extracts_valence_and_preterite() -> None:
    sample = """T
tacalihui, ni: estar desollado, o rozado de
algún golpe que me di. pret.: onitacaliuh.2
tacatl: mata de albahaca, o de cosa semejante.2
tacol: el hombro.2 tacol +: molledo.
DR © 2015. Universidad Nacional Autónoma de México
"""
    recs = parse_thouvenot_text(sample, letter_slug="t")
    assert len(recs) == 3
    first = recs[0]
    assert first.tier == Tier.LEXICAL_MORPH
    assert first.src_lang == LanguageCode.ES
    assert first.tgt_lang == LanguageCode.NAH
    assert first.tgt_text == "tacalihui"
    assert "desollado" in first.src_text
    assert first.morph_gloss == "valence=ni | preterito=onitacaliuh"
    assert first.variant == NahuatlVariant.NCI
    assert first.license == SpdxLicense.CC_BY_NC_ND_4_0
    assert first.allowed_in(ReleaseProfile.APACHE2) is False
    assert first.allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is False
    assert first.allowed_in(ReleaseProfile.RESEARCH_ALL) is True


def test_parse_wolgemuth_mecayapan_repairs_saltillo_and_extracts_examples() -> None:
    sample = """NÁHUATL-ESPAÑOL
atimi' s. piojo Aticmatij siga âmiqui atimi¬ cuâ¬ timâltiáj.
Quién sabe si se muere ahogado el piojo cuando nos bañamos.
[pos.: iyatin]
xachi s. mosca
"""
    recs = parse_wolgemuth_mecayapan_text(sample)
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    par = [r for r in recs if r.tier == Tier.PARALLEL_SILVER]
    assert len(lex) == 2
    assert lex[0].tgt_text == "atimi'"
    assert lex[0].src_text == "piojo"
    assert lex[0].variant == NahuatlVariant.NHX
    assert len(par) == 1
    assert "atimi' cuâ'" in (par[0].tgt_text or "")
    assert "se muere ahogado" in par[0].src_text


def test_extract_numbered_blocks_handles_facing_pages() -> None:
    page = """DE PORFIRIO DÍAZ A ZAPATA
33. Ye yiman ye nihuehueiton notatzitzihuan onechmiquilique.
34. "Tetepiton cihuatontli", oquito in inspector.
DR © 2022. Universidad Nacional Autónoma de México
"""
    blocks = dict(extract_numbered_blocks(page))
    assert set(blocks.keys()) == {33, 34}
    assert blocks[33].startswith("Ye yiman")


def _dummy_trace(pdf: str, page: int, md: str) -> OcrTraceRecord:
    return OcrTraceRecord(
        trace_id=f"t{page:04d}",
        source="test_ocr",
        source_pdf=pdf,
        page_number=page,
        dpi=130,
        image_relpath=f"images/p{page}.jpg",
        image_sha256="a" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=md,
    )


def test_parse_numbered_bilingual_ocr_traces_aligns_multipage_fables() -> None:
    t1 = _dummy_trace(
        "esopo.pdf",
        10,
        "INSTITUTO DE INVESTIGACIONES HISTÓRICAS\n\n"
        "### 4. Acuetzpali yhuan coyotl\n"
        "Centlamantli acuetzpali mochihua yn ompa Egipto, atlan nemi [f. 180r] cenca temahmauhti.",
    )
    t2 = _dummy_trace(
        "esopo.pdf",
        39,
        "### 4. *El cocodrilo y el coyote*\n"
        "Hay una clase de lagarto que vive en el agua de Egipto y es muy espantoso en su aspecto.",
    )
    recs = parse_numbered_bilingual_ocr_traces(
        [t1, t2],
        source="unam_esopo",
        variant=NahuatlVariant.NCI,
        attribution="Test",
    )
    assert len(recs) == 1
    assert recs[0].src_lang == LanguageCode.ES
    assert "lagarto" in recs[0].src_text
    assert "Centlamantli acuetzpali" in (recs[0].tgt_text or "")
    assert "[f. 180r]" not in (recs[0].tgt_text or "")


def test_parse_brockway_and_generic_ocr_traces() -> None:
    tb = _dummy_trace(
        "brockway.pdf",
        16,
        "ni-k-piy-a\u2003tlen\u2003ni-ya-s\u2003mostla\u2003\u2003\u2003*I have to go tomorrow.*\n"
        "*I-it-have-PRES what I-go-FUT tomorrow*\n\n"
        "| nian akin ki-mati kani ya-s<br>*not:even who it-know where go-FUT* "
        "| *No one knows where he will go.* |",
    )
    brecs = parse_brockway_interlinear_ocr_traces([tb])
    assert len(brecs) == 2
    assert brecs[0].tgt_text == "nikpiya tlen niyas mostla"
    assert brecs[0].src_text == "I have to go tomorrow."
    assert brecs[0].variant == NahuatlVariant.NCJ

    tg = _dummy_trace(
        "michoacan.pdf",
        16,
        "| Panpadios totolita kuajmatilizli | Gracias gallinita de todo corazón |\n\n"
        "In uiltopal palane kapa unka kuikaluiltika pan se layua itech in altepetl uan tlakamej.",
    )
    grecs = parse_generic_book_ocr_traces(
        [tg],
        source="inpi_michoacan_ncl",
        variant=NahuatlVariant.NCL,
        attribution="Test",
        domain=Domain.LITERARY,
        orthography=Orthography.UNKNOWN,
    )
    assert any(r.tier == Tier.PARALLEL_SILVER for r in grecs)
    assert any(r.tier == Tier.CPT_MONO for r in grecs)
