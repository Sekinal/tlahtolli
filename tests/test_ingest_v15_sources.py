"""Tests for Tlahtolli v1.5 archival & institutional parsers."""

from __future__ import annotations

from tlahtolli.ingest.historical import (
    parse_cortes_1765_guadalajara_ocr_traces,
    parse_robelo_toponyms_ocr_traces,
    parse_simeon_1889_chimalpahin_ocr_traces,
)
from tlahtolli.ingest.v15_sources import (
    parse_dgeiib_vocabulario_text,
    parse_florentine_codex_folio_dict,
    parse_idiez_tlahtolxitlauhcayotl_text,
    parse_karttunen_analytical_ocr_traces,
    parse_matias_acatlan_ngu_ocr_traces,
    parse_mhernandez_huasteca_html,
    parse_xochitlahtolli_zongolica_text,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import (
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)


def _trace(page: int, md: str) -> OcrTraceRecord:
    return OcrTraceRecord(
        source="test_pd",
        source_pdf="test.pdf",
        page_number=page,
        dpi=130,
        image_relpath=f"images/p{page:04d}.jpg",
        image_sha256="b" * 64,
        teacher_model="claude-haiku-5-5",
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        raw_markdown=md,
    )


def test_parse_florentine_codex_folio_dict_emits_trilingual_pairs() -> None:
    folio_data: dict[str, object] = {
        "book_number": 11,
        "folio": "12r",
        "texts": {
            "nahuatl_col": [
                {
                    "type": "transcription",
                    "html": (
                        "<p>In quauhtli cenca chicauac tototl, in ixtelolo tlatla.</p>"
                        "<p>Auh in ichan ompa tepeticpac ca.</p>"
                    ),
                },
                {
                    "type": "translation",
                    "html": (
                        "<p>The eagle is a very strong bird<sup class='footnote-ref'>1</sup>, "
                        "whose eyes burn brightly.</p>"
                        "<p>And its home is up on the mountain top.</p>"
                    ),
                },
            ],
            "spanish_col": [
                {
                    "type": "transcription",
                    "html": (
                        "<p>El águila es ave muy recia de ojos relumbrantes y habita en lo alto "
                        "de las sierras y peñascos.</p>"
                    ),
                }
            ],
        },
    }
    recs = parse_florentine_codex_folio_dict(folio_data)
    en_recs = [r for r in recs if r.src_lang == LanguageCode.EN]
    es_recs = [r for r in recs if r.src_lang == LanguageCode.ES]
    assert len(en_recs) == 2
    assert en_recs[0].tier == Tier.PARALLEL_GOLD
    assert "footnote" not in en_recs[0].src_text.lower()
    assert "1," not in en_recs[0].src_text
    assert len(es_recs) == 1
    assert es_recs[0].tier == Tier.PARALLEL_SILVER
    assert all(r.license == SpdxLicense.UNKNOWN for r in recs)


def test_parse_dgeiib_vocabulario_text_extracts_lex_and_examples() -> None:
    sample = (
        "atlatl. n. Lanza. Ejemplo: kimikti ika iatlatl, lo mató con su lanza.\natoli. n. Atole.\n"
    )
    recs = parse_dgeiib_vocabulario_text(sample)
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    ex = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(lex) == 2
    assert lex[0].tgt_text == "atlatl"
    assert lex[0].src_text == "Lanza"
    assert len(ex) == 1
    assert ex[0].tgt_text == "kimikti ika iatlatl"
    assert ex[0].src_text == "lo mató con su lanza"


def test_parse_simeon_1889_chimalpahin_and_robelo_toponyms() -> None:
    chim_md = (
        "# SIXIÈME RELATION 15\n\n"
        "VI tochtli xihuitl, 1602 años¹. Ypan in xiuitl yhquac moxtlauh matlacmatl tlaolli "
        "chiconxiuhpan yn quicuico juez.\n\n"
        "*Année 6 lapin, 1602. En cette année, on paya dix mesures de maïs pour sept ans "
        "lorsque le juge vint les percevoir.*"
    )
    chim_recs = parse_simeon_1889_chimalpahin_ocr_traces([_trace(65, chim_md)])
    assert len(chim_recs) == 1
    assert chim_recs[0].src_lang == LanguageCode.FR
    assert chim_recs[0].tier == Tier.PARALLEL_GOLD
    assert chim_recs[0].license == SpdxLicense.PUBLIC_DOMAIN
    assert "¹" not in (chim_recs[0].tgt_text or "")

    robelo_md = (
        "**Atexcapa.** El nombre propio mexicano es *Atezcapan*, que se compone de *atl*, agua, "
        'y *tezcatl*, espejo; y significa: "En el espejo de agua."'
    )
    rob_recs = parse_robelo_toponyms_ocr_traces(
        [_trace(50, robelo_md)],
        source="robelo_1897_morelos_pd",
        attribution="Robelo 1897 (Public Domain).",
    )
    assert len(rob_recs) == 1
    assert rob_recs[0].tgt_text == "Atexcapa"
    assert rob_recs[0].src_text == "En el espejo de agua"
    assert rob_recs[0].license == SpdxLicense.PUBLIC_DOMAIN

    cortes_md = (
        "Contentar.\n*Iolalia.*\n\n"
        "Oy, ha tres dias.\n*Axcan iei tonalme.*\n\n"
        "*Quizá con enojo, ó impaciencia les has deseado alguna cosa mala?* "
        "Azo ica qualanilizt, nozo ica impaciencia otiquin quelehuili te cosa amoqualli?"
    )
    cortes_recs = parse_cortes_1765_guadalajara_ocr_traces([_trace(90, cortes_md)])
    assert len(cortes_recs) == 3
    assert any(r.tier == Tier.LEXICAL_MORPH and r.tgt_text == "Iolalia" for r in cortes_recs)
    assert any(
        r.tier == Tier.PARALLEL_GOLD and "qualanilizt" in (r.tgt_text or "") for r in cortes_recs
    )


def test_parse_xochitlahtolli_zongolica_text_extracts_lex_roots_and_examples() -> None:
    sample = (
        "ATLITIA, ATLITIH, ATLITI v. 4 – Dar de beber agua. "
        "Ej. okatlitih iitzkuin – dio de beber a su perro. R. atl, itia.\n"
        "ATENTLI s. – Orilla del río. Sin. atempa.\n"
        "ATEOCHIWALLI véa. teochiwalatl.\n"
    )
    recs = parse_xochitlahtolli_zongolica_text(sample)
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    ex = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(lex) == 2
    assert lex[0].variant == NahuatlVariant.NLV
    assert lex[0].src_text == "Dar de beber agua"
    assert lex[0].morph_gloss is not None
    assert "roots=atl, itia" in lex[0].morph_gloss
    assert len(ex) == 1
    assert ex[0].tgt_text == "okatlitih iitzkuin"
    assert ex[0].src_text == "dio de beber a su perro"


def test_parse_idiez_mhernandez_karttunen_and_matias() -> None:
    idiez_sample = (
        "AHHUECHTLI. tlat. Pitzauhcatl tlen mocahua ipan xihuitl ce yohuatzinco. "
        '"Eduardo axquinequi quicuiti borroh ica yohuatzinco pampa tlahuel oncah ahhuechtli." '
        "tlazal. ahhuech-. achi. AH2.\n"
    )
    idiez_recs = parse_idiez_tlahtolxitlauhcayotl_text(idiez_sample)
    assert len(idiez_recs) == 2
    assert all(
        r.variant == NahuatlVariant.NHE and r.orthography == Orthography.ACK for r in idiez_recs
    )

    mhern_html = (
        "<p><b>a′auiltik</b> <i>pret.</i> Jugó con agua. <i>ej</i>. "
        "Yaló a′auiltik, ayer jugó con agua.</p>"
    )
    mhern_recs = parse_mhernandez_huasteca_html(mhern_html)
    assert len(mhern_recs) == 2
    assert any(r.tier == Tier.LEXICAL_MORPH and r.src_text == "Jugó con agua" for r in mhern_recs)
    assert any(r.tier == Tier.PARALLEL_GOLD and r.tgt_text == "Yaló a′auiltik" for r in mhern_recs)

    kart_md = "CHĀN-TLI pl: -MEH home, residence / la casa (C), residencia (S). See CHĀNTIA."
    kart_recs = parse_karttunen_analytical_ocr_traces([_trace(46, kart_md)])
    assert len(kart_recs) == 2
    assert {r.src_lang for r in kart_recs} == {LanguageCode.EN, LanguageCode.ES}
    assert kart_recs[0].tgt_text == "chāntli"

    matias_md = "| TLAYACANA | Persona que guía la yunta. |\nMIHLE Milpa."
    matias_recs = parse_matias_acatlan_ngu_ocr_traces([_trace(30, matias_md)])
    assert len(matias_recs) == 2
    assert all(r.variant == NahuatlVariant.NGU for r in matias_recs)
