"""Tests for UNAM IIH open-access books & SIL Wolgemuth Mecayapan ingestors."""

from __future__ import annotations

from tlahtolli.ingest.unam_sil import (
    extract_numbered_blocks,
    parse_thouvenot_text,
    parse_wolgemuth_mecayapan_text,
)
from tlahtolli.schema import (
    LanguageCode,
    NahuatlVariant,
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
