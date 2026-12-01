"""Unit tests for the CLDF Lexibank wordlist ingestor."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.cldf import ingest_cldf_wordlist
from tlahtolli.schema import LanguageCode, NahuatlVariant, ReleaseProfile, SpdxLicense, Tier


def test_ingest_cldf_wordlist_maps_iso_and_skips_proto_forms(tmp_path: Path) -> None:
    (tmp_path / "languages.csv").write_text(
        "ID,Name,ISO639P3code\n"
        "ProtoAztecan,Proto-Aztecan,\n"
        "ClassicalNahuatl,Classical Nahuatl,nci\n"
        "NorthPueblaNahuatl,North Puebla Nahuatl,ncj\n",
        encoding="utf-8",
    )
    (tmp_path / "parameters.csv").write_text(
        "ID,Name\n1-water,water\n2-fire,fire\n",
        encoding="utf-8",
    )
    (tmp_path / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Value,Form,Segments\n"
        "f1,ProtoAztecan,1-water,*a:tl,*a:tl,aː t l\n"
        "f2,ClassicalNahuatl,1-water,atl,atl,a t l\n"
        "f3,NorthPueblaNahuatl,2-fire,tlitl,tlitl,t l i t l\n",
        encoding="utf-8",
    )

    recs = ingest_cldf_wordlist(
        tmp_path,
        source="lexibank_davletshin",
        attribution="Davletshin (2012) via Lexibank (CC-BY-4.0)",
    )
    assert len(recs) == 2
    assert recs[0].variant == NahuatlVariant.NCI
    assert recs[0].src_lang == LanguageCode.EN
    assert recs[0].tgt_text == "atl"
    assert recs[0].tier == Tier.LEXICAL_MORPH
    assert recs[0].license == SpdxLicense.CC_BY_4_0
    assert recs[0].allowed_in(ReleaseProfile.APACHE2) is True
    assert recs[1].variant == NahuatlVariant.NCJ
    assert recs[1].morph_gloss == "variety=North Puebla Nahuatl | segments=t l i t l"
