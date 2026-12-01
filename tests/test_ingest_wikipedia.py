"""Unit tests for the Nahuatl Wikipedia (`nahwiki`, CC-BY-SA-4.0) XML dump ingestor."""

from __future__ import annotations

import bz2
from pathlib import Path

from tlahtolli.ingest.wikipedia import clean_wikitext, ingest_nahwiki_dump, is_clean_nahuatl_article
from tlahtolli.schema import LanguageCode, ReleaseProfile, SpdxLicense, Tier


def test_clean_wikitext_strips_templates_refs_and_links() -> None:
    raw = (
        "{{Infobox|name=Cuauhtemoc}}\n"
        "'''Cuauhtemoc''' (1496–1525) ocatca in tlatocatzin itech "
        "[[Tenochtitlan|Altepetl Tenochtitlan]]"
        "<ref>Fuente histórica</ref>.\n\n"
        "Yehuatl oquimanahuic in altepetl ihuan oquinmachtic in macehualtin ica chicahualiztli "
        "ihuan tlamatiliztli ipan inin hueyi tlahtocayotl.\n"
        "[[Category:Tlahtoqueh]]"
    )
    cleaned = clean_wikitext(raw)
    assert "Infobox" not in cleaned
    assert "Fuente histórica" not in cleaned
    assert "Category:" not in cleaned
    assert "Altepetl Tenochtitlan" in cleaned
    assert is_clean_nahuatl_article(cleaned) is True


def test_is_clean_nahuatl_article_rejects_spanish_and_geo_stubs() -> None:
    spanish_copy = (
        "Este es un artículo de prueba sobre la historia de México que fue copiado directamente "
        "en español para probar el filtro de idioma con muchas palabras comunes del español "
        "como pero, para, donde, cuando, sobre, entre, desde y también durante el periodo."
    )
    geo_stub = (
        "San Juan ce altepetl ipan Puebla, Mexico. Quipiya 200 chanehqueh ihuan "
        "catca ipan inin municipio itech Mexico. Altepetl tlen tlalli."
    )
    assert is_clean_nahuatl_article(spanish_copy) is False
    assert is_clean_nahuatl_article(geo_stub) is False


def test_ingest_nahwiki_dump_streams_and_tags_cc_by_sa(tmp_path: Path) -> None:
    xml_body = (
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.10/">\n'
        "  <page>\n"
        "    <title>Cuauhtemoc</title>\n"
        "    <ns>0</ns>\n"
        "    <revision>\n"
        "      <text>'''Cuauhtemoc''' ocatca in tlatocatzin itech [[Tenochtitlan]]. "
        "Yehuatl oquimanahuic in altepetl ihuan oquinmachtic in macehualtin ica "
        "chicahualiztli ihuan tlamatiliztli ipan inin hueyi tlahtocayotl Mexihco.\n\n"
        "Ipan caxtolli ihuan ce macuilpohualli xihuitl omochiuh inin hueyi yaoyotl "
        "ihuan nochi in macehualtin oquiyolchicauhqueh inin altepetl.</text>\n"
        "    </revision>\n"
        "  </page>\n"
        "  <page>\n"
        "    <title>Talk:Cuauhtemoc</title>\n"
        "    <ns>1</ns>\n"
        "    <revision><text>Non-mainspace page should be ignored.</text></revision>\n"
        "  </page>\n"
        "</mediawiki>"
    )
    bz2_path = tmp_path / "nahwiki.xml.bz2"
    bz2_path.write_bytes(bz2.compress(xml_body.encode("utf-8")))

    recs = ingest_nahwiki_dump(bz2_path)
    assert len(recs) == 1
    rec = recs[0]
    assert rec.tier == Tier.CPT_MONO
    assert rec.src_lang == LanguageCode.NAH
    assert rec.license == SpdxLicense.CC_BY_SA_4_0
    assert rec.allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is True
    assert rec.allowed_in(ReleaseProfile.APACHE2) is False
    assert rec.doc_group == "nahwiki:cuauhtemoc"


def test_ingest_incubator_nah_jsonl_tags_variant(tmp_path: Path) -> None:
    import json

    from tlahtolli.ingest.wikipedia import ingest_incubator_nah_jsonl
    from tlahtolli.schema import NahuatlVariant

    p = tmp_path / "inc.jsonl"
    p.write_text(
        json.dumps(
            {
                "prefix": "Wp/nch",
                "title": "Wp/nch/Mexko",
                "wikitext": (
                    "'''Mexko''' se tlali kampa itstokej miyak maseualmej tlen "
                    "tlahtoaj maseualtlajtoli ipan nochi inin hueyi tlaltipaktli "
                    "uan kichiuaj miyak tekitl ipan inin altepetl uan inin kalijtik."
                ),
            }
        ),
        encoding="utf-8",
    )
    recs = ingest_incubator_nah_jsonl(p)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.NCH
    assert recs[0].license == SpdxLicense.CC_BY_SA_4_0
