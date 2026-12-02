"""Unit tests for Tlahtolli v1.7 deterministic parsers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tlahtolli.ingest.v17_sources import (
    parse_colonial_prose_pd_ocr_traces,
    parse_fineweb2_dir,
    parse_olmos_v_rtf_zip,
    parse_opus_moses_zip,
    parse_thouvenot_htm_dir,
    parse_trilingual_table_pd_ocr_traces,
    parse_unam_gdn_dir,
    parse_unam_temoa_dir,
    parse_wikimedia_incubator_json,
    parse_wimmer_rtf_zip,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import Domain, LanguageCode, NahuatlVariant, Orthography, SpdxLicense, Tier


def test_parse_fineweb2_dir(tmp_path: Path) -> None:
    sub = tmp_path / "data" / "nch_Latn" / "train"
    sub.mkdir(parents=True)
    tbl = pa.table(
        {
            "text": [
                "Inin tlatolli ipan totlalli nican Huasteca tlen nochi tlacameh "
                "quichihuah nochipa.\n"
                "Estimado Usuario acepte las cookies ahora.",
                "Mateo 1:1 Biblia texto religioso ipan altepetl nican tlacameh quichihuah.",
            ],
            "url": [
                "https://www.puebla.gob.mx/noticias/nahuatl-story",
                "http://www.bible.is/NCHTBL/Matt/1",
            ],
        }
    )
    pq.write_table(tbl, sub / "000_00000.parquet")
    recs = parse_fineweb2_dir(tmp_path, include_religious=False)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.NCH
    assert recs[0].tier == Tier.CPT_MONO
    assert "Estimado Usuario" not in recs[0].src_text


def test_parse_opus_moses_zip(tmp_path: Path) -> None:
    zp = tmp_path / "tw.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("translatewiki.en-nah.nah", "Cuali tonalli nochi tlacameh\n$1 {{SITENAME}}\n")
        zf.writestr("translatewiki.en-nah.en", "Good day to all people\n$1 {{SITENAME}}\n")
    recs = parse_opus_moses_zip(
        zp,
        other_lang=LanguageCode.EN,
        source="opus_translatewiki",
        license_spdx=SpdxLicense.CC_BY_SA_4_0,
        attribution="OPUS translatewiki",
    )
    assert len(recs) == 1
    assert recs[0].tier == Tier.PARALLEL_GOLD
    assert recs[0].tgt_text == "Good day to all people"


def test_parse_wikimedia_incubator_json(tmp_path: Path) -> None:
    jp = tmp_path / "inc.json"
    jp.write_text(
        json.dumps(
            [
                {
                    "variant": "nch",
                    "title": "Wp/nch/Mexko",
                    "text": (
                        "== Tlali ==\nMexko se ueyi tlali kampa itstokej miakej tlakamej "
                        "iuan siuamej tlen kamatij nauatl."
                    ),
                }
            ]
        ),
        encoding="utf-8",
    )
    recs = parse_wikimedia_incubator_json(jp)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.NCH
    assert recs[0].license == SpdxLicense.CC_BY_SA_4_0


def test_parse_colonial_prose_pd_ocr_traces(tmp_path: Path) -> None:
    p = tmp_path / "traces.jsonl"
    rec = OcrTraceRecord(
        source="test_colonial_pd",
        source_pdf="test.pdf",
        page_number=12,
        dpi=130,
        image_relpath="pages/p12.jpg",
        image_sha256="2" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "| Nahuatl | Español |\n"
            "| --- | --- |\n"
            "| In yehuatl totecuio quimochihuili in ilhuicatl | Nuestro señor hizo el cielo |\n\n"
            "Auh in ihcuac oacic in tonalli niman oquimonochili in itlahtocauh "
            "ipan altepetl Tenochtitlan.\n"
        ),
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Test Colonial PD",
    )
    p.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    out = parse_colonial_prose_pd_ocr_traces(
        p, source="test_colonial_pd", attribution="Test Colonial PD"
    )
    assert len(out) == 2
    assert sum(1 for r in out if r.tier == Tier.PARALLEL_GOLD) == 1
    assert sum(1 for r in out if r.tier == Tier.CPT_MONO) == 1
    assert all(r.license == SpdxLicense.PUBLIC_DOMAIN for r in out)


def test_parse_wimmer_rtf_zip(tmp_path: Path) -> None:
    zp = tmp_path / "wimmer.zip"
    rtf = (
        r"{\rtf1\ansi\ansicpg1252 "
        r".YOLLOHTONEHUA :\par "
        r"yoll\'f4hton\'eahua :\par "
        r"*~ v.t., affliger, tourmenter quelqu'un. Sah6.\par "
        r"*~ toponyme\par "
        r"Esp., afligir, atormentar a alguien.\par "
        r"\'abIn yehuatl totecuio quimochihuili in ilhuicatl\'bb, "
        r"Notre seigneur fit le ciel et la terre.\par }"
    )
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("y.rtf", rtf.encode("ascii"))
    recs = parse_wimmer_rtf_zip(zp)
    assert len(recs) == 3
    fr_lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH and r.tgt_lang == LanguageCode.FR]
    es_lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH and r.tgt_lang == LanguageCode.ES]
    par = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(fr_lex) == 1
    assert fr_lex[0].src_text == "yollōhtonēhua"
    assert fr_lex[0].orthography == Orthography.ACK
    assert "*~" not in (fr_lex[0].tgt_text or "")
    assert len(es_lex) == 1
    assert len(par) == 1
    assert par[0].tgt_lang == LanguageCode.FR


def test_parse_olmos_v_rtf_zip(tmp_path: Path) -> None:
    zp = tmp_path / "olmos.zip"
    rtf = r"{\rtf1\ansi tlahuizcalehua\par \par amanezer\par tlahuizcalehua\par 279r\par }"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("Olmos_V.rtf", rtf.encode("ascii"))
    recs = parse_olmos_v_rtf_zip(zp)
    assert len(recs) == 1
    assert recs[0].src_text == "tlahuizcalehua"
    assert recs[0].tgt_text == "amanezer"


def test_parse_thouvenot_htm_dir(tmp_path: Path) -> None:
    hp = tmp_path / "sample-txt.htm"
    hp.write_text(
        "<html><body><p>Auh in ihcuac oacic in tonalli niman oquimonochili in itlahtocauh "
        'ipan altepetl Tenochtitlan xe "Tenochtitlan".</p>'
        "<p>Ceci est une introduction en français seulement.</p></body></html>",
        encoding="utf-8",
    )
    recs = parse_thouvenot_htm_dir(tmp_path)
    assert len(recs) == 1
    assert "xe " not in recs[0].src_text
    assert recs[0].variant == NahuatlVariant.NCI


def test_parse_unam_gdn_dir(tmp_path: Path) -> None:
    jp = tmp_path / "sample.jsonl"
    rows = [
        {
            "dict": "Tzinacapan",
            "paleografia": "tekayat",
            "grafiaNormalizada": "tecayatl",
            "traduccion": "Flor de muerto",
        },
        {
            "dict": "Mecayapan",
            "paleografia": "kalli",
            "grafiaNormalizada": "calli",
            "traduccion": "Casa",
        },
        {
            "dict": "CF_INDEX",
            "paleografia": "xochitl",
            "grafiaNormalizada": "xochitl",
            "traduccion": "fleur de la terre et du ciel",
        },
    ]
    jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    recs = parse_unam_gdn_dir(tmp_path)
    assert len(recs) == 3
    by_var = {r.variant: r for r in recs}
    assert by_var[NahuatlVariant.AZZ].src_text == "tekayat"
    assert by_var[NahuatlVariant.NHX].src_text == "kalli"
    assert by_var[NahuatlVariant.NCI].tgt_lang == LanguageCode.FR


def test_parse_unam_temoa_dir(tmp_path: Path) -> None:
    words = [
        "Auh",
        "in",
        "ihcuac",
        "oacic",
        "in",
        "tonalli",
        "niman",
        "oquimonochili",
        "in",
        "itlahtocauh",
        "ipan",
        "altepetl",
        "Tenochtitlan",
        "ihuan",
        "Colhuacan",
    ]
    spans = "".join(f"<span>{w}<span class='d'></span></span>" for w in words)
    (tmp_path / "anales_sample.html").write_text(f"<html>{spans}</html>", encoding="utf-8")
    (tmp_path / "anales_traduccion.html").write_text(f"<html>{spans}</html>", encoding="utf-8")
    (tmp_path / "catecismo_sample.html").write_text(f"<html>{spans}</html>", encoding="utf-8")
    recs = parse_unam_temoa_dir(tmp_path)
    # Translation file skipped; duplicate text deduped across works
    assert len(recs) == 1
    assert recs[0].domain == Domain.HISTORICAL
    assert recs[0].variant == NahuatlVariant.NCI


def test_parse_trilingual_table_pd_ocr_traces(tmp_path: Path) -> None:
    p = tmp_path / "tri.jsonl"
    rec = OcrTraceRecord(
        source="arenas_1862_test",
        source_pdf="arenas.pdf",
        page_number=25,
        dpi=130,
        image_relpath="pages/p25.jpg",
        image_sha256="3" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "| Français | Español | Mexicain |\n|---|---|---|\n| Arbre. | Arbol. | Quahuitl. |\n"
        ),
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Arenas 1862 PD",
    )
    p.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    out = parse_trilingual_table_pd_ocr_traces(
        p, source="arenas_1862_test", attribution="Arenas 1862 PD"
    )
    assert len(out) == 2
    assert {r.tgt_lang for r in out} == {LanguageCode.ES, LanguageCode.FR}
    assert all(r.src_text == "Quahuitl." for r in out)
