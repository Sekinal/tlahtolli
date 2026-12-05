"""Unit tests for v2.0 scholarly bilingual VLM OCR book aligners."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.v20_books import (
    parse_bierhorst_cantares_traces,
    parse_dibble_anderson_florentine_traces,
    parse_sell_burkhart_nahuatl_theater_traces,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import (
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)


def _mk_trace(page: int, text: str, src: str) -> str:
    return OcrTraceRecord(
        source_pdf="book.pdf",
        page_number=page,
        image_relpath=f"images/p{page}.jpg",
        image_sha256="b" * 64,
        teacher_model="gpt-6.2-sol",
        prompt_version="nahuatl_ocr_v1",
        dpi=130,
        raw_markdown=text,
        source=src,
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.UNKNOWN,
        attribution="Test",
    ).model_dump_json()


def test_parse_dibble_anderson_florentine_traces(tmp_path: Path) -> None:
    p = tmp_path / "flor.jsonl"
    p.write_text(
        _mk_trace(
            12,
            (
                "**Twelfth Chapter**, which telleth of the Goddess of Vice (Tlaçolteutl). "
                "It was said that she ruled and was mistress of luxury and debauchery.\n\n"
                "---\n\n"
                "**Jnic matlactli vmome capitulo:** ytechpa tlatoa yn tlaçolteutl. "
                "In tlaçulteutl yoan itoca ixcujna yoan itoca tlaelquanj "
                "ipampa yiaxca ytlatquj.\n\n"
                "57. See Sahagún: Florentine Codex, Lib. VI.\n"
            ),
            "flor_b01",
        )
        + "\n",
        encoding="utf-8",
    )
    recs = parse_dibble_anderson_florentine_traces(p, book_tag="b01")
    assert len(recs) == 1
    assert recs[0].tier == Tier.PARALLEL_GOLD
    assert recs[0].tgt_lang == LanguageCode.EN
    assert recs[0].domain == Domain.HISTORICAL
    assert "tlaçolteutl" in recs[0].src_text
    assert recs[0].tgt_text is not None
    assert "Goddess of Vice" in recs[0].tgt_text
    assert "See Sahagún" not in recs[0].src_text


def test_parse_sell_burkhart_nahuatl_theater_traces(tmp_path: Path) -> None:
    p = tmp_path / "theater.jsonl"
    p.write_text(
        "\n".join(
            [
                _mk_trace(
                    181,
                    (
                        "152—DEATH AND LIFE IN COLONIAL NAHUA MEXICO\n\n"
                        "<u>Agar</u> = Yn axcan in no cuel oc cecppa<sup>17</sup> tecohuanotza "
                        "in huey tlatohuani in ipampa in ipiltzin in çenca quitlaçotla.\n\n"
                        "<u>iSmael</u> = Yn titonatiuh in çenca huecapan in tica "
                        "ma xitechhualtotonili yca in çenca huey in motlanex tlalticpac.\n"
                    ),
                    "theater_v1",
                ),
                _mk_trace(
                    182,
                    (
                        "THE SACRIFICE OF ISAAC—153\n\n"
                        "HAGAR: Today the great ruler Abraham has yet again invited people "
                        "because of the great esteem he has for his beloved child.\n\n"
                        "ISHMAEL: You, sun, who are very high up, warm us with your great "
                        "radiance everywhere in the world on this earth.\n"
                    ),
                    "theater_v1",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    recs = parse_sell_burkhart_nahuatl_theater_traces(p, vol_tag="v1")
    assert len(recs) == 2
    assert all(r.tier == Tier.PARALLEL_GOLD for r in recs)
    assert all(r.tgt_lang == LanguageCode.EN for r in recs)
    assert "çenca quitlaçotla" in recs[0].src_text
    assert "<sup>" not in recs[0].src_text


def test_parse_bierhorst_cantares_traces(tmp_path: Path) -> None:
    p = tmp_path / "bierhorst.jsonl"
    p.write_text(
        "\n".join(
            [
                _mk_trace(
                    147,
                    (
                        "THE TEXT IN NAHUATL AND ENGLISH\n\n"
                        "2\u2003Ninoyolnonotza, campa nicuiz yectli auiacaxochitl? "
                        "ac nictlatlaniz? manoço yehuatl nictlatlani quetzalhuitzitziltzin.\n\n"
                        "4\u2003Xochicalco mihualcalaquia in nicuicani oncan ycac "
                        "in chalchiuhhuehuetl oncan chialon ipalnemohuani in teteuctin.\n"
                    ),
                    "bierhorst",
                ),
                _mk_trace(
                    148,
                    (
                        "*Song 1, Folios 1–1v*\n\n"
                        "2\u2003I wonder where I can get some good sweet flowers. "
                        "Let me ask the quetzal hummingbird.\u20031\n\n"
                        "4\u2003I am a singer and I enter the flower house where the jade drum "
                        "stands where Life Giver and the lords are awaited.\u20032\n"
                    ),
                    "bierhorst",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    recs = parse_bierhorst_cantares_traces([p])
    assert len(recs) == 2
    assert all(r.tier == Tier.PARALLEL_GOLD for r in recs)
    assert all(r.license == SpdxLicense.UNKNOWN for r in recs)
    assert "Ninoyolnonotza" in recs[0].src_text
