"""Unit tests for Tlahtolli v1.6 deterministic parsers."""

from __future__ import annotations

import bz2
import json
import zipfile
from pathlib import Path

from tlahtolli.ingest.v16_sources import (
    parse_aulex_zip,
    parse_cldf_wordlist,
    parse_condip_dir,
    parse_conllu_parallel,
    parse_enl_oregon_dir,
    parse_kaikki_wiktionary_jsonl,
    parse_nahwiktionary_xml_bz2,
    parse_ond_oregon_jsonl,
    parse_pd_bilingual_ocr_traces,
    parse_rincon_1595_vocab_ocr_traces,
    parse_tlaxcalteca_csv,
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


def test_parse_enl_oregon_dir(tmp_path: Path) -> None:
    html = """
    <html><body><table>
      <tr>
        <th></th><th>Analytic Transcription</th>
        <th>English Translation</th><th>Spanish Translation</th>
      </tr>
      <tr>
        <td>f.1r</td>
        <td>Axcan tonalli febrero yn xihuitl omochihua ynin memoria yn imixpan alcaldes.</td>
        <td>Today on the day of February in the year this testament was made before the judges.</td>
        <td>Hoy día de febrero en el año se hizo esta memoria ante los alcaldes.</td>
      </tr>
    </table></body></html>
    """
    (tmp_path / "bc08.html").write_text(html, encoding="utf-8")
    recs = parse_enl_oregon_dir(tmp_path)
    assert len(recs) == 2
    assert {r.tgt_lang for r in recs} == {LanguageCode.EN, LanguageCode.ES}
    assert all(r.tier == Tier.PARALLEL_GOLD for r in recs)
    assert all(r.license == SpdxLicense.UNKNOWN for r in recs)


def test_parse_ond_oregon_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "entries.jsonl"
    rows = [
        {
            "node": "/content/calli",
            "headword": "calli.",
            "translation_en": (
                "house, hut, building James Lockhart, Nahuatl as Written "
                "(Stanford: Stanford University Press, 2001), 210."
            ),
        },
        {"node": "/content/dup", "headword": "calli", "translation_en": "house, hut, building"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    recs = parse_ond_oregon_jsonl(p)
    assert len(recs) == 1
    assert recs[0].src_text == "calli"
    assert recs[0].tgt_text == "house, hut, building"
    assert recs[0].tier == Tier.LEXICAL_MORPH


def test_parse_condip_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "site" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "dictionary.json").write_text(
        json.dumps(
            {
                "words": [
                    [1, "-ä+£", "-ätl", "atl", "A", "water", "agua", "", 0, 0, 0, 0, ""],
                ]
            }
        ),
        encoding="utf-8",
    )
    (data_dir / "texts.json").write_text(
        json.dumps(
            {
                "sources": [[1, "BANC", "Bancroft Dialogues", ""]],
                "sentences": [
                    [1, 1, 5, 1, "", "", "$BOOK=BANC", "$BOOK=BANC", "$BOOK=BANC"],
                    [
                        2,
                        1,
                        5,
                        2,
                        "",
                        "",
                        "-ö",
                        "O* ticmìïyöhuiltì#4 tläcatle cihuäpille.",
                        "You are exhausted, oh noble lady.",
                    ],
                ],
            }
        ),
        encoding="utf-8",
    )
    recs = parse_condip_dir(tmp_path)
    assert len(recs) == 3
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    par = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(lex) == 2
    assert lex[0].src_text == "ātl"
    assert lex[0].orthography == Orthography.ACK
    assert len(par) == 1
    assert "#4" not in par[0].src_text
    assert "*" not in par[0].src_text
    assert "tlācatle" in par[0].src_text


def test_parse_conllu_parallel(tmp_path: Path) -> None:
    conllu = tmp_path / "sample.conllu"
    conllu.write_text(
        "# sent_id = 1\n"
        "# text = ¡Xipeua xitiquiti!\n"
        "# text[spa] = ¡Empieza a trabajar!\n"
        "# text[eng] = Start working!\n"
        "1\tXipeua\t_\tVERB\n\n",
        encoding="utf-8",
    )
    recs = parse_conllu_parallel(
        conllu,
        source="ud_test",
        variant=NahuatlVariant.NHI,
        license_spdx=SpdxLicense.CC_BY_SA_4_0,
        attribution="UD test",
    )
    assert len(recs) == 2
    assert {r.tgt_lang for r in recs} == {LanguageCode.ES, LanguageCode.EN}
    assert all(r.variant == NahuatlVariant.NHI for r in recs)


def test_parse_kaikki_wiktionary_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "nci.jsonl"
    entry = {
        "word": "ātl",
        "pos": "noun",
        "senses": [
            {"glosses": ["alternative spelling of atl"]},
            {
                "glosses": ["water"],
                "examples": [
                    {
                        "text": "In atl ca cualtzin ipan altepetl.",
                        "english": "The water is beautiful in the town.",
                    }
                ],
            },
        ],
    }
    p.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    recs = parse_kaikki_wiktionary_jsonl(
        p, variant=NahuatlVariant.NCI, source="kaikki_nci", attribution="Wiktionary"
    )
    assert len(recs) == 2
    assert recs[0].tier == Tier.LEXICAL_MORPH
    assert recs[0].tgt_text == "water"
    assert recs[1].tier == Tier.PARALLEL_GOLD
    assert all(r.license == SpdxLicense.CC_BY_SA_3_0 for r in recs)


def test_parse_nahwiktionary_xml_bz2(tmp_path: Path) -> None:
    xml_text = (
        "<mediawiki>"
        "<page><title>bird</title><ns>0</ns>"
        "<revision><text>{{-en-}}\n{{-noun-en-}}\n;1: [[tototl]]</text></revision></page>"
        "<page><title>oztohuah</title><ns>0</ns>"
        "<revision><text>{{-nci-}}\n"
        "* [1] [[cuauhtlah]] [[yolcatl]] in ca [[itzcuintli]] auh in [[cuitlapilli]] hueyac"
        "</text></revision></page>"
        "</mediawiki>"
    )
    p = tmp_path / "nahwikt.xml.bz2"
    p.write_bytes(bz2.compress(xml_text.encode("utf-8")))
    recs = parse_nahwiktionary_xml_bz2(p)
    assert len(recs) == 2
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    mono = [r for r in recs if r.tier == Tier.CPT_MONO]
    assert len(lex) == 1
    assert lex[0].src_text == "tototl"
    assert lex[0].tgt_text == "bird"
    assert len(mono) == 1
    assert mono[0].variant == NahuatlVariant.NCI


def test_parse_cldf_wordlist(tmp_path: Path) -> None:
    (tmp_path / "parameters.csv").write_text("ID,Name\n1,world\n2,water\n", encoding="utf-8")
    (tmp_path / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Form\nf1,222,1,taltikpak\nf2,999,2,ignored\n",
        encoding="utf-8",
    )
    recs = parse_cldf_wordlist(
        tmp_path,
        source="ids_azz",
        license_spdx=SpdxLicense.CC_BY_4_0,
        attribution="IDS",
        lang_map={"222": NahuatlVariant.AZZ},
    )
    assert len(recs) == 1
    assert recs[0].src_text == "taltikpak"
    assert recs[0].tgt_text == "world"
    assert recs[0].license == SpdxLicense.CC_BY_4_0


def test_parse_tlaxcalteca_csv_and_aulex_zip(tmp_path: Path) -> None:
    csv_p = tmp_path / "tlax.csv"
    csv_p.write_bytes(
        "Español,Náhuatl\nvoy,nioj\n¿cómo estás hoy?,¿quen timotzinoa axcan?\n".encode("latin-1")
    )
    recs = parse_tlaxcalteca_csv(csv_p)
    assert len(recs) == 2
    assert recs[0].tier == Tier.LEXICAL_MORPH
    assert recs[1].tier == Tier.PARALLEL_GOLD
    assert recs[0].variant == NahuatlVariant.NHN

    z_p = tmp_path / "aulex.zip"
    with zipfile.ZipFile(z_p, "w") as zf:
        zf.writestr(
            "nah-es.htm",
            "<p><span class=dict>¿kampa ka in itskuintin?:</span>"
            "<span class=text> ¿dónde están los perros?</span></p>",
        )
    aulex_recs = parse_aulex_zip(z_p)
    assert len(aulex_recs) == 1
    assert aulex_recs[0].tier == Tier.PARALLEL_SILVER


def test_parse_pd_bilingual_ocr_traces(tmp_path: Path) -> None:
    p = tmp_path / "traces.jsonl"
    rec = OcrTraceRecord(
        source="test_pd",
        source_pdf="test.pdf",
        page_number=10,
        dpi=130,
        image_relpath="pages/p10.jpg",
        image_sha256="0" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown=(
            "Acatl. — Caña o carrizo que crece junto al agua.\n"
            "Calli = Casa o habitación humana.\n\n"
            "In yehuatl totecuio quimochihuili in ilhuicatl ihuan in tlalticpactli nican totepan.\n"
        ),
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Test PD",
    )
    p.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    out = parse_pd_bilingual_ocr_traces(
        p, source="test_pd", attribution="Test PD", domain=Domain.DICTIONARY
    )
    assert len(out) == 3
    assert sum(1 for r in out if r.tier == Tier.LEXICAL_MORPH) == 2
    assert sum(1 for r in out if r.tier == Tier.CPT_MONO) == 1
    assert all(r.license == SpdxLicense.PUBLIC_DOMAIN for r in out)


def test_parse_rincon_1595_vocab_ocr_traces(tmp_path: Path) -> None:
    p = tmp_path / "rincon.jsonl"
    rec = OcrTraceRecord(
        source="rincon_1595_arte_mexicana_pd",
        source_pdf="rincon.pdf",
        page_number=189,
        dpi=130,
        image_relpath="pages/p189.jpg",
        image_sha256="1" * 64,
        teacher_model="gpt-6.2-sol",
        raw_markdown="mictia,nic.matar.\nmiquiztli.muerte.\n¶Nacatl.carne.\n",
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Rincón 1595",
    )
    p.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    out = parse_rincon_1595_vocab_ocr_traces(p)
    assert len(out) == 3
    assert out[0].src_text == "mictia"
    assert out[0].tgt_text == "matar"
    assert out[2].src_text == "Nacatl"
    assert out[2].tgt_text == "carne"
