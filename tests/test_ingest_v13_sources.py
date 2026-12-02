"""Unit tests for Tlahtolli v1.3 multi-tier ingestors."""

from __future__ import annotations

import json
from pathlib import Path

from tlahtolli.ingest.v13_sources import (
    extract_inali_article_paragraphs,
    ingest_chikhapo_mit_dir,
    ingest_common_voice_nlv_jsonl,
    ingest_condip_json,
    ingest_globalnli_apache2,
    ingest_lanceraleigh_idiez_html,
    ingest_lexibank_nahuan_cldf,
    ingest_multiblimp_cc_by,
    ingest_omnilingual_asr_nhn_jsonl,
    ingest_pontoon_mpl2_dir,
)
from tlahtolli.schema import LanguageCode, NahuatlVariant, ReleaseProfile, SpdxLicense, Tier


def test_extract_inali_article_paragraphs_strips_ui_noise() -> None:
    html_doc = """
    <html><body>
      <p>menu minus plus main-symbol-down facebook twitter</p>
      <p>El náhuatl de la Huasteca Potosina es una variante del náhuatl...</p>
      <p>Sentipaj tlaijtoli. Pan mexkotlali nochi maseualmej kipiasej tepanitali.</p>
      <p>Nochi tekitinimej kipiaj kichiwasen tenextilisen uan manauili.</p>
    </body></html>
    """
    paras = extract_inali_article_paragraphs(html_doc)
    assert len(paras) == 2
    assert paras[0].startswith("Sentipaj tlaijtoli")


def test_open_apache2_v13_ingestors_respect_licenses(tmp_path: Path) -> None:
    # Common Voice 26 nlv (CC0)
    cv = tmp_path / "cv.jsonl"
    cv.write_text(
        json.dumps({"sentence": "Ompa okatka se tlakatl omokokouaya.", "client_id": "abc"}) + "\n",
        encoding="utf-8",
    )
    cv_recs = ingest_common_voice_nlv_jsonl(cv)
    assert len(cv_recs) == 1
    assert cv_recs[0].variant == NahuatlVariant.NLV
    assert cv_recs[0].allowed_in(ReleaseProfile.APACHE2)

    # Omnilingual ASR nhn (CC-BY-4.0)
    omni = tmp_path / "omni.jsonl"
    omni.write_text(
        json.dumps({"raw_text": "Cualli tonalli nocniuhtzin.", "speaker_id": "spk1"}) + "\n",
        encoding="utf-8",
    )
    omni_recs = ingest_omnilingual_asr_nhn_jsonl(omni)
    assert len(omni_recs) == 1
    assert omni_recs[0].variant == NahuatlVariant.NHN
    assert omni_recs[0].allowed_in(ReleaseProfile.APACHE2)

    # ChiKhaPo MIT
    ck_dir = tmp_path / "ck"
    ck_dir.mkdir()
    (ck_dir / "nhe-eng.jsonl").write_text(
        json.dumps({"source_word": "xochitl", "target_translations": ["flower", "blossom"]}) + "\n",
        encoding="utf-8",
    )
    ck_recs = ingest_chikhapo_mit_dir(ck_dir)
    assert len(ck_recs) == 1
    assert ck_recs[0].src_text == "flower; blossom"
    assert ck_recs[0].tgt_text == "xochitl"
    assert ck_recs[0].license == SpdxLicense.MIT

    # MultiBLiMP (must keep `sen`, NEVER `wrong_sen`)
    mb_dir = tmp_path / "mb"
    mb_dir.mkdir()
    (mb_dir / "azz.tsv").write_text(
        "sen\twrong_sen\n"
        "In tepos teyin monotsa horno kitekitiltiya se tauil.\tIn tepos BAD WRONG.\n",
        encoding="utf-8",
    )
    mb_recs = ingest_multiblimp_cc_by(mb_dir)
    assert len(mb_recs) == 1
    assert "BAD WRONG" not in mb_recs[0].src_text

    # GlobalNLI Apache-2.0
    gn_dir = tmp_path / "gn"
    gn_dir.mkdir()
    (gn_dir / "test.csv").write_text(
        "premise,hypothesis,label\nCualtitoc na axnimoihliaya ino,Ayoc nicamohuihtoc,2\n",
        encoding="utf-8",
    )
    gn_recs = ingest_globalnli_apache2(gn_dir)
    assert len(gn_recs) == 2
    assert gn_recs[0].license == SpdxLicense.APACHE_2_0


def test_lexibank_nahuan_cldf_excludes_non_nahuan_utoaztecan(tmp_path: Path) -> None:
    (tmp_path / "languages.csv").write_text(
        "ID,Name,ISO639P3code\nCOM,Comanche,com\nNCI,Classical Nahuatl,nci\n",
        encoding="utf-8",
    )
    (tmp_path / "parameters.csv").write_text("ID,Name\n1,water\n", encoding="utf-8")
    (tmp_path / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Form\nf1,COM,1,paa\nf2,NCI,1,atl\n",
        encoding="utf-8",
    )
    recs = ingest_lexibank_nahuan_cldf(
        tmp_path,
        source="lexibank_asjp_nah",
        attribution="ASJP",
        license_spdx=SpdxLicense.CC_BY_4_0,
    )
    assert len(recs) == 1
    assert recs[0].tgt_text == "atl"
    assert recs[0].variant == NahuatlVariant.NCI


def test_pontoon_condip_and_lanceraleigh_parsers(tmp_path: Path) -> None:
    p_dir = tmp_path / "pontoon"
    p_dir.mkdir()
    (p_dir / "en-nhe.tsv").write_text(
        "source_string\ttarget_string\n<b>Save changes</b>\t<b>Xikajokui tlen tikpatlak</b>\n",
        encoding="utf-8",
    )
    p_recs = ingest_pontoon_mpl2_dir(p_dir)
    assert len(p_recs) == 1
    assert p_recs[0].src_text == "Save changes"
    assert p_recs[0].license == SpdxLicense.MPL_2_0
    assert p_recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE)
    assert not p_recs[0].allowed_in(ReleaseProfile.APACHE2)

    c_dir = tmp_path / "condip"
    c_dir.mkdir()
    (c_dir / "dictionary.json").write_text(
        json.dumps(
            {
                "wordFields": ["id", "tra", "nor", "ort", "sea", "eng", "spa", "com", "gra"],
                "words": [[1, "a:tl", "atl", "atl", "A", "water", "agua", "", "s"]],
                "rootFields": [],
                "roots": [],
            }
        ),
        encoding="utf-8",
    )
    (c_dir / "texts.json").write_text(
        json.dumps(
            {
                "sentenceFields": ["id", "bid", "fol", "sno", "fot", "fof", "tra", "pal", "eng"],
                "sentences": [
                    [
                        1,
                        2,
                        0,
                        1,
                        "",
                        "",
                        "in atl",
                        "In atl cenca cualli.",
                        "The water is very good.",
                    ]
                ],
            }
        ),
        encoding="utf-8",
    )
    c_recs = ingest_condip_json(c_dir)
    assert any(r.src_lang == LanguageCode.ES and r.tgt_text == "atl" for r in c_recs)
    assert any(r.tier == Tier.PARALLEL_SILVER and "water" in r.src_text for r in c_recs)

    lr = tmp_path / "lr.html"
    lr.write_text(
        "<script>const DICTIONARY = "
        + json.dumps(
            [
                {
                    "nahuatl": "xochitl",
                    "spanish": "flor",
                    "english": "flower",
                    "part_of_speech": "tlat",
                }
            ]
        )
        + ";</script>",
        encoding="utf-8",
    )
    lr_recs = ingest_lanceraleigh_idiez_html(lr)
    assert len(lr_recs) == 2
    assert lr_recs[0].variant == NahuatlVariant.NHE
    assert not lr_recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE)
