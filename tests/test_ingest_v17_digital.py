"""Unit tests for Tlahtolli v1.7 Wave-2 digital & speech-text parsers."""

from __future__ import annotations

import bz2
import io
import json
import tarfile
import zipfile
from pathlib import Path

from tlahtolli.ingest.v17_digital import (
    parse_americasnlp2025_extra_tsv,
    parse_americasnlp2025_st2_train_tsv,
    parse_dili_inpi_posts_json,
    parse_mdc_amith_trs_tar,
    parse_mdc_daily_expressions_tar,
    parse_mdc_lost_in_transcription_tar,
    parse_nahwiki_xml_bz2,
    parse_nawatl_com_pairs_csv,
    parse_tetela_conll_dir,
    parse_zenodo_florentine_ccby_dir,
    parse_zenodo_ids_cldf_zip,
)
from tlahtolli.schema import LanguageCode, NahuatlVariant, SpdxLicense, Tier


def _write_tar(tar_path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_parse_zenodo_florentine_ccby_dir(tmp_path: Path) -> None:
    (tmp_path / "Book 12 - The Conquest.txt").write_text(
        "fo. 1\n\n"
        "Inic matlactetl omume amoxtli itechpa tlatoa in quenin muchiuh iauiotl(1)\n"
        "ipan altepetl Mexico.\n\n"
        "Capítulo primero de la conquista de la tierra y de los españoles.\n",
        encoding="utf-8",
    )
    recs = parse_zenodo_florentine_ccby_dir(tmp_path)
    assert len(recs) == 1
    assert recs[0].license == SpdxLicense.CC_BY_4_0
    assert recs[0].variant == NahuatlVariant.NCI
    assert "(1)" not in recs[0].src_text


def test_parse_zenodo_ids_cldf_zip(tmp_path: Path) -> None:
    zp = tmp_path / "ids.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("ids/cldf/languages.csv", "ID,Name,ISO639P3code\n222,Nahuatl Zacapoaxtla,azz\n")
        zf.writestr("ids/cldf/parameters.csv", "ID,Name\n1-100,water\n")
        zf.writestr("ids/cldf/forms.csv", "ID,Language_ID,Parameter_ID,Form\n1,222,1-100,at\n")
    recs = parse_zenodo_ids_cldf_zip(zp)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.AZZ
    assert recs[0].license == SpdxLicense.CC_BY_4_0
    assert recs[0].tgt_text == "water"


def test_parse_nahwiki_xml_bz2(tmp_path: Path) -> None:
    bp = tmp_path / "nahwiki.xml.bz2"
    xml = (
        "<mediawiki><page><title>Mexihco</title><ns>0</ns><revision><text>"
        "Mexihco ce hueyi tlacatiyan ipan Ixachitlan kampa itstokej miakej tlacameh "
        "ihuan cihuameh tlen tlahtoah nahuatl."
        "</text></revision></page></mediawiki>"
    )
    with bz2.open(bp, "wt", encoding="utf-8") as fh:
        fh.write(xml)
    recs = parse_nahwiki_xml_bz2(bp)
    assert len(recs) == 1
    assert recs[0].license == SpdxLicense.CC_BY_SA_4_0


def test_parse_mdc_tarballs(tmp_path: Path) -> None:
    tp1 = tmp_path / "daily.tar.gz"
    _write_tar(
        tp1,
        {
            "d/daily.tsv": (
                "id\tchild_directed\tmixed\tazz\tspa\n"
                "1\tTRUE\tno\tAkon kineki takuas?\t¿Quién quiere comer?\n"
            ).encode()
        },
    )
    recs1 = parse_mdc_daily_expressions_tar(tp1)
    assert len(recs1) == 1
    assert recs1[0].tier == Tier.PARALLEL_GOLD
    assert recs1[0].variant == NahuatlVariant.AZZ

    tp2 = tmp_path / "lit.tar.gz"
    _write_tar(
        tp2,
        {
            "d/metadata.tsv": (
                b"\taudio_filename\tspeaker\ttranscript\tlanguage\tconvo_id\n"
                b"0\ta.mp3\t1\tamantsin inka amo nikpia tomin uelis seyok semana\tnhw\t1\n"
            )
        },
    )
    recs2 = parse_mdc_lost_in_transcription_tar(tp2)
    assert len(recs2) == 1
    assert recs2[0].variant == NahuatlVariant.NHW

    tp3 = tmp_path / "amith.tar.gz"
    trs = (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n'
        '<!DOCTYPE Trans SYSTEM "trans-14.dtd">\n'
        "<Trans><Episode><Section><Turn><Sync time='0'/>"
        "¿Neh, kwali tine:chtapowi:s tehwa:tsi:n ta:taman sese:k te:in tiki:xmati "
        "ipan inin altepetl wan nochi totlahtol?"
        "</Turn></Section></Episode></Trans>"
    ).encode("iso-8859-1")
    _write_tar(tp3, {"cur/sample.trs": trs})
    recs3 = parse_mdc_amith_trs_tar(
        tp3, variant=NahuatlVariant.NHI, source="amith_test", attribution="Amith test"
    )
    assert len(recs3) == 1
    assert "¿Neh" in recs3[0].src_text
    assert recs3[0].license == SpdxLicense.CC_BY_ND_4_0


def test_parse_tetela_americasnlp_nawatl_dili(tmp_path: Path) -> None:
    (tmp_path / "s1.conll").write_text(
        "# text = quemah nechpactia tipiyasqueh se tlanonotztl ipan altepetl\n"
        "# text[spa] = si me gusta tener una platica en el pueblo\n"
        "1\tquemah\tnhi\n2\tnechpactia\tnhi\n3\ttipiyasqueh\tnhi\n4\tse\tnhi\n\n",
        encoding="utf-8",
    )
    recs = parse_tetela_conll_dir(tmp_path)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.NHI
    assert recs[0].tgt_lang == LanguageCode.ES

    extra = tmp_path / "extra.tsv"
    extra.write_text(
        "Mexican_constitution\tConstitución Política de los Estados Unidos Mexicanos\t"
        "Tlanejneuilyotl tlen Sentikmaseualmej ipan Mexko\n",
        encoding="utf-8",
    )
    recs_ex = parse_americasnlp2025_extra_tsv(extra)
    assert len(recs_ex) == 1
    assert recs_ex[0].variant == NahuatlVariant.NHE

    st2 = tmp_path / "st2.tsv"
    st2.write_text(
        "ID\tSource\tChange\tTarget\n"
        "1\ttehuatl amo otinechnextilito\tHON:1\tyehuatl amo quinnexitilis nin tlatzotzonal\n",
        encoding="utf-8",
    )
    assert len(parse_americasnlp2025_st2_train_tsv(st2)) == 2

    ncsv = tmp_path / "pairs.csv"
    ncsv.write_text(
        'Nahuatl,Spanish\n"Motenewa mihtoa ka iw nawtlamantli mochiw nemilistli ipan tlali",'
        '"Se decía que así hubo cuatro vidas en la tierra"\n',
        encoding="utf-8",
    )
    assert len(parse_nawatl_com_pairs_csv(ncsv)) == 1

    djson = tmp_path / "dili.json"
    djson.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "content": {
                        "rendered": "<p>Inin tlatolli ipan totlalli nican tlacameh quichihuah.</p>"
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    assert len(parse_dili_inpi_posts_json(djson)) == 1
