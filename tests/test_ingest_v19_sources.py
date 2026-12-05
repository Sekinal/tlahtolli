"""Unit tests for Tlahtolli v1.9 massive web, NawaCoLex (ppl), and CONALITEG 2026 parsers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from tlahtolli.ingest.v19_sources import (
    parse_conaliteg_txt_json_dir,
    parse_madlad400_dir,
    parse_nawacolex_json,
)
from tlahtolli.schema import Domain, LanguageCode, NahuatlVariant, Tier


def test_parse_madlad400_dir(tmp_path: Path) -> None:
    p = tmp_path / "ngu_clean_0000.jsonl.gz"
    rows = [
        {
            "text": (
                "Inin tlatolli ipan totlalli nican Guerrero tlen nochi tlacameh quichihuah.\n"
                "XIKTLAJTOLTI IKA afrikáans albanés alemán"
            )
        },
        {
            "text": (
                "Jesucristo iwan Toteco Biblia ipan altepetl nican tlacameh quichihuah "
                "nochipa tlen cualli."
            )
        },
    ]
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    recs = parse_madlad400_dir(tmp_path, include_religious=True)
    assert len(recs) == 2
    assert {r.domain for r in recs} == {Domain.NEWS, Domain.RELIGIOUS}
    assert all(r.variant == NahuatlVariant.NGU for r in recs)
    nonrel = parse_madlad400_dir(tmp_path, include_religious=False)
    assert len(nonrel) == 1
    assert nonrel[0].domain == Domain.NEWS


def test_parse_nawacolex_json(tmp_path: Path) -> None:
    jp = tmp_path / "raw_lexicon.json"
    jp.write_text(
        json.dumps(
            {
                "sources": [{"id": "king_lbn_2011", "name": "King, Alan R. (2011)"}],
                "lexicons": [
                    {
                        "source_id": "king_lbn_2011",
                        "records": [
                            {
                                "headword": "at",
                                "fields": {
                                    "lx": ["at"],
                                    "gn": ["agua"],
                                    "ge": ["water"],
                                    "xv": ["Ne siwat kipia at tik ne kal."],
                                    "xn": ["La mujer tiene agua en la casa."],
                                },
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    recs = parse_nawacolex_json(jp)
    assert len(recs) == 3
    assert all(r.variant == NahuatlVariant.PPL for r in recs)
    par = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(par) == 1
    assert par[0].tgt_lang == LanguageCode.ES


def test_parse_conaliteg_txt_json_dir(tmp_path: Path) -> None:
    jp = tmp_path / "EIP007.txt.json"
    jp.write_text(
        json.dumps(
            {
                "v": 1,
                "n": 2,
                "p": [
                    "11 Ximosepantlapowikan kampa tlen tlatlamantli tekitl ankichiwaskeh "
                    "kampa ankiyektlaliskieh owihkayotl ipan altepetl.",
                    "Secretaría de Educación Pública Derechos Reservados de los Estados Unidos.",
                ],
            }
        ),
        encoding="utf-8",
    )
    recs = parse_conaliteg_txt_json_dir(tmp_path)
    assert len(recs) == 1
    assert recs[0].variant == NahuatlVariant.NLV
    assert recs[0].domain == Domain.EDUCATIONAL
