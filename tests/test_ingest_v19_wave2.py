"""Unit tests for v1.9 Wave-2 parsers (Wt/ppl, pplwiki, USFM, MDC, CV27, Aubin, Biondelli)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tlahtolli.ingest.v19_wave2 import (
    parse_aubin_1893_codex_traces,
    parse_biondelli_1869_glossarium_traces,
    parse_common_voice_v27_dir,
    parse_ebible_usfm_parallel,
    parse_incubator_wt_ppl,
    parse_living_dictionaries_jsonl,
    parse_mdc_tetelancingo_tsv,
    parse_nhe_old_testament_parquet,
    parse_pipil_wikipedia_parquet,
    parse_scriptureearth_ncl_ot_traces,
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


def test_parse_incubator_wt_ppl(tmp_path: Path) -> None:
    pages = [
        {
            "title": "Wt/ppl/-mati",
            "wikitext": (
                "=== Español ===\n"
                "Saber; creer\n\n"
                "Naja nikmati nawat: Yo sé náhuat.\n\n"
                "=== English ===\n"
                "To know; to believe\n\n"
                "Naja nikmati nawat: I know Nawat.\n"
                "[[Category:Wt/ppl]]\n"
            ),
        },
        {"title": "Wt/ppl/Category:Verbs", "wikitext": "ignore namespace"},
    ]
    jp = tmp_path / "wt_ppl.json"
    jp.write_text(json.dumps(pages), encoding="utf-8")
    recs = parse_incubator_wt_ppl(jp)
    assert len(recs) == 4
    assert all(r.variant == NahuatlVariant.PPL for r in recs)
    assert all(r.license == SpdxLicense.CC_BY_SA_4_0 for r in recs)
    lex = [r for r in recs if r.tier == Tier.LEXICAL_MORPH]
    par = [r for r in recs if r.tier == Tier.PARALLEL_GOLD]
    assert len(lex) == 2
    assert len(par) == 2
    assert any(r.src_text == "Naja nikmati nawat" and r.tgt_lang == LanguageCode.ES for r in par)


def test_parse_pipil_wikipedia_and_nhe_ot(tmp_path: Path) -> None:
    wiki_p = tmp_path / "ppl.parquet"
    pq.write_table(
        pa.table(
            {
                "title": ["Achtu Amat: Wiki", "Albert Einstein"],
                "text": [
                    "WIKIAMACHTI __NOTOC__ type=create",
                    (
                        "Albert Einstein nesik tik ne techan Ulm Alemania tik majtakti "
                        "nawi metzti yey se shikipil chikwey tzunti yey pual kashtul nawi."
                    ),
                ],
            }
        ),
        wiki_p,
    )
    wrecs = parse_pipil_wikipedia_parquet(wiki_p)
    assert len(wrecs) == 1
    assert wrecs[0].variant == NahuatlVariant.PPL
    assert wrecs[0].license == SpdxLicense.CC_BY_SA_4_0

    ot_p = tmp_path / "nhe_ot.parquet"
    pq.write_table(
        pa.table(
            {
                "Source": ["1 Samuel"],
                "Title": ["Tlacatqui Samuel"],
                "Text": [
                    "Huan Ana conecuic huan teipa ajsic tonali huan quitlacatilti se "
                    "piloquichpiltzi ipan nopa altepetl."
                ],
            }
        ),
        ot_p,
    )
    orecs = parse_nhe_old_testament_parquet(ot_p)
    assert len(orecs) == 1
    assert orecs[0].variant == NahuatlVariant.NHE
    assert orecs[0].domain == Domain.RELIGIOUS


def test_parse_living_dictionaries_and_ebible_usfm(tmp_path: Path) -> None:
    ld_p = tmp_path / "ld.jsonl"
    ld_p.write_text(
        json.dumps(
            {
                "entry": {
                    "main": {"lexeme": {"default": "mākpa"}, "morphology": "māk + -pa"},
                    "senses": [{"glosses": {"es": "Uno mismo.", "en": "Oneself."}}],
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    lrecs = parse_living_dictionaries_jsonl(
        ld_p, variant=NahuatlVariant.UNKNOWN, source_name="nahuatl"
    )
    assert len(lrecs) == 2
    assert lrecs[0].morph_gloss == "māk + -pa"

    nah_zip = tmp_path / "nhx_usfm.zip"
    spa_zip = tmp_path / "spa_usfm.zip"
    with zipfile.ZipFile(nah_zip, "w") as zf:
        zf.writestr(
            "46-MATnhx.usfm",
            "\\id MAT\n\\c 1\n\\p\n\\v 1 Nigaj ijkuilijtoꞌ itoka\\f + \\ft nota\\f* Jesucristo.\n",
        )
    with zipfile.ZipFile(spa_zip, "w") as zf:
        zf.writestr(
            "46-MATspa.usfm",
            '\\id MAT\n\\c 1\n\\p\n\\v 1 \\w Libro|strong="G976"\\w* '
            "de la genealogía de Jesucristo.\n",
        )
    precs = parse_ebible_usfm_parallel(
        nah_zip, spa_zip, variant=NahuatlVariant.NHX, source_name="ebible_nhx"
    )
    assert len(precs) == 1
    assert precs[0].tier == Tier.PARALLEL_GOLD
    assert precs[0].tgt_lang == LanguageCode.ES
    assert "nota" not in precs[0].src_text
    assert precs[0].tgt_text is not None
    assert "strong=" not in precs[0].tgt_text


def test_parse_mdc_tetelancingo_and_cv27(tmp_path: Path) -> None:
    tsv = tmp_path / "corpus.tsv"
    tsv.write_text(
        "audio_file\tsentence\toriginal_sentence\tspanish_sentence\tsplit\tspeaker\n"
        "a.wav\tquenin tipanotoc\tkenin ti panotok\tcomo estas\ttrain\tSPK1\n",
        encoding="utf-8",
    )
    trecs = parse_mdc_tetelancingo_tsv(tsv)
    assert len(trecs) == 2
    assert all(r.license == SpdxLicense.CC_BY_NC_4_0 for r in trecs)
    assert {r.orthography for r in trecs} == {Orthography.TRADITIONAL, Orthography.INALI}

    cv_dir = tmp_path / "cv27"
    cv_dir.mkdir()
    (cv_dir / "validated.tsv").write_text(
        "client_id\tpath\tsentence\nabc123\ta.mp3\tNochi tokniwan kipiah kualli yolotl.\n",
        encoding="utf-8",
    )
    crecs = parse_common_voice_v27_dir(cv_dir, variant=NahuatlVariant.NCX)
    assert len(crecs) == 1
    assert crecs[0].license == SpdxLicense.CC0_1_0


def test_parse_aubin_biondelli_and_ncl_traces(tmp_path: Path) -> None:
    def _mk_trace(page: int, text: str, src: str, lic: SpdxLicense) -> str:
        return OcrTraceRecord(
            source_pdf="book.pdf",
            page_number=page,
            image_relpath=f"images/p{page}.jpg",
            image_sha256="a" * 64,
            teacher_model="gpt-6.2-sol",
            prompt_version="nahuatl_ocr_v1",
            dpi=130,
            raw_markdown=text,
            source=src,
            variant=NahuatlVariant.NCI,
            orthography=Orthography.TRADITIONAL,
            license=lic,
            attribution="Test",
        ).model_dump_json()

    aubin_p = tmp_path / "aubin.jsonl"
    aubin_p.write_text(
        "\n".join(
            [
                _mk_trace(
                    14,
                    "4\n7. Acatl xihuitl ypan cempovalxi-\nuhtique ynoncan covatitlan ymexica.",
                    "aubin",
                    SpdxLicense.PUBLIC_DOMAIN,
                ),
                _mk_trace(
                    180,
                    "— 4 —\n\n## Page 4\n\nIci est écrite l'histoire où les Mexicains arrivèrent.",
                    "aubin",
                    SpdxLicense.PUBLIC_DOMAIN,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    arecs = parse_aubin_1893_codex_traces(aubin_p)
    assert len(arecs) == 1
    assert arecs[0].tier == Tier.PARALLEL_GOLD
    assert arecs[0].tgt_lang == LanguageCode.FR
    assert "cempovalxiuhtique" in arecs[0].src_text

    bio_p = tmp_path / "biondelli.jsonl"
    bio_p.write_text(
        _mk_trace(
            35,
            "HUA\u300027\u3000HUE\n\nHualquiça (ni), v. *ascendo, supernato.* Præt. onihualquiz.\n",
            "biondelli",
            SpdxLicense.PUBLIC_DOMAIN,
        )
        + "\n",
        encoding="utf-8",
    )
    brecs = parse_biondelli_1869_glossarium_traces(bio_p)
    assert len(brecs) == 1
    assert brecs[0].tgt_lang == LanguageCode.LA
    assert brecs[0].src_text == "Hualquiça"
    assert brecs[0].morph_gloss is not None
    assert "onihualquiz" in brecs[0].morph_gloss

    ncl_p = tmp_path / "ncl.jsonl"
    ncl_p.write_text(
        _mk_trace(
            5,
            "1\nIhuan toTecotzin quinotzac Jonás huan quilic ma yahui nepa altepetl Nínive.",
            "ncl",
            SpdxLicense.UNKNOWN,
        )
        + "\n",
        encoding="utf-8",
    )
    nrecs = parse_scriptureearth_ncl_ot_traces(ncl_p)
    assert len(nrecs) == 1
    assert nrecs[0].variant == NahuatlVariant.NCL
