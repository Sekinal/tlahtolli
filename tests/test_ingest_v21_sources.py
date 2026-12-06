"""Unit tests for Tlahtolli v2.1 modern institutional, UNAM IIH, and VLM OCR parsers."""

from __future__ import annotations

import json
from pathlib import Path

from tlahtolli.ingest.v21_sources import (
    infer_inpi_variant,
    is_nah_or_pipil,
    is_spanish_prose,
    parse_v21_ocr_traces_generic,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import Domain, LanguageCode, NahuatlVariant, Orthography, SpdxLicense, Tier


def test_is_nah_or_pipil_distinguishes_nahuan_pipil_spanish_and_english() -> None:
    assert is_nah_or_pipil(
        "Itech nochi kali mo ijnejkui kajfe kuali totonik tein yekin kichiuak nisiuamo Josefa."
    )
    assert is_nah_or_pipil(
        "áškaṅ tiutiktáit, pal tiktúgat ét: šigášiti náu púal taría músta šitiktúga ísel ét.",
        allow_pipil=True,
    )
    assert not is_nah_or_pipil(
        "use of Nahuatl in Northwestern New Spain represents cultural adaptation in archives."
    )
    assert not is_nah_or_pipil(
        "La casa estaba inundada con el aroma del café recién preparado por su nuera Josefa."
    )


def test_is_spanish_prose_rejects_colonial_nahuatl_with_christian_loanwords() -> None:
    nah_qa = (
        "R. Dios Tetatzin, Dios Ypiltzin, Dios Espiritu Santo eintzitzin theotlacatzitintin auhca"
    )
    assert not is_spanish_prose(nah_qa)
    assert is_spanish_prose(
        "Ahora preparamos la tierra para sembrar el frijolar con toda la familia del pueblo."
    )


def test_infer_inpi_variant_maps_living_regions() -> None:
    var, ortho, dom = infer_inpi_variant(
        "2024_Libro-cuentos-de-los-abuelitos-nahuatl-cuetzalan-INPI.pdf"
    )
    assert var == NahuatlVariant.AZZ
    assert ortho == Orthography.SEP
    assert dom == Domain.LITERARY

    var2, _, dom2 = infer_inpi_variant(
        "2024_Libro-compendio-plantas-medicinales-zongolica-INPI.pdf"
    )
    assert var2 == NahuatlVariant.NLV
    assert dom2 == Domain.EDUCATIONAL

    var3, _, _ = infer_inpi_variant("2023_Libro-Nahuales-nahuatl-guerrero-INPI.pdf")
    assert var3 == NahuatlVariant.NGU


def test_parse_v21_ocr_traces_generic_horizontal_rule_parallel_and_table_stripping(
    tmp_path: Path,
) -> None:
    traces_jsonl = tmp_path / "traces.jsonl"
    rec1 = OcrTraceRecord(
        trace_id="a" * 16,
        source="schultze_jena_test",
        source_pdf="test.pdf",
        page_number=10,
        dpi=130,
        image_relpath="images/p10.jpg",
        image_sha256="b" * 64,
        teacher_model="gpt-6.2-sol",
        layout_type="two_column_parallel",
        raw_markdown=(
            "áškaṅ tiutiktáit, pal tiktúgat ét: šigášiti náu púal taría!\n\n"
            "kémaṅ panútuk yéi métsti némi ne šupáṅmil, tiau titapustégit.\n\n"
            "---\n\n"
            "Ahora preparamos la tierra, para sembrar el frijolar con veinte tareas.\n\n"
            "Cuando han pasado tres meses el maíz está maduro y vamos a doblar."
        ),
    )
    rec2 = OcrTraceRecord(
        trace_id="c" * 16,
        source="schultze_jena_test",
        source_pdf="test.pdf",
        page_number=11,
        dpi=130,
        image_relpath="images/p11.jpg",
        image_sha256="d" * 64,
        teacher_model="claude-opus-5-5",
        layout_type="single_column",
        raw_markdown=(
            "| Nāhuatl | Español |\n|---|---|\n| CHOCA | Llorar |\n\n"
            "Auh in yehuatl in totecuyo quimolhuili in ipilhuan ipan altepetl Tenochtitlan."
        ),
    )
    traces_jsonl.write_text(
        "\n".join(json.dumps(r.model_dump()) for r in (rec1, rec2)) + "\n",
        encoding="utf-8",
    )

    out = parse_v21_ocr_traces_generic(
        traces_jsonl,
        source="schultze_jena_test",
        doc_group_prefix="sj",
        variant=NahuatlVariant.PPL,
        orthography=Orthography.TRADITIONAL,
        domain=Domain.LITERARY,
        license_spdx=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Test attribution",
        allow_pipil=True,
    )
    assert len(out) == 3
    par = [r for r in out if r.tier == Tier.PARALLEL_GOLD]
    mono = [r for r in out if r.tier == Tier.CPT_MONO]
    assert len(par) == 2
    assert par[0].src_lang == LanguageCode.NAH
    assert par[0].tgt_lang == LanguageCode.ES
    assert len(mono) == 1
    assert "|" not in mono[0].src_text


def test_parse_eric_acaxochitlan_traces_converts_americanist_to_sep(tmp_path: Path) -> None:
    from tlahtolli.ingest.v21_sources import parse_eric_acaxochitlan_traces

    traces_jsonl = tmp_path / "traces.jsonl"
    rec = OcrTraceRecord(
        trace_id="e" * 16,
        source="eric_test",
        source_pdf="eric.pdf",
        page_number=71,
        dpi=130,
        image_relpath="images/p71.jpg",
        image_sha256="f" * 64,
        teacher_model="gpt-6.2-sol",
        layout_type="single_column",
        raw_markdown=(
            "185. El niño se está durmiendo.¹\n"
            "in telpoka-to k-asi-tika in koč-is-λi\n"
            "(art./muchacho/dim/duerme)\n\n"
            "535. Algunos de esos niños están enfermos.\n"
            "inon kone-me seʔsen mo-kokowa-ʔke\n"
            "(ese/niño/pl/enfermo)"
        ),
    )
    traces_jsonl.write_text(json.dumps(rec.model_dump()) + "\n", encoding="utf-8")
    out = parse_eric_acaxochitlan_traces(traces_jsonl)
    assert len(out) == 2
    assert out[0].src_text == "in telpokato kasitika in kochistli"
    assert out[0].tgt_text == "El niño se está durmiendo."
    assert out[1].src_text == "inon koneme se'sen mokokowa'ke"
