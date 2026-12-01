"""Statutory & civic PDF parsers for Mexican official Nahuatl translations.

Under Article 14, fraction VIII of Mexico's Ley Federal del Derecho de Autor (LFDA),
official legislative/statutory texts and their official translations are not subject
to copyright. Editorial prefaces and non-statutory commentary are strictly excluded.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from tlahtolli.orthography import normalize_text
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

_HYPHEN_WRAP_RE = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō])-\n([A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō])")
_NAH_ARTICLE_SPLIT_RE = re.compile(r"(?=(?:Tlen\s+\d+|Achtohui|Ome)\s+Tlanahuatihcayotl\.)")
_ES_ARTICLE_SPLIT_RE = re.compile(r"(?m)(?=^Artículo\s+\d+[oº°]?\.?\s)")
_UNDRIP_ES_HEADER_RE = re.compile(r"(?m)^Artículo\s+\d+\s*$")
_UNDRIP_EN_HEADER_RE = re.compile(r"(?m)^Article\s+\d+\s*$")
_UNDRIP_NHX_HEADER_RE = re.compile(r"(?mi)^[A-Za-záéíóúÁÉÍÓÚ\s]{2,35}powal\s*$")
_UNDRIP_CLAUSE_RE = re.compile(r"(?:^|\s)(\d+)\.(?:-|\s)\s*")
_UN_DOC_NOISE_RE = re.compile(r"^(?:A/RES/61/295\**|06-51207|\d+/\d+)$")


def _clean_pdf_text(raw: str, *, strip_headers: tuple[str, ...] = ()) -> str:
    """Repair PDF line-wrap hyphens and strip running page headers/numbers."""
    lines: list[str] = []
    for line in raw.replace("\x0c", "\n").splitlines():
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if s.isdigit():
            continue
        if any(s.upper() == hdr.upper() for hdr in strip_headers):
            continue
        lines.append(s)

    joined = "\n".join(lines)
    joined = _HYPHEN_WRAP_RE.sub(r"\1\2", joined)
    # Collapse single newlines inside paragraphs while preserving blank-line paragraph breaks.
    paras = [
        normalize_text(re.sub(r"\s*\n\s*", " ", block)) for block in re.split(r"\n{2,}", joined)
    ]
    return "\n\n".join(p for p in paras if p)


def extract_mx_constitution_nah_articles(pdf_path: Path) -> dict[int, str]:
    """Extract statutory articles 1..136 from the 2010 Senate Nahuatl Constitution PDF.

    Starts at page 15 to strictly exclude editorial prefaces and commentary (pp. 1-14).
    """
    raw = subprocess.run(
        ["pdftotext", "-f", "15", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    cleaned = _clean_pdf_text(
        raw,
        strip_headers=("AMATLANAHUATILI TLAHTOLI", "CONSTITUCIÓN POLÍTICA"),
    )

    articles: dict[int, str] = {}
    parts = _NAH_ARTICLE_SPLIT_RE.split(cleaned)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if part.startswith("Achtohui Tlanahuatihcayotl."):
            articles[1] = part
        elif part.startswith("Ome Tlanahuatihcayotl."):
            articles[2] = part
        else:
            m = re.match(r"Tlen\s+(\d+)\s+Tlanahuatihcayotl\.", part)
            if m:
                num = int(m.group(1))
                if 1 <= num <= 136 and num not in articles:
                    articles[num] = part
    return articles


def extract_mx_constitution_es_articles(pdf_path: Path) -> dict[int, str]:
    """Extract statutory articles 1..136 from the official Spanish CPEUM PDF."""
    raw = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    cleaned = _clean_pdf_text(
        raw,
        strip_headers=(
            "CONSTITUCIÓN POLÍTICA DE LOS ESTADOS UNIDOS MEXICANOS",
            "CÁMARA DE DIPUTADOS DEL H. CONGRESO DE LA UNIÓN",
            "Secretaría General",
            "Secretaría de Servicios Parlamentarios",
        ),
    )

    articles: dict[int, str] = {}
    for part in _ES_ARTICLE_SPLIT_RE.split(cleaned):
        part = part.strip()
        m = re.match(r"Artículo\s+(\d+)[oº°]?\.?\s", part)
        if m:
            num = int(m.group(1))
            # Keep the first (main body) occurrence, skipping transitory articles at the end.
            if 1 <= num <= 136 and num not in articles:
                articles[num] = part
    return articles


def ingest_mx_constitution_mono(pdf_path: Path) -> list[DatasetRecord]:
    """Emit clean Tier A (`cpt_mono`) Public-Domain records for Constitution Articles 1..136."""
    articles = extract_mx_constitution_nah_articles(pdf_path)
    records: list[DatasetRecord] = []
    for num, text in sorted(articles.items()):
        records.append(
            DatasetRecord(
                doc_group=f"mx_constitucion_nah:art_{num:03d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=text,
                variant=NahuatlVariant.NHE,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.CIVIC,
                source="mx_constitucion_nah_2010",
                attribution=(
                    "Constitución Política de los Estados Unidos Mexicanos (Traducción al Náhuatl, "
                    "Senado de la República 2010; Natalio Hernández Hernández & Zósimo Hernández "
                    "Ramírez). Official statutory translation (LFDA Art. 14 VIII, Public Domain)."
                ),
                license=SpdxLicense.PUBLIC_DOMAIN,
            )
        )
    return records


def _split_numbered_clauses(article_body: str) -> dict[int, str]:
    """Split an article body into numbered sub-paragraphs (`1.`, `2.`, ...) if sequential."""
    matches = list(_UNDRIP_CLAUSE_RE.finditer(article_body))
    if len(matches) < 2:
        return {}
    nums = [int(m.group(1)) for m in matches]
    if nums != list(range(1, len(nums) + 1)):
        return {}
    clauses: dict[int, str] = {}
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(article_body)
        clause_text = normalize_text(article_body[start:end]).strip()
        if clause_text:
            clauses[idx + 1] = clause_text
    return clauses


def _extract_undrip_articles(raw_text: str, header_re: re.Pattern[str]) -> list[str]:
    """Strip UN running headers/page numbers and split sequential articles 1..46."""
    cleaned_lines = [
        line.strip()
        for line in raw_text.replace("\x0c", "\n").splitlines()
        if not line.strip().isdigit() and not _UN_DOC_NOISE_RE.match(line.strip())
    ]
    joined = _HYPHEN_WRAP_RE.sub(r"\1\2", "\n".join(cleaned_lines))
    matches = list(header_re.finditer(joined))
    articles: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(joined)
        cleaned = re.sub(r"[\ufffd\x00-\x08\x0b\x0e-\x1f]+", " ", joined[start:end])
        body = normalize_text(re.sub(r"\s+", " ", cleaned)).strip()
        articles.append(body)
    return articles


def align_undrip_article_texts(
    nhx_articles: list[str],
    ref_articles: list[str],
    *,
    ref_lang: LanguageCode,
    variant: NahuatlVariant = NahuatlVariant.NHX,
    source: str = "undrip_istmo_nhx",
    attribution: str = (
        "UN Declaration on the Rights of Indigenous Peoples (A/RES/61/295, Public Domain); "
        "Isthmus-Mecayapan Nahuatl (nhx) translation by Otilio Valencia de la Cruz."
    ),
) -> list[DatasetRecord]:
    """Deterministically align 1:1 UNDRIP Articles 1..46 (with clause-level splitting)."""
    if len(nhx_articles) != len(ref_articles):
        msg = (
            f"UNDRIP article count mismatch: nah={len(nhx_articles)} vs "
            f"{ref_lang.value}={len(ref_articles)}"
        )
        raise ValueError(msg)

    records: list[DatasetRecord] = []
    for art_num, (nhx_body, ref_body) in enumerate(
        zip(nhx_articles, ref_articles, strict=True), start=1
    ):
        if not nhx_body or not ref_body:
            continue
        nhx_clauses = _split_numbered_clauses(nhx_body)
        ref_clauses = _split_numbered_clauses(ref_body)
        if nhx_clauses and nhx_clauses.keys() == ref_clauses.keys():
            pairs = [(ref_clauses[k], nhx_clauses[k]) for k in sorted(nhx_clauses)]
        else:
            pairs = [(ref_body, nhx_body)]

        for src_txt, tgt_txt in pairs:
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:art_{art_num:02d}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=ref_lang,
                    tgt_lang=LanguageCode.NAH,
                    src_text=src_txt,
                    tgt_text=tgt_txt,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.CIVIC,
                    source=source,
                    attribution=attribution,
                    license=SpdxLicense.PUBLIC_DOMAIN,
                )
            )
    return records


def ingest_undrip_huasteca_trilingual(
    nch_pdf: Path,
    *,
    es_pdf: Path | None = None,
    en_pdf: Path | None = None,
) -> list[DatasetRecord]:
    """Ingest UNDRIP Articles 1..46 in Central Huasteca Nahuatl (`nch`) <-> ES / EN.

    Extracts pages 15..30 of `undrip_huasteca_nhe.pdf` (Huasteca Hidalguense `nch`)
    strictly covering statutory Articles 1-46 while excluding the editorial prologue (pp. 1-14)
    and trailing notes (pp. 31-39).
    """
    nch_raw = subprocess.run(
        ["pdftotext", "-f", "15", "-l", "30", str(nch_pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    nch_articles = _extract_undrip_articles(nch_raw, _UNDRIP_ES_HEADER_RE)
    attribution = (
        "UN Declaration on the Rights of Indigenous Peoples (A/RES/61/295, Public Domain); "
        "Huasteca Hidalguense Nahuatl (nch) official statutory translation (LFDA Art. 14 VIII)."
    )

    records: list[DatasetRecord] = []
    if es_pdf is not None:
        es_raw = subprocess.run(
            ["pdftotext", str(es_pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        es_articles = _extract_undrip_articles(es_raw, _UNDRIP_ES_HEADER_RE)
        records.extend(
            align_undrip_article_texts(
                nch_articles,
                es_articles,
                ref_lang=LanguageCode.ES,
                variant=NahuatlVariant.NCH,
                source="undrip_huasteca_nch",
                attribution=attribution,
            )
        )
    if en_pdf is not None:
        en_raw = subprocess.run(
            ["pdftotext", str(en_pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        en_articles = _extract_undrip_articles(en_raw, _UNDRIP_EN_HEADER_RE)
        records.extend(
            align_undrip_article_texts(
                nch_articles,
                en_articles,
                ref_lang=LanguageCode.EN,
                variant=NahuatlVariant.NCH,
                source="undrip_huasteca_nch",
                attribution=attribution,
            )
        )
    return records


def ingest_undrip_istmo_trilingual(
    nhx_pdf: Path,
    *,
    es_pdf: Path | None = None,
    en_pdf: Path | None = None,
) -> list[DatasetRecord]:
    """Ingest UNDRIP Articles 1..46 in Isthmus-Mecayapan Nahuatl (`nhx`) <-> ES / EN.

    Extracts pages 5..14 of `undrip_istmo.pdf` to exclude the editorial prologue (pp. 1-4)
    and trailing translator notes (p. 15).
    """
    nhx_raw = subprocess.run(
        ["pdftotext", "-f", "5", "-l", "14", str(nhx_pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    nhx_articles = _extract_undrip_articles(nhx_raw, _UNDRIP_NHX_HEADER_RE)

    records: list[DatasetRecord] = []
    if es_pdf is not None:
        es_raw = subprocess.run(
            ["pdftotext", str(es_pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        es_articles = _extract_undrip_articles(es_raw, _UNDRIP_ES_HEADER_RE)
        records.extend(
            align_undrip_article_texts(nhx_articles, es_articles, ref_lang=LanguageCode.ES)
        )
    if en_pdf is not None:
        en_raw = subprocess.run(
            ["pdftotext", str(en_pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        en_articles = _extract_undrip_articles(en_raw, _UNDRIP_EN_HEADER_RE)
        records.extend(
            align_undrip_article_texts(nhx_articles, en_articles, ref_lang=LanguageCode.EN)
        )
    return records


def ingest_escazu_mono(pdf_path: Path) -> list[DatasetRecord]:
    """Emit clean Tier A (`cpt_mono`) Public-Domain records from the Escazú Nahuatl PDF."""
    raw = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    cleaned = _clean_pdf_text(raw, strip_headers=("NÁHUATL",))
    paragraphs = [p for p in cleaned.split("\n\n") if len(p) >= 40]

    records: list[DatasetRecord] = []
    for idx, para in enumerate(paragraphs):
        records.append(
            DatasetRecord(
                doc_group=f"escazu_nah:sec_{idx // 5:03d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=para,
                variant=NahuatlVariant.AZZ,
                orthography=Orthography.UNKNOWN,
                domain=Domain.CIVIC,
                source="escazu_agreement_nah",
                attribution=(
                    "Acuerdo Regional de Escazú (Versión en Náhuatl, INPI). "
                    "Official international treaty text (LFDA Art. 14 VIII, Public Domain)."
                ),
                license=SpdxLicense.PUBLIC_DOMAIN,
            )
        )
    return records
