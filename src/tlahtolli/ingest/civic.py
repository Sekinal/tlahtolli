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
