"""Structured XML ingestor for the Universal Declaration of Human Rights (UDHR).

Aligns official UN UDHR translations paragraph-by-paragraph across Central Nahuatl
(`nhn`), Spanish (`es`), and English (`en`) using XML article/title/preamble structure.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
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


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _extract_udhr_units(xml_path: Path) -> dict[str, list[str]]:
    """Extract ordered paragraph lists keyed by section ID (preamble, article_1..30)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    units: dict[str, list[str]] = {}

    for elem in root:
        tag = _strip_ns(elem.tag)
        if tag == "preamble":
            paras = [
                normalize_text("".join(p.itertext()))
                for p in elem
                if _strip_ns(p.tag) == "para" and "".join(p.itertext()).strip()
            ]
            if paras:
                units["preamble"] = paras
        elif tag == "article":
            num = elem.attrib.get("number", "").strip()
            if not num:
                continue
            paras = [
                normalize_text("".join(p.itertext()))
                for p in elem.iter()
                if _strip_ns(p.tag) == "para" and "".join(p.itertext()).strip()
            ]
            if paras:
                units[f"article_{num}"] = paras

    return units


def ingest_udhr_parallel(
    nah_xml: Path,
    ref_xml: Path,
    *,
    ref_lang: LanguageCode,
    variant: NahuatlVariant = NahuatlVariant.NHN,
    source: str = "udhr_un_nhn",
) -> list[DatasetRecord]:
    """Align a Nahuatl UDHR XML file against a reference language (`es` or `en`)."""
    nah_units = _extract_udhr_units(nah_xml)
    ref_units = _extract_udhr_units(ref_xml)

    records: list[DatasetRecord] = []
    for section, nah_paras in nah_units.items():
        ref_paras = ref_units.get(section)
        if not ref_paras:
            continue

        # When paragraph counts match 1:1, emit sentence/clause-level paragraphs;
        # otherwise fall back to full-article alignment to guarantee zero misalignment.
        if len(nah_paras) == len(ref_paras):
            paired = list(zip(ref_paras, nah_paras, strict=True))
        else:
            paired = [(" ".join(ref_paras), " ".join(nah_paras))]

        for ref_text, nah_text in paired:
            if not ref_text or not nah_text:
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"udhr:{variant.value}:{section}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=ref_lang,
                    tgt_lang=LanguageCode.NAH,
                    src_text=ref_text,
                    tgt_text=nah_text,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.CIVIC,
                    source=source,
                    attribution=(
                        "United Nations Office of the High Commissioner for Human Rights "
                        "(UDHR, Public Domain text via unicode-org/udhr)"
                    ),
                    license=SpdxLicense.PUBLIC_DOMAIN,
                )
            )

    return records
