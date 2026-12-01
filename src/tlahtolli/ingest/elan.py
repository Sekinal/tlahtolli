"""ELAN (`.eaf` XML) time-aligned speech transcription & translation ingestor.

Extracts natural spoken Nahuatl <-> Spanish utterance pairs from ELAN `.eaf` annotation
archives such as Jonathan D. Amith's Sierra Nororiental de Puebla Highland Puebla Nahuatl
(`azz`) corpus (OpenSLR #92, `CC-BY-NC-SA` -> strictly `research_all`).

In ELAN `.eaf` files, speaker transcription tiers have no `PARENT_REF` and hold
`<ALIGNABLE_ANNOTATION ANNOTATION_ID="a123">` nodes, while Spanish translation tiers
specify `PARENT_REF="<speaker>"` and link each `<REF_ANNOTATION ANNOTATION_REF="a123">`
directly to its parent utterance.
"""

from __future__ import annotations

import re
import tarfile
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

_TRANS_TIER_RE = re.compile(r"(?:traducc?i[oó]n|translat|spanish|espa[nñ]ol)", re.IGNORECASE)
_ELAN_NOISE_RE = re.compile(r"\*{1,2}|\[(?:inaudible|risas?|tos|ruido|pausa|silencio)\]", re.I)
_MULTI_SPACE_RE = re.compile(r"\s+")


def _clean_elan_utterance(raw: str) -> str:
    """Clean lightweight ELAN transcription markers while preserving vowel length (`:`)."""
    cleaned = _ELAN_NOISE_RE.sub("", raw)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return normalize_text(cleaned)


def parse_elan_xml(
    xml_bytes: bytes,
    *,
    recording_id: str,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_NC_SA_4_0,
    domain: Domain = Domain.CONVERSATIONAL,
    orthography: Orthography = Orthography.SEP,
) -> list[DatasetRecord]:
    """Parse a single ELAN `.eaf` XML document into `ES -> NAH` parallel records."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    # Step 1: Collect root speaker utterance annotations (`ANNOTATION_ID -> text`)
    parent_utterances: dict[str, str] = {}
    for tier in root.findall("TIER"):
        if tier.attrib.get("PARENT_REF"):
            continue
        for align_ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
            aid = align_ann.attrib.get("ANNOTATION_ID")
            val = align_ann.findtext("ANNOTATION_VALUE", "")
            if aid and val.strip():
                parent_utterances[aid] = val

    if not parent_utterances:
        return []

    # Step 2: Join child Spanish translation tiers via `ANNOTATION_REF`
    records: list[DatasetRecord] = []
    doc_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", recording_id).strip("_")[:60] or "rec"
    for tier in root.findall("TIER"):
        parent_ref = tier.attrib.get("PARENT_REF")
        tier_id = tier.attrib.get("TIER_ID", "")
        if not parent_ref or not _TRANS_TIER_RE.search(tier_id):
            continue
        for ref_ann in tier.findall(".//REF_ANNOTATION"):
            ann_ref = ref_ann.attrib.get("ANNOTATION_REF")
            if not ann_ref or ann_ref not in parent_utterances:
                continue
            nah_text = _clean_elan_utterance(parent_utterances[ann_ref])
            es_text = _clean_elan_utterance(ref_ann.findtext("ANNOTATION_VALUE", ""))
            if len(nah_text) < 2 or len(es_text) < 2:
                continue
            # Skip untranslated single-word Spanish loan interjections identical on both sides
            if nah_text.lower() == es_text.lower():
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{doc_slug}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_text,
                    tgt_text=nah_text,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                )
            )
    return records


def ingest_elan_tgz(
    tgz_path: Path,
    *,
    source: str = "openslr92_highland_puebla_eaf",
    variant: NahuatlVariant = NahuatlVariant.AZZ,
    attribution: str = (
        "Jonathan D. Amith & Native Speaker Collaborators — Sierra Nororiental de Puebla "
        "Highland Puebla Nahuatl Speech Translation Corpus (OpenSLR #92, CC-BY-NC-SA 3.0; "
        "research only)."
    ),
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_NC_SA_4_0,
) -> list[DatasetRecord]:
    """Stream all `.eaf` XML files inside a `.tgz` archive into `ES -> NAH` parallel records."""
    records: list[DatasetRecord] = []
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not member.name.lower().endswith(".eaf"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            stem = Path(member.name).stem
            records.extend(
                parse_elan_xml(
                    fh.read(),
                    recording_id=stem,
                    source=source,
                    variant=variant,
                    attribution=attribution,
                    license_spdx=license_spdx,
                )
            )
    return records
