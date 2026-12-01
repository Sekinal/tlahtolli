"""OPUS parallel corpus ingestor supporting both Moses `.txt.zip` and XCES `.xml.gz` + `raw/*.zip`.

Cleanly handles:
- `translatewiki` (`CC-BY-3.0` -> Apache-2.0 safe): modern software/web UI (`es/en <-> nah`)
- `Mozilla-I10n` (`MPL-2.0` -> open_share_alike): Firefox/tech UI (`es/en <-> azz`)
- `wikimedia` (`CC-BY-SA-4.0` -> open_share_alike): Wikipedia parallel (`es/en <-> nah`)

Filters out pure placeholder/template strings (`$1`, `{ -brand-name }`, identical untranslated
strings) so software localization corpora contribute clean, genuine Nahuatl translations.
"""

from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
import zipfile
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

_PLACEHOLDER_ONLY_RE = re.compile(r"^[\s\{\}\[\]\(\)\$%#@_:\-.,;!?/0-9A-Za-z\-]+$")
_FLUENT_BRAND_ONLY_RE = re.compile(r"^\{\s*-[A-Za-z0-9\-]+\s*\}$")


def _is_usable_l10n_pair(ref_text: str, nah_text: str) -> bool:
    """Reject empty, untranslated copy-pastes, and pure Fluent/placeholder strings."""
    if len(ref_text) < 2 or len(nah_text) < 2:
        return False
    if ref_text.lower() == nah_text.lower():
        return False
    if _FLUENT_BRAND_ONLY_RE.match(nah_text) or _FLUENT_BRAND_ONLY_RE.match(ref_text):
        return False
    # Reject strings that are purely format placeholders / punctuation / digits
    return any(ch.isalpha() for ch in nah_text) and any(ch.isalpha() for ch in ref_text)


def ingest_opus_moses_zip(
    zip_path: Path,
    *,
    ref_ext: str,
    nah_ext: str,
    ref_lang: LanguageCode,
    variant: NahuatlVariant,
    source: str,
    attribution: str,
    license_spdx: SpdxLicense,
    domain: Domain = Domain.ENCYCLOPEDIC,
    group_size: int = 50,
) -> list[DatasetRecord]:
    """Ingest a standard OPUS Moses `.txt.zip` parallel archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        ref_member = next((n for n in names if n.endswith(f".{ref_ext}")), None)
        nah_member = next((n for n in names if n.endswith(f".{nah_ext}")), None)
        if ref_member is None or nah_member is None:
            msg = f"Expected .{ref_ext} and .{nah_ext} files in {zip_path}; found {names}"
            raise ValueError(msg)
        ref_lines = zf.read(ref_member).decode("utf-8", errors="replace").splitlines()
        nah_lines = zf.read(nah_member).decode("utf-8", errors="replace").splitlines()

    records: list[DatasetRecord] = []
    for idx, (r_raw, n_raw) in enumerate(zip(ref_lines, nah_lines, strict=False)):
        ref_txt = normalize_text(r_raw)
        nah_txt = normalize_text(n_raw)
        if not _is_usable_l10n_pair(ref_txt, nah_txt):
            continue
        records.append(
            DatasetRecord(
                doc_group=f"{source}:{ref_lang.value}:blk_{idx // group_size:04d}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=ref_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=ref_txt,
                tgt_text=nah_txt,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=domain,
                source=source,
                attribution=attribution,
                license=license_spdx,
            )
        )
    return records


def _load_opus_raw_sentences(raw_zip: Path) -> dict[str, dict[str, str]]:
    """Load `{doc_suffix: {sent_id: text}}` from an OPUS `raw/<lang>.zip` archive."""
    docs: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(raw_zip, "r") as zf:
        for member in zf.namelist():
            if not member.endswith(".xml"):
                continue
            # Normalize path to match XCES `fromDoc`/`toDoc` suffix (strip leading `<corpus>/raw/`)
            parts = member.split("/raw/", 1)
            rel_key = parts[1] if len(parts) == 2 else member
            raw_bytes = zf.read(member)
            try:
                root = ET.fromstring(raw_bytes)
            except ET.ParseError:
                continue
            sents: dict[str, str] = {}
            for s_elem in root.iter("s"):
                sid = s_elem.attrib.get("id")
                if sid:
                    text = "".join(s_elem.itertext()).strip()
                    if text:
                        sents[sid] = text
            docs[rel_key] = sents
            docs[f"{rel_key}.gz"] = sents
    return docs


def ingest_opus_xces(
    align_xml_gz: Path,
    *,
    from_zip: Path,
    to_zip: Path,
    nah_is_from: bool,
    ref_lang: LanguageCode,
    variant: NahuatlVariant,
    source: str,
    attribution: str,
    license_spdx: SpdxLicense,
    domain: Domain = Domain.CONVERSATIONAL,
) -> list[DatasetRecord]:
    """Ingest an OPUS XCES alignment `.xml.gz` paired with its two `raw/<lang>.zip` archives."""
    from_docs = _load_opus_raw_sentences(from_zip)
    to_docs = _load_opus_raw_sentences(to_zip)

    records: list[DatasetRecord] = []
    with gzip.open(align_xml_gz, "rb") as fh:
        tree = ET.parse(fh)

    root = tree.getroot()
    for grp_idx, link_grp in enumerate(root.iter("linkGrp")):
        from_doc = link_grp.attrib.get("fromDoc", "")
        to_doc = link_grp.attrib.get("toDoc", "")
        from_sents = from_docs.get(from_doc) or from_docs.get(from_doc.removesuffix(".gz"))
        to_sents = to_docs.get(to_doc) or to_docs.get(to_doc.removesuffix(".gz"))
        if not from_sents or not to_sents:
            continue

        doc_stem = Path(from_doc.removesuffix(".gz")).stem[:45] or f"grp_{grp_idx:04d}"
        doc_group = f"{source}:{ref_lang.value}:{doc_stem}"

        for link in link_grp.iter("link"):
            xtargets = link.attrib.get("xtargets", "")
            if ";" not in xtargets:
                continue
            left_ids_str, right_ids_str = xtargets.split(";", 1)
            left_ids = left_ids_str.split()
            right_ids = right_ids_str.split()
            if not left_ids or not right_ids:
                continue

            left_text = normalize_text(" ".join(from_sents[i] for i in left_ids if i in from_sents))
            right_text = normalize_text(" ".join(to_sents[i] for i in right_ids if i in to_sents))
            nah_txt, ref_txt = (left_text, right_text) if nah_is_from else (right_text, left_text)
            if not _is_usable_l10n_pair(ref_txt, nah_txt):
                continue

            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=ref_lang,
                    tgt_lang=LanguageCode.NAH,
                    src_text=ref_txt,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                )
            )
    return records
