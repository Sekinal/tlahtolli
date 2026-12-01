"""Kaikki / Wiktextract Wiktionary JSONL ingestor (`CC-BY-SA-4.0`) for Nahuatl variants.

Parses structured Wiktionary JSONL dumps (e.g., Classical `nci`, Central `nhn`,
Eastern Huasteca `nhe`) into:
- `Tier.LEXICAL_MORPH`: lemma <-> English glosses with POS and etymology in `morph_gloss`
- `Tier.PARALLEL_SILVER`: bilingual usage examples (`en <-> nah`) when present

All records carry `SpdxLicense.CC_BY_SA_4_0` (included in `--profile open_share_alike`,
strictly excluded from `--profile apache2`).
"""

from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import orjson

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

WIKTIONARY_ATTRIBUTION = "Wiktionary Contributors via Kaikki.org / Wiktextract (CC-BY-SA-4.0)"


def parse_wiktionary_entry(
    entry: dict[str, Any],
    *,
    variant: NahuatlVariant,
    source: str = "wiktionary_nah",
    gloss_lang: LanguageCode = LanguageCode.EN,
    attribution: str = WIKTIONARY_ATTRIBUTION,
) -> list[DatasetRecord]:
    """Convert one Kaikki/Wiktextract JSON object into lexical + example records."""
    word = normalize_text(str(entry.get("word", ""))).strip()
    if not word:
        return []

    pos = str(entry.get("pos", "")).strip()
    etym = normalize_text(str(entry.get("etymology_text", ""))).strip()
    senses = entry.get("senses") or []
    if not isinstance(senses, list):
        return []

    glosses: list[str] = []
    examples: list[tuple[str, str]] = []
    for sense in senses:
        if not isinstance(sense, dict):
            continue
        raw_glosses = sense.get("glosses") or []
        if isinstance(raw_glosses, list):
            for g in raw_glosses:
                cleaned_g = normalize_text(str(g)).strip()
                if cleaned_g and cleaned_g not in glosses:
                    glosses.append(cleaned_g)
        raw_examples = sense.get("examples") or []
        if isinstance(raw_examples, list):
            for ex in raw_examples:
                if not isinstance(ex, dict):
                    continue
                nah_ex = normalize_text(str(ex.get("text", ""))).strip()
                tr_ex = normalize_text(
                    str(ex.get("english") or ex.get("translation") or ex.get("spanish") or "")
                ).strip()
                if nah_ex and tr_ex:
                    examples.append((tr_ex, nah_ex))

    doc_group = f"{source}:{variant.value}:{word[0].lower()}"
    records: list[DatasetRecord] = []

    if glosses:
        combined_gloss = "; ".join(glosses[:4])
        # Skip trivial identical proper-noun/loanword self-glosses (e.g. "Japón" -> "Japón.")
        if combined_gloss.rstrip(".").strip().lower() != word.lower():
            morph_parts: list[str] = []
            if pos:
                morph_parts.append(f"pos={pos}")
            if etym:
                morph_parts.append(f"etym={etym[:180]}")
            morph_gloss = " | ".join(morph_parts) if morph_parts else None

            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=gloss_lang,
                    tgt_lang=LanguageCode.NAH,
                    src_text=combined_gloss,
                    tgt_text=word,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source=source,
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_SA_4_0,
                    morph_gloss=morph_gloss,
                )
            )

    for tr_ex, nah_ex in examples:
        records.append(
            DatasetRecord(
                doc_group=doc_group,
                tier=Tier.PARALLEL_SILVER,
                src_lang=gloss_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=tr_ex,
                tgt_text=nah_ex,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=attribution,
                license=SpdxLicense.CC_BY_SA_4_0,
                morph_gloss=f"headword={word}" + (f" | pos={pos}" if pos else ""),
            )
        )

    return records


def ingest_wiktionary_jsonl(
    jsonl_path: Path,
    *,
    variant: NahuatlVariant,
    source: str = "wiktionary_nah",
    gloss_lang: LanguageCode = LanguageCode.EN,
) -> list[DatasetRecord]:
    """Stream-parse a Kaikki Wiktionary JSONL dump into canonical `CC-BY-SA-4.0` records."""
    records: list[DatasetRecord] = []
    with jsonl_path.open("rb") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            entry = orjson.loads(stripped)
            if isinstance(entry, dict):
                records.extend(
                    parse_wiktionary_entry(
                        entry, variant=variant, source=source, gloss_lang=gloss_lang
                    )
                )
    return records


_ISO_TO_VARIANT: dict[str, NahuatlVariant] = {v.value: v for v in NahuatlVariant}
ES_WIKTIONARY_ATTRIBUTION = (
    "Spanish Wiktionary Contributors via Kaikki.org / Wiktextract (CC-BY-SA-4.0)"
)
NAH_WIKTIONARY_ATTRIBUTION = "Nahuatl Wiktionary Contributors (nah.wiktionary.org, CC-BY-SA-4.0)"


def ingest_eswiktionary_kaikki_jsonl(
    jsonl_path: Path,
    *,
    source: str = "eswiktionary_nah",
) -> list[DatasetRecord]:
    """Ingest multi-variant Nahuan entries extracted from Spanish Wiktionary (`eswiktionary`)."""
    records: list[DatasetRecord] = []
    with jsonl_path.open("rb") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            entry = orjson.loads(stripped)
            if not isinstance(entry, dict):
                continue
            lang_code = str(entry.get("lang_code") or "").strip().lower()
            variant = _ISO_TO_VARIANT.get(lang_code, NahuatlVariant.UNKNOWN)
            records.extend(
                parse_wiktionary_entry(
                    entry,
                    variant=variant,
                    source=source,
                    gloss_lang=LanguageCode.ES,
                    attribution=ES_WIKTIONARY_ATTRIBUTION,
                )
            )
    return records


_NAHWIKT_DEF_LINK_RE = re.compile(r"^[;*#]+\s*(?:\[?\d+\]?:?)?\s*'{0,3}\[\[([^\]|#]+)")
_NAHWIKT_TRAD_LINE_RE = re.compile(
    r"^\*\s*\{\{(?P<lang>es|en)\}\}\s*:\s*'{0,3}\[\[([^\]|#]+)", re.IGNORECASE
)


def ingest_nahwiktionary_xml_bz2(
    bz2_path: Path,
    *,
    source: str = "nahwiktionary_nah",
) -> list[DatasetRecord]:
    """Stream-parse `nahwiktionary-latest-pages-articles.xml.bz2` into `CC-BY-SA-4.0` pairs."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(
        src_lang: LanguageCode,
        src_text: str,
        tgt_text: str,
        variant: NahuatlVariant,
    ) -> None:
        s_clean = normalize_text(src_text).strip()
        t_clean = normalize_text(tgt_text).strip()
        if len(s_clean) < 2 or len(t_clean) < 2 or s_clean.lower() == t_clean.lower():
            return
        if ":" in t_clean or ":" in s_clean:
            return
        key = (src_lang.value, s_clean.lower(), t_clean.lower())
        if key in seen:
            return
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"{source}:{variant.value}:{t_clean[0].lower()}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=src_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=s_clean,
                tgt_text=t_clean,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=NAH_WIKTIONARY_ATTRIBUTION,
                license=SpdxLicense.CC_BY_SA_4_0,
            )
        )

    with bz2.open(bz2_path, "rb") as fh:
        for _ev, elem in ET.iterparse(fh, events=("end",)):
            if not elem.tag.endswith("}page") and elem.tag != "page":
                continue
            ns = elem.findtext("./{*}ns", "") or elem.findtext("./ns", "")
            title = (elem.findtext("./{*}title", "") or elem.findtext("./title", "")).strip()
            body = elem.findtext(".//{*}text", "") or elem.findtext(".//text", "") or ""
            elem.clear()

            if ns != "0" or not title or not body or body.lstrip().lower().startswith("#redirect"):
                continue

            # Case 1: Spanish or English entry pointing to Nahuatl lemmas (`{{-es-}}` / `{{-en-}}`)
            if "{{-es-}}" in body or "{{-en-}}" in body:
                cur_lang: LanguageCode | None = None
                for raw_line in body.splitlines():
                    s = raw_line.strip()
                    if s == "{{-es-}}":
                        cur_lang = LanguageCode.ES
                    elif s == "{{-en-}}":
                        cur_lang = LanguageCode.EN
                    elif (
                        s.startswith("{{-")
                        and s.endswith("-}}")
                        and not (
                            s.startswith("{{-noun-")
                            or s.startswith("{{-verb-")
                            or s.startswith("{{-adj-")
                            or s.startswith("{{-adv-")
                        )
                    ):
                        cur_lang = None
                    elif cur_lang is not None:
                        m = _NAHWIKT_DEF_LINK_RE.match(s)
                        if m:
                            _add(cur_lang, title, m.group(1), NahuatlVariant.UNKNOWN)

            # Case 2: Nahuatl entry (`{{-nci-}}` / `{{-nhn-}}`) with `{{-trad-}}` translations
            if "{{-trad-}}" in body and ("{{-nci-}}" in body or "{{-nhn-}}" in body):
                variant = NahuatlVariant.NCI if "{{-nci-}}" in body else NahuatlVariant.NHN
                in_trad = False
                for raw_line in body.splitlines():
                    s = raw_line.strip()
                    if s == "{{-trad-}}":
                        in_trad = True
                    elif s.startswith("{{-") and s.endswith("-}}"):
                        in_trad = False
                    elif in_trad:
                        mt = _NAHWIKT_TRAD_LINE_RE.match(s)
                        if mt:
                            lang = (
                                LanguageCode.ES
                                if mt.group("lang").lower() == "es"
                                else LanguageCode.EN
                            )
                            _add(lang, mt.group(2), title, variant)

    return records
