"""Tatoeba API ingestor for CC-BY-2.0-FR Nahuatl <-> Spanish/English conversational pairs.

Fetches approved Nahuatl sentences (`nah`, `ngu`, etc.) along with their linked
Spanish (`spa`) and English (`eng`) translations, enforcing per-sentence license
verification and preserving contributor attribution for CC-BY-2.0-FR compliance.
"""

from __future__ import annotations

from typing import Any

import httpx

from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

TATOEBA_API_URL = "https://api.tatoeba.org/unstable/sentences"

_TATOEBA_VARIANT_MAP: dict[str, NahuatlVariant] = {
    "nah": NahuatlVariant.UNKNOWN,
    "nci": NahuatlVariant.NCI,
    "nhe": NahuatlVariant.NHE,
    "nhw": NahuatlVariant.NHW,
    "nch": NahuatlVariant.NCH,
    "ngu": NahuatlVariant.NGU,
    "azz": NahuatlVariant.AZZ,
    "ncj": NahuatlVariant.NCJ,
    "ncx": NahuatlVariant.NCX,
    "nhi": NahuatlVariant.NHI,
    "nhn": NahuatlVariant.NHN,
    "nlv": NahuatlVariant.NLV,
}

_TATOEBA_REF_LANG_MAP: dict[str, LanguageCode] = {
    "spa": LanguageCode.ES,
    "eng": LanguageCode.EN,
}

_ALLOWED_LICENSES: dict[str, SpdxLicense] = {
    "CC BY 2.0 FR": SpdxLicense.CC_BY_2_0_FR,
    "CC0 1.0": SpdxLicense.CC0_1_0,
}


def parse_tatoeba_sentence_payload(
    item: dict[str, Any],
    *,
    direct_only: bool = False,
) -> list[DatasetRecord]:
    """Convert one Tatoeba sentence JSON item + translations into canonical records."""
    if item.get("is_unapproved"):
        return []

    nah_lic = _ALLOWED_LICENSES.get(str(item.get("license", "")))
    if nah_lic is None:
        return []

    lang_code = str(item.get("lang", "")).lower()
    variant = _TATOEBA_VARIANT_MAP.get(lang_code, NahuatlVariant.UNKNOWN)
    nah_text = str(item.get("text", "")).strip()
    if not nah_text:
        return []

    sent_id = item.get("id")
    nah_owner = item.get("owner") or "anonymous"
    translations = item.get("translations") or []
    if not isinstance(translations, list):
        return []

    # Keep at most one best translation per reference language (prefer direct over indirect)
    best_by_lang: dict[LanguageCode, tuple[bool, dict[str, Any], SpdxLicense]] = {}
    for tr in translations:
        if not isinstance(tr, dict) or tr.get("is_unapproved"):
            continue
        is_direct = bool(tr.get("is_direct", False))
        if direct_only and not is_direct:
            continue
        ref_lang = _TATOEBA_REF_LANG_MAP.get(str(tr.get("lang", "")).lower())
        if ref_lang is None:
            continue
        tr_lic = _ALLOWED_LICENSES.get(str(tr.get("license", "")))
        if tr_lic is None:
            continue
        tr_text = str(tr.get("text", "")).strip()
        if not tr_text:
            continue

        existing = best_by_lang.get(ref_lang)
        if existing is None or (is_direct and not existing[0]):
            best_by_lang[ref_lang] = (is_direct, tr, tr_lic)

    records: list[DatasetRecord] = []
    for ref_lang, (_is_direct, tr, tr_lic) in sorted(
        best_by_lang.items(), key=lambda kv: kv[0].value
    ):
        tr_owner = tr.get("owner") or "anonymous"
        # Combine licenses conservatively: if either side is CC-BY-2.0-FR, emit CC-BY-2.0-FR
        effective_license = (
            SpdxLicense.CC_BY_2_0_FR
            if SpdxLicense.CC_BY_2_0_FR in {nah_lic, tr_lic}
            else SpdxLicense.CC0_1_0
        )
        attribution = (
            f"Tatoeba Contributors ({effective_license.value}): "
            f"nah#{sent_id} by {nah_owner}, {tr.get('lang')}#{tr.get('id')} by {tr_owner}."
        )
        records.append(
            DatasetRecord(
                doc_group=f"tatoeba:{lang_code}:{nah_owner}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=ref_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=str(tr["text"]).strip(),
                tgt_text=nah_text,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.CONVERSATIONAL,
                source="tatoeba_nah",
                attribution=attribution,
                license=effective_license,
            )
        )

    return records


def ingest_tatoeba_nahuatl(
    langs: tuple[str, ...] = ("nah", "ngu"),
    *,
    direct_only: bool = False,
    timeout_seconds: float = 30.0,
) -> list[DatasetRecord]:
    """Fetch all approved Tatoeba Nahuatl <-> Spanish/English parallel records via API."""
    records: list[DatasetRecord] = []
    with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
        for lang in langs:
            next_url: str | None = TATOEBA_API_URL
            params: dict[str, Any] | None = {
                "lang": lang,
                "sort": "created",
                "limit": 100,
                "showtrans:lang": "spa,eng",
            }
            while next_url is not None:
                resp = client.get(next_url, params=params)
                if resp.status_code == 400:
                    break
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("data", []):
                    if isinstance(item, dict):
                        records.extend(
                            parse_tatoeba_sentence_payload(item, direct_only=direct_only)
                        )
                paging = payload.get("paging") or {}
                next_url = paging.get("next") if paging.get("has_next") else None
                params = None
    return records
