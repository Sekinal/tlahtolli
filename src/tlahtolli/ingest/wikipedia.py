"""Wikimedia XML dump ingestor for Nahuatl Wikipedia (`nahwiki`, `CC-BY-SA-4.0`).

Streams `nahwiki-latest-pages-articles.xml.bz2` directly without loading the full dump
into memory, strips MediaWiki markup/templates/tables/categories, and filters out
micro-stubs, geo-bot boilerplate articles, and mostly-Spanish copy-pastes.
"""

from __future__ import annotations

import bz2
import html
import json
import re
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

WIKIPEDIA_ATTRIBUTION = "Nahuatl Wikipedia Contributors (nah.wikipedia.org, CC-BY-SA-4.0)"

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/>]*/>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
_FILE_LINK_RE = re.compile(
    r"\[\[(?:File|Image|Imagen|Archivo|Ixiptli|Category|Categoría|Tlahtolca|Neneuhcāyōtl):[^\]]+\]\]",
    re.I,
)
_THUMB_RESIDUE_RE = re.compile(
    r"(?:^|\s)(?:\d+px|thumb|miniaturadeimagen|right|left|center|frameless)\|(?:[^\n|]*\|)*",
    re.I,
)
_EXT_LINK_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]|\[https?://\S+\]")
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_HEADING_RE = re.compile(r"(?m)^=+\s*(.+?)\s*=+$")
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_LIST_PREFIX_RE = re.compile(r"(?m)^[*#:;]+\s*")

# High-frequency Spanish function words to detect un-translated Spanish copy-paste articles
_SPANISH_STOPWORDS = frozenset(
    {
        "de",
        "la",
        "el",
        "los",
        "las",
        "que",
        "por",
        "para",
        "con",
        "una",
        "uno",
        "del",
        "como",
        "pero",
        "más",
        "este",
        "esta",
        "son",
        "fue",
        "entre",
        "desde",
        "también",
        "sobre",
        "sus",
        "durante",
        "según",
        "hasta",
        "cuando",
        "donde",
        "tiene",
    }
)
# Classic Nahuatl Wikipedia bot geo-stub templates
_BOT_STUB_RE = re.compile(
    r"(?:ce altepetl ipan|ce municipio ipan|ce xihuitl ipan|tlahtocayotl ipan)",
    re.I,
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō]+")


def _strip_nested_templates(text: str) -> str:
    """Remove `{{ ... }}` MediaWiki templates cleanly even when nested."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        if i + 1 < n and text[i] == "{" and text[i + 1] == "{":
            depth += 1
            i += 2
        elif i + 1 < n and text[i] == "}" and text[i + 1] == "}" and depth > 0:
            depth -= 1
            i += 2
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def clean_wikitext(raw_wikitext: str) -> str:
    """Convert MediaWiki article source into clean plain-text paragraphs."""
    text = html.unescape(raw_wikitext)
    text = _COMMENT_RE.sub(" ", text)
    text = _REF_RE.sub(" ", text)
    text = _TABLE_RE.sub("\n", text)
    text = _strip_nested_templates(text)
    text = _FILE_LINK_RE.sub(" ", text)
    text = _EXT_LINK_RE.sub(lambda m: m.group(1) or "", text)
    # Apply wiki link stripping twice for nested captions
    for _ in range(2):
        text = _WIKI_LINK_RE.sub(r"\1", text)
    text = _THUMB_RESIDUE_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _BOLD_ITALIC_RE.sub("", text)
    text = _LIST_PREFIX_RE.sub("", text)

    paragraphs: list[str] = []
    for raw_para in re.split(r"\n{2,}", text):
        cleaned = normalize_text(raw_para.replace("\n", " "))
        # Skip boilerplate section tails or tiny fragments
        if len(cleaned) < 40:
            continue
        if cleaned.lower().startswith(("no xiquitta", "tlahtolcaquiliztiloni", "occequin")):
            continue
        paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


def _spanish_token_ratio(text: str) -> float:
    tokens = [t.lower() for t in _WORD_TOKEN_RE.findall(text)]
    if not tokens:
        return 1.0
    es_hits = sum(1 for t in tokens if t in _SPANISH_STOPWORDS)
    return es_hits / len(tokens)


def is_clean_nahuatl_article(
    cleaned_text: str,
    *,
    min_chars: int = 200,
    max_spanish_ratio: float = 0.14,
) -> bool:
    """Filter out micro-stubs, bot geo-stubs, and mostly-Spanish copy-paste pages."""
    if len(cleaned_text) < min_chars:
        return False
    if _spanish_token_ratio(cleaned_text) > max_spanish_ratio:
        return False
    # Reject short geo-stub boilerplate articles (< 450 chars matching bot stub pattern)
    return not (len(cleaned_text) < 450 and _BOT_STUB_RE.search(cleaned_text))


def ingest_nahwiki_dump(
    bz2_path: Path,
    *,
    min_chars: int = 200,
    max_spanish_ratio: float = 0.14,
) -> list[DatasetRecord]:
    """Stream-parse `nahwiki-latest-pages-articles.xml.bz2` into `CC-BY-SA-4.0` CPT records."""
    records: list[DatasetRecord] = []
    with bz2.open(bz2_path, "rb") as fh:
        context = ET.iterparse(fh, events=("end",))
        for _event, elem in context:
            if not elem.tag.endswith("}page") and elem.tag != "page":
                continue

            ns_text = ""
            title = ""
            body = ""
            is_redirect = False
            for child in elem:
                tag = child.tag.rsplit("}", 1)[-1]
                if tag == "ns":
                    ns_text = (child.text or "").strip()
                elif tag == "title":
                    title = (child.text or "").strip()
                elif tag == "redirect":
                    is_redirect = True
                elif tag == "revision":
                    for rev_child in child:
                        if rev_child.tag.rsplit("}", 1)[-1] == "text":
                            body = rev_child.text or ""

            elem.clear()

            if ns_text != "0" or is_redirect or not title or not body:
                continue

            cleaned = clean_wikitext(body)
            if not is_clean_nahuatl_article(
                cleaned, min_chars=min_chars, max_spanish_ratio=max_spanish_ratio
            ):
                continue

            # Split long articles into <= 3,500-char paragraph chunks for clean CPT packing
            paragraphs = cleaned.split("\n\n")
            chunk_buf: list[str] = []
            chunk_len = 0
            chunks: list[str] = []
            for p in paragraphs:
                if chunk_buf and chunk_len + len(p) + 2 > 3_500:
                    chunks.append("\n\n".join(chunk_buf))
                    chunk_buf = [p]
                    chunk_len = len(p)
                else:
                    chunk_buf.append(p)
                    chunk_len += len(p) + 2
            if chunk_buf:
                chunks.append("\n\n".join(chunk_buf))

            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] or "article"
            records.extend(
                DatasetRecord(
                    doc_group=f"nahwiki:{slug}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=chunk,
                    variant=NahuatlVariant.UNKNOWN,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.ENCYCLOPEDIC,
                    source="wikipedia_nah",
                    attribution=WIKIPEDIA_ATTRIBUTION,
                    license=SpdxLicense.CC_BY_SA_4_0,
                )
                for chunk in chunks
            )

    return records


_INCUBATOR_VARIANT_MAP: dict[str, NahuatlVariant] = {
    "Wp/nhe": NahuatlVariant.NHE,
    "Wp/nhn": NahuatlVariant.NHN,
    "Wp/azz": NahuatlVariant.AZZ,
    "Wp/nci": NahuatlVariant.NCI,
    "Wp/ngu": NahuatlVariant.NGU,
    "Wp/nhi": NahuatlVariant.NHI,
    "Wp/nch": NahuatlVariant.NCH,
    "Wp/ncx": NahuatlVariant.NCX,
    "Wp/nhw": NahuatlVariant.NHW,
    "Wp/nlv": NahuatlVariant.NLV,
    "Wp/nhx": NahuatlVariant.NHX,
}
INCUBATOR_ATTRIBUTION = (
    "Wikimedia Incubator Nahuatl Test Wiki Contributors (incubator.wikimedia.org, CC-BY-SA-4.0)"
)


def ingest_incubator_nah_jsonl(
    jsonl_path: Path,
    *,
    min_chars: int = 120,
    max_spanish_ratio: float = 0.14,
) -> list[DatasetRecord]:
    """Ingest pre-extracted Wikimedia Incubator Nahuan pages (`CC-BY-SA-4.0`)."""
    records: list[DatasetRecord] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        prefix = str(row.get("prefix") or "")
        title = str(row.get("title") or "")
        wikitext = str(row.get("wikitext") or "")
        if not title or not wikitext:
            continue
        cleaned = clean_wikitext(wikitext)
        if not is_clean_nahuatl_article(
            cleaned, min_chars=min_chars, max_spanish_ratio=max_spanish_ratio
        ):
            continue
        variant = _INCUBATOR_VARIANT_MAP.get(prefix, NahuatlVariant.UNKNOWN)
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] or "page"
        records.append(
            DatasetRecord(
                doc_group=f"incubator_{variant.value}:{slug}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=cleaned[:3_500],
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.ENCYCLOPEDIC,
                source="wikimedia_incubator_nah",
                attribution=INCUBATOR_ATTRIBUTION,
                license=SpdxLicense.CC_BY_SA_4_0,
            )
        )
    return records
