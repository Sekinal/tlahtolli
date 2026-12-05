"""Deterministic parallel aligners for Tlahtolli v2.0 scholarly bilingual VLM OCR books.

All books parsed here are research-only (``SpdxLicense.UNKNOWN`` -> ``research_all`` only,
never emitted into ``apache2`` or ``open_share_alike``):

1. Dibble & Anderson *Florentine Codex* (Books 1–12; 2-column ``EN | nci`` pages rendered by
   VLM OCR as ``---``-separated blocks or 2-column Markdown tables).
2. Sell & Burkhart *Nahuatl Theater* (Vols. 1–4; facing-page ``nci <-> EN`` colonial dramas
   with speaker-turn alignment).
3. John Bierhorst *Cantares Mexicanos: Songs of the Aztecs* (1985; facing-page ``nci <-> EN``
   poetry with spread/stanza alignment).
"""

from __future__ import annotations

import re
from pathlib import Path

from tlahtolli.ingest.v16_sources import (
    EN_STOPWORDS as _EN_STOPWORDS,
)
from tlahtolli.ingest.v16_sources import (
    ES_STOPWORDS as _ES_STOPWORDS,
)
from tlahtolli.ingest.v16_sources import (
    stopword_ratio as _stopword_ratio,
)
from tlahtolli.ingest.v17_sources import is_strict_nahuatl as _is_strict_nahuatl
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.orthography import normalize_text
from tlahtolli.quality import has_ocr_garble
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

_WS_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"</?(?:u|i|b|em|strong|sup|sub|br)\b[^>]*>", re.I)
_SUP_NUM_RE = re.compile(r"<sup>[^<]{1,8}</sup>", re.I)
_UNICODE_SUP_RE = re.compile(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+")
_FOOTNOTE_START_RE = re.compile(
    r"^\s*\d{1,3}\.\s+(?:See|Cf\.|In |The |Seler|Molina|Garibay|Sahag)", re.I
)
_THEATER_HEADER_RE = re.compile(
    r"^(?:\d{1,3}\s*[—–\-]\s*DEATH AND LIFE.*|[A-Z][A-Z\s'\-]{4,}\s*[—–\-]\s*\d{1,3})$"
)
_BIERHORST_HEADER_RE = re.compile(
    r"^(?:THE TEXT IN NAHUATL AND ENGLISH|\*?Songs?\s+\d+.*|\*?folio\s+\d+v?\*?|"
    r"—?\s*\d{1,3}\s*—?|·\s*\d{1,3}\s*·)$",
    re.I,
)
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d{1,2}[\s\u2003\u3000]+")
_LINE_NUM_SUFFIX_RE = re.compile(r"[\s\u2003\u3000]+\d{1,2}\s*$")
_MD_DECOR_RE = re.compile(r"[*_`#]+")


def _load_sorted_traces(paths: list[Path]) -> list[OcrTraceRecord]:
    """Load and deduplicate OCR traces by ``page_number`` (keeping latest entry per page)."""
    by_page: dict[int, OcrTraceRecord] = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                tr = OcrTraceRecord.model_validate_json(line)
            except ValueError:
                continue
            by_page[tr.page_number] = tr
    return [by_page[k] for k in sorted(by_page)]


def _clean_ocr_prose(text: str) -> str:
    """Clean markdown/HTML tags, superscript footnote markers, and hyphenated line breaks."""
    text = _SUP_NUM_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _UNICODE_SUP_RE.sub("", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = _MD_DECOR_RE.sub("", text)
    return normalize_text(_WS_RE.sub(" ", text).strip())


def _strip_footnotes(lines: list[str], *, preserve_blank: bool = False) -> list[str]:
    """Drop numbered scholarly footnote apparatus at the bottom of a page."""
    kept: list[str] = []
    non_empty = 0
    in_footnotes = False
    for ln in lines:
        s = ln.strip()
        if not s:
            if preserve_blank and not in_footnotes:
                kept.append("")
            continue
        if re.fullmatch(r"\d{1,3}", s):
            continue
        if _FOOTNOTE_START_RE.match(s) or (re.match(r"^\d{1,3}\.\s+[A-Z]", s) and non_empty >= 2):
            in_footnotes = True
        if in_footnotes:
            continue
        kept.append(s)
        non_empty += 1
    return kept


# ---------------------------------------------------------------------------
# 1. Dibble & Anderson Florentine Codex (2-column EN | nci VLM OCR traces)
# ---------------------------------------------------------------------------


def parse_dibble_anderson_florentine_traces(
    traces_path: Path,
    *,
    book_tag: str = "b01",
) -> list[DatasetRecord]:
    """Parse Dibble & Anderson *Florentine Codex* VLM OCR traces into ``nci <-> EN`` pairs."""
    traces = _load_sorted_traces([traces_path])
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        f"Arthur J. O. Anderson & Charles E. Dibble — Florentine Codex ({book_tag}, "
        "Univ. of Utah Press; VLM OCR, research only)."
    )

    for tr in traces:
        raw = (tr.corrected_markdown or tr.raw_markdown).strip()
        if not raw or raw == "[blank]":
            continue
        if any(
            hdr in raw[:180].upper()
            for hdr in (
                "# CONTENTS",
                "# LIST OF ILLUSTRATIONS",
                "TABLE OF CONTENTS",
                "AFTER PASO Y TRONCOSO",
            )
        ):
            continue

        nah_parts: list[str] = []
        en_parts: list[str] = []

        # Case A: 2-column Markdown table "| English | Nahuatl |"
        if "| English | Nahuatl |" in raw or "| Nahuatl | English |" in raw:
            en_first = "| English | Nahuatl |" in raw
            for ln in raw.splitlines():
                if not ln.strip().startswith("|") or set(ln.strip()) <= {"|", "-", " ", ":"}:
                    continue
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if len(cells) < 2 or cells[0].lower() in {"english", "nahuatl"}:
                    continue
                c_en, c_nah = (cells[0], cells[1]) if en_first else (cells[1], cells[0])
                if c_en:
                    en_parts.append(c_en)
                if c_nah:
                    nah_parts.append(c_nah)
        else:
            # Case B: '---'-delimited blocks (EN block, NAH block, optional footnotes)
            blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n", raw) if b.strip()]
            for blk in blocks:
                lines = _strip_footnotes(blk.splitlines())
                cleaned = _clean_ocr_prose("\n".join(lines))
                if len(cleaned.split()) < 10:
                    continue
                en_r = _stopword_ratio(cleaned, _EN_STOPWORDS)
                es_r = _stopword_ratio(cleaned, _ES_STOPWORDS)
                if _is_strict_nahuatl(
                    cleaned, min_words=10, min_nah_density=0.22, max_en_ratio=0.14
                ):
                    nah_parts.append(cleaned)
                elif en_r >= 0.16 and es_r < 0.18:
                    en_parts.append(cleaned)

        nah_txt = _clean_ocr_prose(" ".join(nah_parts))
        en_txt = _clean_ocr_prose(" ".join(en_parts))
        if (
            not nah_txt
            or len(nah_txt.split()) < 10
            or has_ocr_garble(nah_txt)
            or not _is_strict_nahuatl(
                nah_txt, min_words=10, min_nah_density=0.22, max_en_ratio=0.14
            )
        ):
            continue
        k = nah_txt.lower()
        if k in seen:
            continue
        seen.add(k)

        if en_txt and len(en_txt.split()) >= 10 and not has_ocr_garble(en_txt):
            records.append(
                DatasetRecord(
                    doc_group=f"florentine_da_{book_tag}_p{tr.page_number // 5}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.EN,
                    src_text=nah_txt,
                    tgt_text=en_txt,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source=f"dibble_anderson_florentine_{book_tag}_en_nci",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
        else:
            records.append(
                DatasetRecord(
                    doc_group=f"florentine_da_{book_tag}_p{tr.page_number // 5}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=nah_txt,
                    tgt_text=None,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source=f"dibble_anderson_florentine_{book_tag}_en_nci",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 2. Sell & Burkhart Nahuatl Theater (facing-page nci <-> EN plays)
# ---------------------------------------------------------------------------


def _clean_theater_page(raw: str) -> str:
    lines: list[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            lines.append("")
            continue
        if _THEATER_HEADER_RE.match(s) or re.fullmatch(r"\d{1,3}", s):
            continue
        lines.append(s)
    lines = _strip_footnotes(lines, preserve_blank=True)
    return "\n".join(lines)


def parse_sell_burkhart_nahuatl_theater_traces(
    traces_path: Path,
    *,
    vol_tag: str = "v1",
) -> list[DatasetRecord]:
    """Parse Sell & Burkhart *Nahuatl Theater* facing-page VLM OCR traces (``nci <-> EN``)."""
    traces = _load_sorted_traces([traces_path])
    by_page = {t.page_number: t for t in traces}
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        f"Barry D. Sell & Louise M. Burkhart (eds.) — Nahuatl Theater {vol_tag.upper()} "
        "(Univ. of Oklahoma Press; VLM OCR, research only)."
    )

    for tr in traces:
        raw_nah = _clean_theater_page(tr.corrected_markdown or tr.raw_markdown)
        nah_flat = _clean_ocr_prose(raw_nah)
        if not _is_strict_nahuatl(
            nah_flat, min_words=12, min_nah_density=0.22, max_en_ratio=0.14, max_es_ratio=0.18
        ):
            continue

        # Facing English page is always the immediately following page (p + 1)
        en_tr = by_page.get(tr.page_number + 1)
        raw_en = (
            _clean_theater_page(en_tr.corrected_markdown or en_tr.raw_markdown) if en_tr else ""
        )
        en_flat = _clean_ocr_prose(raw_en)
        has_en = (
            bool(en_flat)
            and len(en_flat.split()) >= 12
            and _stopword_ratio(en_flat, _EN_STOPWORDS) >= 0.16
            and not has_ocr_garble(en_flat)
        )

        # Try paragraph/turn-level alignment if both pages have matching paragraph counts
        nah_paras = [_clean_ocr_prose(p) for p in re.split(r"\n\s*\n+", raw_nah) if p.strip()]
        en_paras = (
            [_clean_ocr_prose(p) for p in re.split(r"\n\s*\n+", raw_en) if p.strip()]
            if has_en
            else []
        )

        if has_en and len(nah_paras) == len(en_paras) and len(nah_paras) >= 2:
            pairs = list(zip(nah_paras, en_paras, strict=True))
        elif has_en:
            pairs = [(nah_flat, en_flat)]
        else:
            pairs = [(nah_flat, "")]

        for n_txt, e_txt in pairs:
            if (
                len(n_txt.split()) < 6
                or has_ocr_garble(n_txt)
                or not _is_strict_nahuatl(
                    n_txt, min_words=6, min_nah_density=0.20, max_en_ratio=0.18
                )
            ):
                continue
            k = n_txt.lower()
            if k in seen:
                continue
            seen.add(k)
            if e_txt and len(e_txt.split()) >= 6 and not has_ocr_garble(e_txt):
                records.append(
                    DatasetRecord(
                        doc_group=f"nahuatl_theater_{vol_tag}_p{tr.page_number // 6}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.EN,
                        src_text=n_txt,
                        tgt_text=e_txt,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.LITERARY,
                        source=f"sell_burkhart_nahuatl_theater_{vol_tag}_en_nci",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
            else:
                records.append(
                    DatasetRecord(
                        doc_group=f"nahuatl_theater_{vol_tag}_p{tr.page_number // 6}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=n_txt,
                        tgt_text=None,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.LITERARY,
                        source=f"sell_burkhart_nahuatl_theater_{vol_tag}_en_nci",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 3. John Bierhorst Cantares Mexicanos (1985, facing-page nci <-> EN poetry)
# ---------------------------------------------------------------------------


def _clean_bierhorst_page(raw: str) -> str:
    out_lines: list[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            out_lines.append("")
            continue
        if _BIERHORST_HEADER_RE.match(s):
            continue
        s = _LINE_NUM_PREFIX_RE.sub("", s)
        s = _LINE_NUM_SUFFIX_RE.sub("", s)
        if s and not re.fullmatch(r"\d{1,3}", s):
            out_lines.append(s)
    return "\n".join(out_lines)


def parse_bierhorst_cantares_traces(traces_paths: list[Path]) -> list[DatasetRecord]:
    """Parse Bierhorst (1985) *Cantares Mexicanos* facing-page VLM OCR traces (``nci <-> EN``)."""
    traces = _load_sorted_traces(traces_paths)
    by_page = {t.page_number: t for t in traces}
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "John Bierhorst (1985), Cantares Mexicanos: Songs of the Aztecs "
        "(Stanford Univ. Press; VLM OCR, research only)."
    )

    for tr in traces:
        raw_nah = _clean_bierhorst_page(tr.corrected_markdown or tr.raw_markdown)
        nah_flat = _clean_ocr_prose(raw_nah)
        if not _is_strict_nahuatl(
            nah_flat, min_words=10, min_nah_density=0.22, max_en_ratio=0.14, max_es_ratio=0.20
        ):
            continue

        en_tr = by_page.get(tr.page_number + 1)
        raw_en = (
            _clean_bierhorst_page(en_tr.corrected_markdown or en_tr.raw_markdown) if en_tr else ""
        )
        en_flat = _clean_ocr_prose(raw_en)
        has_en = (
            bool(en_flat)
            and len(en_flat.split()) >= 10
            and _stopword_ratio(en_flat, _EN_STOPWORDS) >= 0.16
            and not has_ocr_garble(en_flat)
        )

        # Stanza-level alignment when facing pages have matching stanza counts
        nah_stanzas = [
            _clean_ocr_prose(p)
            for p in re.split(r"\n\s*\n+", raw_nah)
            if len(_clean_ocr_prose(p).split()) >= 5
        ]
        en_stanzas = (
            [
                _clean_ocr_prose(p)
                for p in re.split(r"\n\s*\n+", raw_en)
                if len(_clean_ocr_prose(p).split()) >= 5
            ]
            if has_en
            else []
        )

        if has_en and len(nah_stanzas) == len(en_stanzas) and len(nah_stanzas) >= 2:
            pairs = list(zip(nah_stanzas, en_stanzas, strict=True))
        elif has_en:
            pairs = [(nah_flat, en_flat)]
        else:
            pairs = [(nah_flat, "")]

        for n_txt, e_txt in pairs:
            if (
                len(n_txt.split()) < 6
                or has_ocr_garble(n_txt)
                or not _is_strict_nahuatl(
                    n_txt, min_words=6, min_nah_density=0.20, max_en_ratio=0.16
                )
            ):
                continue
            k = n_txt.lower()
            if k in seen:
                continue
            seen.add(k)
            if e_txt and len(e_txt.split()) >= 6 and not has_ocr_garble(e_txt):
                records.append(
                    DatasetRecord(
                        doc_group=f"bierhorst_cantares_p{tr.page_number // 6}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.EN,
                        src_text=n_txt,
                        tgt_text=e_txt,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.LITERARY,
                        source="bierhorst_1985_cantares_mexicanos_en_nci",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
            else:
                records.append(
                    DatasetRecord(
                        doc_group=f"bierhorst_cantares_p{tr.page_number // 6}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=n_txt,
                        tgt_text=None,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.LITERARY,
                        source="bierhorst_1985_cantares_mexicanos_en_nci",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
    return records
