"""Deterministic parsers for Tlahtolli v1.5 archival & institutional sources.

Covers:
1. Getty Digital Florentine Codex (all 12 books of Bernardino de Sahagún's *Historia general*,
   Anderson & Dibble Nahuatl + English and López Austin & García Quintana Spanish JSON folios;
   research_all only).
2. Mexican SEP / DGEIIB *Fondo Editorial* born-digital living-variant PDFs:
   - *Biblioteca Escolar: Semilla de Palabras* bilingual storybooks (Guerrero ``ngu``, Puebla
     ``ncx``, Michoacán ``ncl``) — both same-page 2-column and facing-page bilingual layouts.
   - *Vocabulario básico Náhuatl-Español* (``mad_00049.pdf``) — headwords + ``Ejemplo:`` pairs.
   - Official primary textbooks & literature readers (Veracruz ``nlv``, Guerrero ``ngu``,
     Tehuacán ``nsu``, Norte de Puebla ``ncj``, Centro de Puebla ``ncx``, Huasteca ``nhe``).
"""

from __future__ import annotations

import html as html_lib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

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

_ES_STOPWORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "que",
        "y",
        "en",
        "un",
        "una",
        "por",
        "con",
        "para",
        "como",
        "pero",
        "sus",
        "al",
        "lo",
        "se",
        "su",
        "es",
        "son",
        "fue",
        "muy",
        "más",
        "todo",
        "todos",
        "esta",
        "este",
        "estos",
        "cuando",
        "donde",
        "porque",
        "también",
        "sobre",
        "entre",
        "sin",
        "hasta",
        "desde",
        "nos",
        "les",
        "hay",
        "había",
        "dijo",
        "entonces",
        "después",
        "antes",
        "aquí",
        "allá",
        "ahora",
        "siempre",
        "nunca",
        "ellos",
        "ellas",
        "nosotros",
        "usted",
        "quien",
        "cual",
        "mi",
        "mis",
        "tu",
        "tus",
        "niño",
        "niña",
        "escuela",
        "maestro",
        "lengua",
        "libro",
        "grado",
        "página",
        "texto",
        "escribe",
        "lee",
        "observa",
    }
)

_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÑáéíóúñüĀĒĪŌāēīō']+")
_SUP_RE = re.compile(r"<sup\b[^>]*>.*?</sup>", re.IGNORECASE | re.DOTALL)
_FOOTNOTE_BLOCK_RE = re.compile(
    r"<div\s+class=[\"']footnote[\"'][^>]*>.*$", re.IGNORECASE | re.DOTALL
)
_BLOCK_SPLIT_RE = re.compile(r"</(?:p|h[1-6]|li|div|blockquote)>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_INDESIGN_FOOTER_RE = re.compile(
    r"(?:^|\s)\S+\.indd\s+\d+.*$|^\d{2}/\d{2}/\d{2}\s+\d{1,2}:\d{2}.*$|"
    r"^Secretaría\s+de\s+Educación\s+Pública.*$|^Dirección\s+General\s+de\s+Educación.*$|"
    r"^ISBN\b.*$|^Primera\s+edición.*$|^Impreso\s+en\s+México.*$",
    re.IGNORECASE,
)
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-zÁÉÍÓÚÑáéíóúñü])-\n([a-záéíóúñü])")
_DGEIIB_VOCAB_ENTRY_RE = re.compile(
    r"^(?P<head>[a-zA-Záéíóúñü'\-]{2,40})\.\s+"
    r"(?:(?P<pos>(?:n|vb|adj|adv|pref|suf|pron|conj|prep|interj|f|m|pres|p|t|lit)\."
    r"(?:\s*[a-z]{1,4}\.)*)\s+)?(?P<gloss>.+)$"
)
_DGEIIB_EJEMPLO_RE = re.compile(r"\bEjemplo:\s*(.+)$", re.IGNORECASE)

_FC_BOOK_DOMAINS: dict[int, Domain] = {
    1: Domain.HISTORICAL,
    2: Domain.HISTORICAL,
    3: Domain.LITERARY,
    4: Domain.HISTORICAL,
    5: Domain.HISTORICAL,
    6: Domain.LITERARY,
    7: Domain.ENCYCLOPEDIC,
    8: Domain.HISTORICAL,
    9: Domain.HISTORICAL,
    10: Domain.ENCYCLOPEDIC,
    11: Domain.ENCYCLOPEDIC,
    12: Domain.HISTORICAL,
}


def _es_ratio(text: str) -> float:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return 0.0
    return sum(1 for w in words if w in _ES_STOPWORDS) / len(words)


def _html_to_paragraphs(raw_html: str) -> list[str]:
    """Convert Getty Florentine Codex folio HTML into clean plain-text paragraphs."""
    if not raw_html:
        return []
    cleaned = _FOOTNOTE_BLOCK_RE.sub("", raw_html)
    cleaned = _SUP_RE.sub("", cleaned)
    # Strip trailing Markdown-style footnote definitions if present
    cleaned = re.sub(
        r"<ol\s+class=[\"']footnotes[\"'][^>]*>.*</ol>", "", cleaned, flags=re.I | re.S
    )
    out: list[str] = []
    for chunk in _BLOCK_SPLIT_RE.split(cleaned):
        txt = _TAG_RE.sub(" ", chunk)
        txt = html_lib.unescape(txt)
        txt = re.sub(r"\s+", " ", txt)
        txt = normalize_text(txt).strip()
        if len(txt) >= 12 and not has_ocr_garble(txt):
            out.append(txt)
    return out


def parse_florentine_codex_folio_dict(data: dict[str, object]) -> list[DatasetRecord]:
    """Parse one Getty Digital Florentine Codex folio JSON dict into parallel & mono records.

    - Aligns ``nahuatl transcription`` (Anderson & Dibble) with ``nahuatl translation``
      (Anderson & Dibble English) -> ``Tier.PARALLEL_GOLD`` (``EN -> nci``).
    - Also aligns with ``spanish transcription`` (López Austin & García Quintana) at folio level
      when paragraph counts match cleanly -> ``Tier.PARALLEL_SILVER`` (``ES -> nci``).
    - Emits clean Nahuatl folio text as ``CPT_MONO`` when no parallel translation is present.
    """
    book_num_raw = data.get("book_number")
    try:
        book_num = int(str(book_num_raw))
    except ValueError:
        book_num = 0
    folio = str(data.get("folio") or "unknown").strip()
    texts = data.get("texts")
    if not isinstance(texts, dict):
        return []

    nah_html = ""
    en_html = ""
    es_html = ""

    for item in texts.get("nahuatl_col", []) or []:
        if not isinstance(item, dict):
            continue
        t_type = str(item.get("type") or "").lower()
        body = str(item.get("html") or item.get("markdown") or "")
        if t_type == "transcription" and len(body) > len(nah_html):
            nah_html = body
        elif t_type == "translation" and len(body) > len(en_html):
            en_html = body

    for item in texts.get("spanish_col", []) or []:
        if not isinstance(item, dict):
            continue
        t_type = str(item.get("type") or "").lower()
        body = str(item.get("html") or item.get("markdown") or "")
        if t_type == "transcription" and len(body) > len(es_html):
            es_html = body

    nah_paras = _html_to_paragraphs(nah_html)
    if not nah_paras:
        return []

    en_paras = _html_to_paragraphs(en_html)
    es_paras = _html_to_paragraphs(es_html)
    domain = _FC_BOOK_DOMAINS.get(book_num, Domain.HISTORICAL)
    doc_group = f"florentine_codex:b{book_num:02d}_f{folio}"
    attribution = (
        f"Bernardino de Sahagún, Digital Florentine Codex Book {book_num} f.{folio} "
        "(Anderson & Dibble; López Austin & García Quintana via Getty Research Institute; "
        "research only)."
    )

    records: list[DatasetRecord] = []
    emitted_parallel = False

    # 1. Nahuatl <-> English (Anderson & Dibble direct translation of the Nahuatl column)
    if en_paras:
        if len(nah_paras) == len(en_paras):
            for idx, (np, ep) in enumerate(zip(nah_paras, en_paras, strict=True)):
                if len(np) < 18 or len(ep) < 18:
                    continue
                emitted_parallel = True
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.EN,
                        tgt_lang=LanguageCode.NAH,
                        src_text=ep[:3_500],
                        tgt_text=np[:3_500],
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=domain,
                        source="getty_florentine_codex_nci",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                        morph_gloss=f"book={book_num}|folio={folio}|p={idx}",
                    )
                )
        else:
            nah_join = " ".join(nah_paras)[:3_500]
            en_join = " ".join(en_paras)[:3_500]
            ratio = len(nah_join) / max(1, len(en_join))
            if len(nah_join) >= 30 and 0.25 <= ratio <= 3.5:
                emitted_parallel = True
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.EN,
                        tgt_lang=LanguageCode.NAH,
                        src_text=en_join,
                        tgt_text=nah_join,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=domain,
                        source="getty_florentine_codex_nci",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                        morph_gloss=f"book={book_num}|folio={folio}|full_folio",
                    )
                )

    # 2. Nahuatl <-> Spanish (Sahagún's parallel Spanish column; silver since often paraphrase)
    if es_paras:
        nah_join = " ".join(nah_paras)[:3_500]
        es_join = " ".join(es_paras)[:3_500]
        ratio = len(nah_join) / max(1, len(es_join))
        if len(nah_join) >= 35 and len(es_join) >= 35 and 0.3 <= ratio <= 3.2:
            emitted_parallel = True
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_join,
                    tgt_text=nah_join,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=domain,
                    source="getty_florentine_codex_nci",
                    attribution=attribution,
                    license=SpdxLicense.UNKNOWN,
                    morph_gloss=f"book={book_num}|folio={folio}|spanish_col",
                )
            )

    if not emitted_parallel:
        nah_join = " ".join(nah_paras)[:3_500]
        if len(nah_join) >= 40:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=nah_join,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=domain,
                    source="getty_florentine_codex_nci",
                    attribution=attribution,
                    license=SpdxLicense.UNKNOWN,
                    morph_gloss=f"book={book_num}|folio={folio}",
                )
            )

    return records


def parse_florentine_codex_dir(json_dir: Path) -> list[DatasetRecord]:
    """Parse all saved Getty Digital Florentine Codex folio JSON files in ``json_dir``."""
    records: list[DatasetRecord] = []
    for path in sorted(json_dir.glob("book_*_folio_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            records.extend(parse_florentine_codex_folio_dict(data))
    return records


def _clean_dgeiib_page_text(raw: str) -> str:
    txt = _HYPHEN_WRAP_RE.sub(r"\1\2", raw)
    kept: list[str] = []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.isdigit() or _INDESIGN_FOOTER_RE.search(s):
            continue
        if re.match(r"^(?:Escuela|Zona\s+Escolar|Autor:|Ilustraci|Compilad)", s, re.IGNORECASE):
            continue
        kept.append(s)
    joined = re.sub(r"\s+", " ", " ".join(kept))
    return normalize_text(joined).strip()


def parse_dgeiib_semillas_pdf(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    orthography: Orthography = Orthography.INALI,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse a DGEIIB *Semilla de Palabras* bilingual storybook PDF (`ngu`, `ncx`, `ncl`).

    Detects both same-page 2-column bilingual stories (via ``pdftohtml -xml -i``) and
    facing-page bilingual stories (Spanish page followed by Nahuatl page), falling back to
    clean ``CPT_MONO`` for unmatched Nahuatl story pages.
    """
    proc = subprocess.run(
        ["pdftohtml", "-xml", "-i", "-stdout", str(pdf_path)],
        capture_output=True,
        check=True,
    )
    root = ET.fromstring(proc.stdout)
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    page_cols: list[tuple[int, str, str, str]] = []  # (pg_num, left_txt, right_txt, full_txt)
    for page_el in root.findall("page"):
        pg = int(page_el.attrib.get("number", "0"))
        if pg < 6:
            continue
        width = int(page_el.attrib.get("width", "700"))
        height = int(page_el.attrib.get("height", "900"))
        mid_x = int(width * 0.48)

        left_items: list[tuple[int, int, str]] = []
        right_items: list[tuple[int, int, str]] = []
        all_items: list[tuple[int, int, str]] = []
        for t_el in page_el.findall("text"):
            top = int(t_el.attrib.get("top", "0"))
            left = int(t_el.attrib.get("left", "0"))
            if top > int(height * 0.90):
                continue
            txt = "".join(t_el.itertext()).strip()
            if not txt or txt.isdigit() or _INDESIGN_FOOTER_RE.search(txt):
                continue
            all_items.append((top // 6, left, txt))
            if left < mid_x:
                left_items.append((top // 6, left, txt))
            else:
                right_items.append((top // 6, left, txt))

        left_items.sort()
        right_items.sort()
        all_items.sort()
        left_txt = _clean_dgeiib_page_text("\n".join(x[2] for x in left_items))
        right_txt = _clean_dgeiib_page_text("\n".join(x[2] for x in right_items))
        full_txt = _clean_dgeiib_page_text("\n".join(x[2] for x in all_items))
        # Skip Table of Contents pages
        if "índice" in full_txt.lower()[:40] or "teuipantlajkuilol" in full_txt.lower()[:80]:
            continue
        page_cols.append((pg, left_txt, right_txt, full_txt))

    used_pages: set[int] = set()

    # Pass 1: Same-page 2-column bilingual stories
    for pg, left_txt, right_txt, _full in page_cols:
        if len(left_txt) < 40 or len(right_txt) < 40:
            continue
        if has_ocr_garble(left_txt) or has_ocr_garble(right_txt):
            continue
        l_es = _es_ratio(left_txt)
        r_es = _es_ratio(right_txt)
        if l_es >= 0.24 and r_es <= 0.14:
            es_txt, nah_txt = left_txt, right_txt
        elif r_es >= 0.24 and l_es <= 0.14:
            nah_txt, es_txt = left_txt, right_txt
        else:
            continue
        ratio = len(nah_txt) / max(1, len(es_txt))
        if not (0.35 <= ratio <= 2.8):
            continue
        used_pages.add(pg)
        key = (es_txt.lower()[:120], nah_txt.lower()[:120])
        if key not in seen_par:
            seen_par.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:p{pg:03d}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt[:3_000],
                    tgt_text=nah_txt[:3_000],
                    variant=variant,
                    orthography=orthography,
                    domain=Domain.LITERARY,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"page={pg}|layout=two_col",
                )
            )

    # Pass 2: Facing-page bilingual stories (page pg Spanish, page pg+1 Nahuatl, or vice versa)
    by_pg = {pg: full for pg, _l, _r, full in page_cols}
    for pg, _l, _r, full_a in page_cols:
        if pg in used_pages or (pg + 1) in used_pages or (pg + 1) not in by_pg:
            continue
        full_b = by_pg[pg + 1]
        if len(full_a) < 45 or len(full_b) < 45:
            continue
        if has_ocr_garble(full_a) or has_ocr_garble(full_b):
            continue
        a_es = _es_ratio(full_a)
        b_es = _es_ratio(full_b)
        if a_es >= 0.25 and b_es <= 0.14:
            es_txt, nah_txt = full_a, full_b
        elif b_es >= 0.25 and a_es <= 0.14:
            nah_txt, es_txt = full_a, full_b
        else:
            continue
        ratio = len(nah_txt) / max(1, len(es_txt))
        if not (0.30 <= ratio <= 3.0):
            continue
        used_pages.add(pg)
        used_pages.add(pg + 1)
        key = (es_txt.lower()[:120], nah_txt.lower()[:120])
        if key not in seen_par:
            seen_par.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:p{pg:03d}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt[:3_000],
                    tgt_text=nah_txt[:3_000],
                    variant=variant,
                    orthography=orthography,
                    domain=Domain.LITERARY,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"pages={pg}-{pg + 1}|layout=facing",
                )
            )

    # Pass 3: Remaining clean monolingual Nahuatl story pages
    for pg, _l, _r, full in page_cols:
        if pg in used_pages or len(full) < 60 or has_ocr_garble(full):
            continue
        if _es_ratio(full) > 0.14:
            continue
        low = full.lower()[:120]
        if low in seen_mono:
            continue
        seen_mono.add(low)
        records.append(
            DatasetRecord(
                doc_group=f"{source}:p{pg:03d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=full[:3_000],
                variant=variant,
                orthography=orthography,
                domain=Domain.LITERARY,
                source=source,
                attribution=attribution,
                license=license_spdx,
            )
        )
    return records


def parse_dgeiib_vocabulario_pdf(
    pdf_path: Path,
    *,
    source: str = "sep_dgeiib_vocabulario_basico",
    variant: NahuatlVariant = NahuatlVariant.UNKNOWN,
    attribution: str = (
        "SEP / DGEIIB, Vocabulario básico Náhuatl-Español (Fondo Editorial; research only)."
    ),
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse DGEIIB *Vocabulario básico Náhuatl-Español* (`mad_00049.pdf`) into lex + examples."""
    raw = subprocess.run(
        ["pdftotext", "-f", "12", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return parse_dgeiib_vocabulario_text(
        raw,
        source=source,
        variant=variant,
        attribution=attribution,
        license_spdx=license_spdx,
    )


def parse_dgeiib_vocabulario_text(
    raw: str,
    *,
    source: str = "sep_dgeiib_vocabulario_basico",
    variant: NahuatlVariant = NahuatlVariant.UNKNOWN,
    attribution: str = (
        "SEP / DGEIIB, Vocabulario básico Náhuatl-Español (Fondo Editorial; research only)."
    ),
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse extracted text of DGEIIB *Vocabulario básico Náhuatl-Español*."""
    # Rejoin continuation lines into entry blocks
    entries: list[str] = []
    for raw_line in raw.splitlines():
        s = raw_line.strip()
        if not s or len(s) <= 2 or s.isdigit() or _INDESIGN_FOOTER_RE.search(s):
            continue
        if _DGEIIB_VOCAB_ENTRY_RE.match(s) and not raw_line.startswith(("\t", "  ")):
            entries.append(s)
        elif entries:
            entries[-1] = f"{entries[-1]} {s}"

    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str]] = set()
    seen_ex: set[tuple[str, str]] = set()

    for idx, entry in enumerate(entries):
        flat = normalize_text(re.sub(r"\s+", " ", entry)).strip()
        m = _DGEIIB_VOCAB_ENTRY_RE.match(flat)
        if not m:
            continue
        head = m.group("head").strip()
        pos = (m.group("pos") or "").strip()
        rest = m.group("gloss").strip()
        if not head or len(rest) < 2 or has_ocr_garble(head) or has_ocr_garble(rest):
            continue

        # Split optional `Ejemplo: <nahuatl>, <español>.`
        m_ej = _DGEIIB_EJEMPLO_RE.search(rest)
        gloss = rest[: m_ej.start()].strip(" .;") if m_ej else rest.strip(" .;")
        if 2 <= len(gloss) <= 200:
            lkey = (gloss.lower(), head.lower())
            if lkey not in seen_lex:
                seen_lex.add(lkey)
                records.append(
                    DatasetRecord(
                        doc_group=f"{source}:lex_{idx // 25:03d}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.ES,
                        tgt_lang=LanguageCode.NAH,
                        src_text=gloss,
                        tgt_text=head,
                        variant=variant,
                        orthography=Orthography.INALI,
                        domain=Domain.DICTIONARY,
                        source=source,
                        attribution=attribution,
                        license=license_spdx,
                        morph_gloss=f"pos={pos}" if pos else None,
                    )
                )

        if m_ej:
            ej_body = m_ej.group(1).strip().rstrip(".")
            # Strip trailing "También se dice: ..."
            ej_body = re.split(r"\.\s*También\s+se\s+dice:", ej_body, maxsplit=1)[0].strip()
            if "," in ej_body:
                nah_ex, es_ex = ej_body.split(",", 1)
                nah_ex = nah_ex.strip(" .;")
                es_ex = es_ex.strip(" .;")
                if (
                    len(nah_ex.split()) >= 2
                    and len(es_ex.split()) >= 2
                    and len(nah_ex) >= 6
                    and len(es_ex) >= 6
                    and _es_ratio(nah_ex) <= 0.30
                    and _es_ratio(es_ex) >= 0.15
                ):
                    ekey = (es_ex.lower(), nah_ex.lower())
                    if ekey not in seen_ex:
                        seen_ex.add(ekey)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source}:ex_{idx // 25:03d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es_ex,
                                tgt_text=nah_ex,
                                variant=variant,
                                orthography=Orthography.INALI,
                                domain=Domain.CONVERSATIONAL,
                                source=source,
                                attribution=attribution,
                                license=license_spdx,
                                morph_gloss=f"headword={head}",
                            )
                        )
    return records


def parse_dgeiib_textbook_pdf(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    domain: Domain = Domain.EDUCATIONAL,
    orthography: Orthography = Orthography.INALI,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Extract clean living-variant Nahuatl passages from a DGEIIB SEP textbook/reader PDF."""
    raw = subprocess.run(
        ["pdftotext", "-f", "6", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    for page_idx, page in enumerate(raw.split("\x0c"), start=6):
        cleaned = _clean_dgeiib_page_text(page)
        if len(cleaned) < 80 or len(cleaned.split()) < 12 or has_ocr_garble(cleaned):
            continue
        # Strictly reject Spanish editorial / teacher-guide / copyright pages
        if _es_ratio(cleaned) > 0.14:
            continue
        low = cleaned.lower()[:120]
        if low in seen:
            continue
        seen.add(low)
        records.append(
            DatasetRecord(
                doc_group=f"{source}:p{page_idx // 5:03d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=cleaned[:3_500],
                variant=variant,
                orthography=orthography,
                domain=domain,
                source=source,
                attribution=attribution,
                license=license_spdx,
                morph_gloss=f"page={page_idx}",
            )
        )
    return records


_XOCHI_ENTRY_START_RE = re.compile(
    r"^(?P<head>[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ,\s'\-]{1,65}?)\s+"
    r"(?P<pos>(?:s|v|adj|adv|pron|prep|conj|interj|cont|part|suf|pref|dem|num|véa)"
    r"(?:\.?\s*[a-z0-9,]{0,12})*)\s*[–—-]\s*(?P<rest>.*)$"
)
_XOCHI_EJ_RE = re.compile(r"\bEj\.\s*(?P<ej>.+?)(?=\s+(?:R\.|Sin\.|Dícese|Var\.)|$)")
_XOCHI_ROOT_RE = re.compile(r"\bR\.\s*([^.]+)")
_XOCHI_TRAIL_META_RE = re.compile(r"\s+(?:R\.|Sin\.|Dícese|Var\.|V\.).*$")


def parse_xochitlahtolli_zongolica_text(
    raw: str,
    *,
    source: str = "xochitlahtolli_zongolica_nlv",
    attribution: str = (
        "Eutiquio Gerónimo Sánchez, Andrés Hasler Hangert et al., "
        "Xochitlahtolli / Tlahtolnechikolli: Diccionario nawatl moderno - español "
        "de la Sierra de Zongolica, Ver. (nlv; research only)."
    ),
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse Xochitlahtolli Sierra de Zongolica (`nlv`) dictionary into lex + `Ej.` pairs."""
    # Rejoin wrapped dictionary entry lines
    entries: list[str] = []
    for raw_line in raw.splitlines():
        s = raw_line.strip()
        if not s or s.isdigit() or len(s) <= 2:
            continue
        if _XOCHI_ENTRY_START_RE.match(s):
            entries.append(s)
        elif re.match(r"^[A-ZÁÉÍÓÚÑ]{2,}\s+véa\.", s):
            continue
        elif entries:
            entries[-1] = f"{entries[-1]} {s}"

    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str]] = set()
    seen_ex: set[tuple[str, str]] = set()

    for idx, entry in enumerate(entries):
        flat = normalize_text(re.sub(r"\s+", " ", entry)).strip()
        m = _XOCHI_ENTRY_START_RE.match(flat)
        if not m:
            continue
        raw_head = m.group("head").strip(" ,.;")
        pos = m.group("pos").strip(" ,.;")
        rest = m.group("rest").strip()
        if pos.lower().startswith("véa") or not rest:
            continue
        head_lower = raw_head.lower()
        if len(head_lower) < 2 or has_ocr_garble(head_lower) or has_ocr_garble(rest):
            continue

        root_m = _XOCHI_ROOT_RE.search(rest)
        morph_parts = [f"pos={pos}"]
        if root_m:
            morph_parts.append(f"roots={root_m.group(1).strip()}")

        ej_m = _XOCHI_EJ_RE.search(rest)
        gloss_raw = rest[: ej_m.start()] if ej_m else rest
        gloss = _XOCHI_TRAIL_META_RE.sub("", gloss_raw).strip(" .;:–—-")
        if 2 <= len(gloss) <= 240:
            lkey = (gloss.lower(), head_lower)
            if lkey not in seen_lex:
                seen_lex.add(lkey)
                records.append(
                    DatasetRecord(
                        doc_group=f"{source}:lex_{idx // 25:03d}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.ES,
                        tgt_lang=LanguageCode.NAH,
                        src_text=gloss,
                        tgt_text=head_lower,
                        variant=NahuatlVariant.NLV,
                        orthography=Orthography.INALI,
                        domain=Domain.DICTIONARY,
                        source=source,
                        attribution=attribution,
                        license=license_spdx,
                        morph_gloss=" | ".join(morph_parts),
                    )
                )

        if ej_m:
            ej_txt = ej_m.group("ej").strip(" .;")
            # Handle semicolon-separated examples: `a – es_a; b – es_b`
            for sub_ej in ej_txt.split(";"):
                parts = re.split(r"\s+[–—-]\s+", sub_ej.strip(), maxsplit=1)
                if len(parts) != 2:
                    continue
                nah_ex = parts[0].strip(" .;")
                es_ex = parts[1].strip(" .;")
                if (
                    4 <= len(nah_ex) <= 180
                    and 4 <= len(es_ex) <= 220
                    and not has_ocr_garble(nah_ex)
                    and not has_ocr_garble(es_ex)
                ):
                    ekey = (es_ex.lower(), nah_ex.lower())
                    if ekey not in seen_ex:
                        seen_ex.add(ekey)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source}:ex_{idx // 25:03d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es_ex,
                                tgt_text=nah_ex,
                                variant=NahuatlVariant.NLV,
                                orthography=Orthography.INALI,
                                domain=Domain.CONVERSATIONAL,
                                source=source,
                                attribution=attribution,
                                license=license_spdx,
                                morph_gloss=f"headword={head_lower}",
                            )
                        )
    return records


def parse_xochitlahtolli_zongolica_pdf(
    pdf_path: Path,
    *,
    source: str = "xochitlahtolli_zongolica_nlv",
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse the born-digital Xochitlahtolli Sierra de Zongolica (`nlv`) PDF dictionary."""
    raw = subprocess.run(
        ["pdftotext", "-f", "16", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return parse_xochitlahtolli_zongolica_text(raw, source=source, license_spdx=license_spdx)
