"""Ingestors for UNAM IIH open-access books & SIL Mexico (`totajtol.com`) dictionaries.

Every upstream source here carries non-commercial academic or copyright terms
(`DR © UNAM IIH, Se autoriza la reproducción sin fines lucrativos` or SIL `©`),
so every record is strictly tagged `CC-BY-NC-ND-4.0` or `NOASSERTION` (`RESEARCH_ONLY`)
and NEVER leaks into `--profile apache2` or `--profile open_share_alike`.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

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

_UNAM_FOOTER_RE = re.compile(
    r"(?:DR\s*©|D\.\s*R\.\s*©|Disponible en:|www\.historicas\.unam\.mx|"
    r"Universidad Nacional Autónoma de México|Instituto de Investigaciones Históricas|"
    r"Se autoriza la reproducción|Formato:\s*PDF|Publicado en línea:|ISBN\s)",
    re.IGNORECASE,
)

_THOUVENOT_HEAD_RE = re.compile(
    r"^(?P<head>[a-zA-ZāēīōñÑçÇ'-]+(?:\s+[a-zA-ZāēīōñÑçÇ'-]+){0,3}\??)"
    r"(?:,\s*(?P<val>ni[a-z, ]{0,18}|mo|tla|te|ne))?\s*:\s*(?P<gloss>.+)$"
)
_THOUVENOT_PRET_RE = re.compile(r"\bpret\.:\s*([a-zA-ZāēīōñÑçÇ'-]+)\.?[12]?")
_THOUVENOT_VEASE_RE = re.compile(r"\s*Véase:.*$")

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
        "cuando",
        "donde",
        "porque",
        "todo",
        "todos",
        "todas",
        "muy",
        "había",
        "están",
        "está",
        "cual",
        "quien",
    }
)
_WORD_RE = re.compile(r"[a-zA-Záéíóúñüāēīōâêîôãõç]+")


def _spanish_ratio(text: str) -> float:
    words = _WORD_RE.findall(text.lower())
    if not words:
        return 1.0
    hits = sum(1 for w in words if w in _SPANISH_STOPWORDS)
    return hits / len(words)


def parse_thouvenot_text(raw_text: str, *, letter_slug: str = "a") -> list[DatasetRecord]:
    """Parse extracted text from one UNAM IIH Marc Thouvenot A-Z dictionary PDF."""
    cleaned_lines: list[str] = []
    for raw_line in raw_text.replace("\xad", "").splitlines():
        s = raw_line.strip()
        if not s or len(s) <= 2 or s.isdigit():
            continue
        if _UNAM_FOOTER_RE.search(s):
            continue
        if re.fullmatch(r"[A-Z]", s):
            continue
        cleaned_lines.append(s)

    # Reconstruct multi-line entries (a new entry starts with `headword[, valence]: `)
    entries: list[str] = []
    for line in cleaned_lines:
        is_compound_header = bool(re.match(r"^[^:]+\+:", line))
        if (
            _THOUVENOT_HEAD_RE.match(line)
            and not line.startswith("pret.:")
            and not is_compound_header
        ):
            entries.append(line)
        elif entries and not is_compound_header:
            if entries[-1].endswith("-"):
                entries[-1] = entries[-1][:-1] + line
            else:
                entries[-1] = f"{entries[-1]} {line}"

    attribution = (
        "Marc Thouvenot & Javier Manríquez (2014), Diccionario náhuatl-español basado en "
        "los diccionarios de Alonso de Molina (UNAM IIH; non-commercial research only)."
    )
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        # Truncate embedded compound sub-entries (`head +: ...`) to keep headword clean
        entry_main = entry.split(" +:", 1)[0].strip()
        m = _THOUVENOT_HEAD_RE.match(entry_main)
        if not m:
            continue
        head = normalize_text(m.group("head")).strip()
        val = (m.group("val") or "").strip()
        gloss_raw = m.group("gloss").strip()

        morph_parts: list[str] = []
        if val:
            morph_parts.append(f"valence={val}")
        pret_m = _THOUVENOT_PRET_RE.search(gloss_raw)
        if pret_m:
            morph_parts.append(f"preterito={pret_m.group(1)}")
            gloss_raw = _THOUVENOT_PRET_RE.sub("", gloss_raw)

        gloss_raw = _THOUVENOT_VEASE_RE.sub("", gloss_raw)
        # Strip trailing Molina edition flags (`1`, `2`) after punctuation
        gloss_raw = re.sub(r"([.?;!])[12]\b", r"\1", gloss_raw)
        gloss_raw = re.sub(r"\s+", " ", gloss_raw).strip(" .;:")
        gloss = normalize_text(gloss_raw).strip()

        if len(head) < 2 or len(gloss) < 2 or gloss.lower() == head.lower():
            continue
        # Skip raw cross-references or truncated fragments
        if gloss.lower().startswith(("véase", "ídem", "lo mismo que")):
            continue
        key = (gloss.lower(), head.lower())
        if key in seen:
            continue
        seen.add(key)

        records.append(
            DatasetRecord(
                doc_group=f"unam_thouvenot_nci:{letter_slug}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=gloss[:320],
                tgt_text=head,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="unam_thouvenot_molina_nci",
                attribution=attribution,
                license=SpdxLicense.CC_BY_NC_ND_4_0,
                morph_gloss=" | ".join(morph_parts) if morph_parts else None,
            )
        )
    return records


def ingest_unam_thouvenot_dict_dir(dict_dir: Path) -> list[DatasetRecord]:
    """Ingest all 23 A-Z PDFs of Marc Thouvenot's UNAM IIH *Diccionario náhuatl-español*."""
    records: list[DatasetRecord] = []
    for pdf in sorted(dict_dir.glob("diccne_*.pdf")):
        letter = pdf.stem.replace("diccne_", "").lower()
        if not letter.isalpha():
            continue
        raw = subprocess.run(
            ["pdftotext", "-f", "2", str(pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        records.extend(parse_thouvenot_text(raw, letter_slug=letter))
    return records


_WOLG_HEAD_RE = re.compile(
    r"^(?P<head>[a-zA-Zâêîôûāēīōãõïüñ'-]{2,40}(?:,\s*[a-zA-Zâêîôûāēīōãõïüñ'-]{2,35})?)\s+"
    r"(?P<pos>(?:v\.\s*[it]\.|v\.\s*imp\.|v\.\s*refl\.|s\.|adj\.|adv\.|interj\.|pron\.|conj\.|prep\.|part\.))\s+"
    r"(?P<rest>.+)$"
)
_WOLG_TAIL_META_RE = re.compile(r"\s*(?:Véase:|Sinón\.:|Antón\.:|\[(?:pl|pos|fut|habla)\b).*$")


def parse_wolgemuth_mecayapan_text(raw_text: str) -> list[DatasetRecord]:
    """Parse Carl Wolgemuth's SIL Mecayapan (`nhx`) Nahuatl-Spanish dictionary text."""
    # Repair SIL PDF font encoding where glottal stop saltillo was mapped to '¬'
    fixed = raw_text.replace("¬", "'").replace("\xad", "")
    lines: list[str] = []
    for raw_line in fixed.splitlines():
        s = raw_line.strip()
        if not s or s.isdigit() or s == "NÁHUATL-ESPAÑOL" or s == "ESPAÑOL-NÁHUATL":
            continue
        lines.append(s)

    entries: list[str] = []
    for line in lines:
        if _WOLG_HEAD_RE.match(line):
            entries.append(line)
        elif entries:
            if entries[-1].endswith("-"):
                entries[-1] = entries[-1][:-1] + line
            else:
                entries[-1] = f"{entries[-1]} {line}"

    attribution = (
        "Joseph Carl Wolgemuth Walters et al. (2002), Diccionario náhuatl de los municipios "
        "de Mecayapan y Tatahuicapan de Juárez, Veracruz (SIL Mexico / totajtol.com; "
        "research only)."
    )
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    for idx, entry in enumerate(entries):
        m = _WOLG_HEAD_RE.match(entry)
        if not m:
            continue
        head = normalize_text(m.group("head")).strip()
        pos = re.sub(r"\s+", "", m.group("pos"))
        rest = _WOLG_TAIL_META_RE.sub("", m.group("rest")).strip()
        # Separate Spanish gloss from trailing capitalized Nahuatl example sentence
        # Glosses start lowercase/numbered (`1. blando ...` or `piojo Aticmatij ...`)
        ex_split = re.search(
            r"(?<=[a-zñáéíóú\)])\s+(?=[¡¿\"']?[A-ZÂÊÎÔĀĒĪŌ][a-zâêîôāēīōãõ'’-]{2,})",
            rest,
        )
        gloss_raw = rest[: ex_split.start()].strip() if ex_split else rest
        example_raw = rest[ex_split.start() :].strip() if ex_split else ""

        gloss = normalize_text(re.sub(r"\s+", " ", gloss_raw)).strip(" .;:")
        if len(head) >= 2 and len(gloss) >= 2 and gloss.lower() != head.lower():
            key = (gloss.lower(), head.lower())
            if key not in seen:
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"sil_wolgemuth_nhx:blk_{idx // 80:03d}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.ES,
                        tgt_lang=LanguageCode.NAH,
                        src_text=gloss[:260],
                        tgt_text=head,
                        variant=NahuatlVariant.NHX,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.DICTIONARY,
                        source="sil_wolgemuth_dict_nhx",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                        morph_gloss=f"pos={pos}",
                    )
                )

        # Also extract embedded `Nahuatl example. Spanish translation.` pairs!
        if example_raw:
            sents = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[¡¿\"']?[A-ZÁÉÍÓÚÂÊÎÔ])", example_raw)
            ]
            if len(sents) == 2:
                nah_ex = normalize_text(sents[0]).strip()
                es_ex = normalize_text(sents[1]).strip()
                if (
                    len(nah_ex) >= 12
                    and len(es_ex) >= 12
                    and _spanish_ratio(nah_ex) < 0.18
                    and _spanish_ratio(es_ex) >= 0.14
                ):
                    records.append(
                        DatasetRecord(
                            doc_group=f"sil_wolgemuth_nhx:ex_{idx // 80:03d}",
                            tier=Tier.PARALLEL_SILVER,
                            src_lang=LanguageCode.ES,
                            tgt_lang=LanguageCode.NAH,
                            src_text=es_ex,
                            tgt_text=nah_ex,
                            variant=NahuatlVariant.NHX,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.CONVERSATIONAL,
                            source="sil_wolgemuth_dict_nhx",
                            attribution=attribution,
                            license=SpdxLicense.UNKNOWN,
                            morph_gloss=f"headword={head} | pos={pos}",
                        )
                    )
    return records


def ingest_wolgemuth_mecayapan_dict(pdf_path: Path) -> list[DatasetRecord]:
    """Ingest SIL Wolgemuth's Mecayapan (`nhx`) dictionary PDF (Nahuatl-Spanish half, pp. 1-230)."""
    raw = subprocess.run(
        ["pdftotext", "-f", "1", "-l", "235", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    # Stop at the ESPAÑOL-NÁHUATL section if reached earlier
    es_start = raw.find("ESPAÑOL-NÁHUATL")
    if es_start != -1:
        raw = raw[:es_start]
    return parse_wolgemuth_mecayapan_text(raw)


_NUM_PARA_RE = re.compile(r"(?m)^\s*(?P<num>\d{1,3})\.\s+")


def extract_numbered_blocks(page_text: str) -> list[tuple[int, str]]:
    """Extract ordered `(paragraph_num, text)` blocks from a cleaned book page."""
    # Drop UNAM copyright footers & standalone page numbers
    kept_lines: list[str] = []
    for raw_line in page_text.splitlines():
        s = raw_line.strip()
        if not s or _UNAM_FOOTER_RE.search(s):
            continue
        if re.fullmatch(r"[—–\-]?\s*\d{1,4}\s*[—–\-]?", s):
            continue
        if s in ("IH", "-I", "AM", "UN", "DE PORFIRIO DÍAZ A ZAPATA"):
            continue
        kept_lines.append(s)

    joined = "\n".join(kept_lines)
    matches = list(_NUM_PARA_RE.finditer(joined))
    blocks: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        num = int(m.group("num"))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(joined)
        body = joined[start:end]
        # Fix line-wrap hyphens and collapse whitespace
        body = re.sub(r"-\n([a-zA-Záéíóúñāēīō])", r"\1", body)
        body = normalize_text(re.sub(r"\s+", " ", body)).strip()
        if len(body) >= 15:
            blocks.append((num, body))
    return blocks


def ingest_unam_numbered_bilingual_book(
    book_dir: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    domain: Domain = Domain.LITERARY,
    orthography: Orthography = Orthography.TRADITIONAL,
) -> list[DatasetRecord]:
    """Deterministically 1:1 align numbered paragraphs/stanzas in UNAM IIH facing-page books."""
    records: list[DatasetRecord] = []
    for pdf in sorted(book_dir.glob("*.pdf")):
        if any(
            skip in pdf.name.lower()
            for skip in ("introduccion", "prologo", "preliminar", "nota", "indice", "advertencia")
        ):
            continue
        raw = subprocess.run(
            ["pdftotext", "-f", "2", str(pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        nah_blocks: dict[int, str] = {}
        es_blocks: dict[int, str] = {}
        for page in raw.split("\x0c"):
            if len(page.strip()) < 60:
                continue
            for num, text in extract_numbered_blocks(page):
                # Classify each numbered paragraph individually (handles 2-up facing spreads!)
                if _spanish_ratio(text) >= 0.16:
                    es_blocks.setdefault(num, text)
                else:
                    nah_blocks.setdefault(num, text)

        slug = re.sub(r"[^a-z0-9]+", "_", pdf.stem.lower()).strip("_")[:48] or "chap"
        for num in sorted(nah_blocks.keys() & es_blocks.keys()):
            nah_txt = nah_blocks[num]
            es_txt = es_blocks[num]
            if _spanish_ratio(nah_txt) >= 0.22 or _spanish_ratio(es_txt) < 0.12:
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{slug}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_NC_ND_4_0,
                )
            )
    return records


def ingest_unam_facing_page_nah_mono(
    book_dir: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    domain: Domain = Domain.HISTORICAL,
    orthography: Orthography = Orthography.TRADITIONAL,
) -> list[DatasetRecord]:
    """Extract clean Nahuatl-side pages (`CPT_MONO`) from UNAM IIH facing-page books."""
    records: list[DatasetRecord] = []
    for pdf in sorted(book_dir.glob("*.pdf")):
        if any(
            skip in pdf.name.lower()
            for skip in (
                "introduccion",
                "prologo",
                "preliminar",
                "indice",
                "advertencia",
                "obras_citadas",
                "estudio",
                "bibliografia",
                "figuras",
            )
        ):
            continue
        raw = subprocess.run(
            ["pdftotext", "-f", "2", str(pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        slug = re.sub(r"[^a-z0-9]+", "_", pdf.stem.lower()).strip("_")[:48] or "chap"
        for page_idx, page in enumerate(raw.split("\x0c"), start=2):
            kept: list[str] = []
            for raw_line in page.splitlines():
                s = raw_line.strip()
                if not s or _UNAM_FOOTER_RE.search(s):
                    continue
                if re.fullmatch(r"[—–\-]?\s*\d{1,4}\s*[—–\-]?", s):
                    continue
                kept.append(s)
            body = "\n".join(kept)
            body = re.sub(r"-\n([a-zA-Záéíóúñāēīō])", r"\1", body)
            cleaned = normalize_text(re.sub(r"\s+", " ", body)).strip()
            if len(cleaned) < 120:
                continue
            # Strictly keep ONLY Nahuatl pages (reject Spanish translation & footnote pages)
            if _spanish_ratio(cleaned) > 0.13:
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{slug}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=cleaned[:3_500],
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_NC_ND_4_0,
                    morph_gloss=f"page={page_idx}",
                )
            )
    return records


_OCR_RUNNING_HEADER_RE = re.compile(
    r"^(?:INSTITUTO(?:\s+DE\s+INVESTIGACIONES\s+HISTÓRICAS)?|"
    r"DE\s+INVESTIGACIONES|HISTÓRICAS|"
    r"(?:\d+\s+)?DE\s+PORFIRIO\s+DÍAZ\s+A\s+ZAPATA|"
    r"Nican\s+ompehua\s+y\s+çaçanillatolli|"
    r"Rafael\s+Tena|"
    r"(?:\d+\s+)?EARL\s+BROCKWAY|"
    r"CANTARES\s+MEXICANOS(?:\s+[IVX]+)?|"
    r"MEMORIAL\s+BREVE.*|"
    r"TERCERA\s+RELACIÓN.*|"
    r"PRIMERA\s+RELACIÓN.*)$",
    re.IGNORECASE,
)
_FOLIO_TAG_RE = re.compile(r"\[f\.?\s*\d+[rv]?(?:\s*[-–]\s*\d+[rv]?)?\]", re.IGNORECASE)
_SUP_FOOTNOTE_RE = re.compile(r"<sup>[^<]*</sup>", re.IGNORECASE)
_MD_HTML_TAG_RE = re.compile(r"</?(?:u|i|b|sub|br\s*/?)>", re.IGNORECASE)
_OCR_NUM_HEAD_RE = re.compile(
    r"(?m)^\s*(?:#{1,4}\s*)?(?:\*{1,2})?(?P<num>\d{1,3})\\?\.(?:\*{1,2})?\s+(?P<rest>[^\n]+)"
)
_ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "with",
        "this",
        "from",
        "have",
        "they",
        "will",
        "would",
        "there",
        "their",
        "what",
        "about",
        "which",
        "when",
        "where",
        "who",
        "are",
        "was",
        "were",
        "not",
        "for",
        "you",
        "his",
        "her",
        "she",
        "him",
        "but",
        "our",
        "one",
        "all",
        "said",
        "then",
        "here",
        "into",
        "only",
    }
)


def _english_ratio(text: str) -> float:
    words = _WORD_RE.findall(text.lower())
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    return hits / len(words)


def _clean_ocr_markdown_page(raw_md: str) -> str:
    """Strip UNAM/book running headers, folio tags, and lightweight markdown markers."""
    if not raw_md or raw_md.strip() == "[blank]":
        return ""
    kept: list[str] = []
    for raw_line in raw_md.replace("\u2003", "  ").replace("\xad", "").splitlines():
        s = raw_line.strip()
        if not s or s in ("---", "***", "___"):
            continue
        if _UNAM_FOOTER_RE.search(s) or _OCR_RUNNING_HEADER_RE.match(s):
            continue
        if re.fullmatch(r"[—–\-]?\s*\d{1,4}\s*[—–\-]?", s):
            continue
        s = _FOLIO_TAG_RE.sub(" ", s)
        s = _SUP_FOOTNOTE_RE.sub("", s)
        s = _MD_HTML_TAG_RE.sub(" ", s)
        kept.append(s)
    joined = "\n".join(kept)
    return re.sub(r"[-–]\s*\n\s*([a-zA-Záéíóúñāēīōç])", r"\1", joined)


def _strip_inline_markdown(text: str) -> str:
    cleaned = re.sub(r"^#{1,6}\s+", "", text)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("*", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return normalize_text(cleaned).strip()


def parse_numbered_bilingual_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    domain: Domain = Domain.LITERARY,
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_NC_ND_4_0,
) -> list[DatasetRecord]:
    """Align numbered bilingual Nahuatl <-> Spanish sections from clean VLM OCR traces.

    Concatenates ordered pages per `source_pdf` so sections/fables spanning page breaks
    stay intact, classifies each numbered block by Spanish stopword ratio, and emits
    1:1 `ES -> NAH` `PARALLEL_SILVER` pairs.
    """
    by_pdf: dict[str, list[OcrTraceRecord]] = {}
    for tr in traces:
        by_pdf.setdefault(tr.source_pdf, []).append(tr)

    records: list[DatasetRecord] = []
    for pdf_name in sorted(by_pdf):
        ordered = sorted(by_pdf[pdf_name], key=lambda t: t.page_number)
        full_text = "\n\n".join(
            cleaned
            for t in ordered
            if (cleaned := _clean_ocr_markdown_page(t.corrected_markdown or t.raw_markdown))
        )
        matches = list(_OCR_NUM_HEAD_RE.finditer(full_text))
        nah_blocks: dict[int, str] = {}
        es_blocks: dict[int, str] = {}
        for idx, m in enumerate(matches):
            num = int(m.group("num"))
            start = m.start("rest")
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
            body = _strip_inline_markdown(full_text[start:end])
            # Strip trailing standalone footnote markers / editorial ellipses-only entries
            if len(body) < 18 or body.strip(" .[]") == "":
                continue
            if has_ocr_garble(body):
                continue
            ratio = _spanish_ratio(body)
            if ratio >= 0.16:
                if num not in es_blocks or len(body) > len(es_blocks[num]):
                    es_blocks[num] = body
            elif ratio < 0.15 and (num not in nah_blocks or len(body) > len(nah_blocks[num])):
                nah_blocks[num] = body

        slug = re.sub(r"[^a-z0-9]+", "_", Path(pdf_name).stem.lower()).strip("_")[:48] or "doc"
        for num in sorted(nah_blocks.keys() & es_blocks.keys()):
            nah_txt = nah_blocks[num]
            es_txt = es_blocks[num]
            if len(nah_txt) > 5_000 or len(es_txt) > 5_000:
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{slug}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"section={num}",
                )
            )
    return records


def _desegment_morphemes(text: str) -> str:
    """Collapse SIL grammatical morpheme hyphens (`ni-k-piy-a` -> `nikpiya`)."""
    collapsed = re.sub(
        r"(?<=[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōčš'’])-(?=[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōčš'’])", "", text
    )
    return normalize_text(re.sub(r"\s+", " ", collapsed)).strip()


def parse_brockway_interlinear_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str = "sil_brockway_1979_ncj",
    variant: NahuatlVariant = NahuatlVariant.NCJ,
    attribution: str = (
        "Earl Brockway (1979), North Puebla Nahuatl Grammar & Texts "
        "(SIL / Langacker Uto-Aztecan Grammatical Sketches; research only)."
    ),
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
) -> list[DatasetRecord]:
    """Parse North Puebla (`ncj`) <-> English + morphological gloss pairs from Brockway OCR."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    ordered = sorted(traces, key=lambda t: (t.source_pdf, t.page_number))

    def _add(en_raw: str, nah_seg_raw: str, gloss_raw: str | None, page_num: int) -> None:
        en_clean = _strip_inline_markdown(en_raw).strip(" \"'“”")
        nah_seg = _strip_inline_markdown(nah_seg_raw)
        nah_surf = _desegment_morphemes(nah_seg)
        if len(en_clean) < 6 or len(nah_surf) < 5:
            return
        if has_ocr_garble(en_clean) or has_ocr_garble(nah_surf):
            return
        if _english_ratio(nah_surf) >= 0.25:
            return
        key = (en_clean.lower(), nah_surf.lower())
        if key in seen:
            return
        seen.add(key)
        morph_parts = [f"seg={nah_seg}"] if "-" in nah_seg else []
        if gloss_raw:
            g = _strip_inline_markdown(gloss_raw)
            if g:
                morph_parts.append(f"igt={g}")
        records.append(
            DatasetRecord(
                doc_group=f"{source}:p_{page_num // 6:02d}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=en_clean,
                tgt_text=nah_surf,
                variant=variant,
                orthography=orthography,
                domain=Domain.EDUCATIONAL,
                source=source,
                attribution=attribution,
                license=license_spdx,
                morph_gloss=" | ".join(morph_parts) if morph_parts else None,
            )
        )

    for tr in ordered:
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        lines = raw.replace("\u2003", "  ").splitlines()
        for idx, raw_line in enumerate(lines):
            s = raw_line.strip()
            # Pattern 1: Markdown 2-column table row `| nah<br>*gloss* | *English.* |`
            if s.startswith("|") and s.endswith("|") and "---" not in s:
                cells = [c.strip() for c in s.strip("|").split("|")]
                if len(cells) == 2 and cells[0] and cells[1]:
                    parts = re.split(r"<br\s*/?>", cells[0], flags=re.IGNORECASE)
                    nah_seg = parts[0].strip()
                    igt = parts[1].strip() if len(parts) > 1 else None
                    en_txt = cells[1].strip()
                    if "*" in en_txt or _english_ratio(en_txt) >= 0.15:
                        _add(en_txt, nah_seg, igt, tr.page_number)
                continue
            # Pattern 2: Inline `nah-seg   *English translation.*` followed by `*IGT gloss*`
            m_inline = re.match(
                r"^(?P<nah>[a-zA-Zčš'’\-]+(?:\s+[a-zA-Zčš'’\-]+){1,14})\s{2,}\*(?P<en>[^*]{6,220})\*\s*$",
                s,
            )
            if m_inline:
                igt = None
                if idx + 1 < len(lines):
                    nxt = lines[idx + 1].strip()
                    if nxt.startswith("*") and nxt.endswith("*") and len(nxt) > 4:
                        igt = nxt
                _add(m_inline.group("en"), m_inline.group("nah"), igt, tr.page_number)
                continue
            # Pattern 3: Langacker/Sischo single-quoted `'English.'` inline or after 2-line IGT
            m_quote_inline = re.match(
                r"^(?P<nah>[a-zA-ZčšáéíóúÁÉÍÓÚ'’\[\]\-]+(?:\s+[a-zA-ZčšáéíóúÁÉÍÓÚ'’\[\]\-]+){1,16})"
                r"\s+'(?P<en>[^']{6,240})'\s*$",
                s,
            )
            if m_quote_inline:
                nah_raw = re.sub(r"[\[\]]", "", m_quote_inline.group("nah"))
                igt = lines[idx + 1].strip() if idx + 1 < len(lines) else None
                if igt and not ("-" in igt or ":" in igt):
                    igt = None
                _add(m_quote_inline.group("en"), nah_raw, igt, tr.page_number)
                continue
            if s.startswith("'") and s.endswith("'") and len(s) >= 10 and idx >= 2:
                prev_gloss = lines[idx - 1].strip()
                prev_nah = lines[idx - 2].strip()
                if "-" in prev_nah and ("-" in prev_gloss or ":" in prev_gloss):
                    nah_raw = re.sub(r"[\[\]]", "", prev_nah)
                    _add(s[1:-1], nah_raw, prev_gloss, tr.page_number)
    return records


def parse_generic_book_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    domain: Domain = Domain.LITERARY,
    orthography: Orthography = Orthography.UNKNOWN,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
    min_mono_chars: int = 55,
) -> list[DatasetRecord]:
    """Extract clean bilingual table pairs (`ES -> NAH`) & Nahuatl paragraphs from OCR traces."""
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    for tr in sorted(traces, key=lambda t: (t.source_pdf, t.page_number)):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", Path(tr.source_pdf).stem.lower()).strip("_")[:40] or "doc"
        doc_group = f"{source}:{slug}_{tr.page_number // 8:02d}"

        # Pass 1: Extract any 2-column bilingual markdown tables
        non_table_lines: list[str] = []
        for raw_line in raw.replace("\u2003", "  ").splitlines():
            s = raw_line.strip()
            if s.startswith("|") and s.endswith("|"):
                if "---" in s:
                    continue
                cells = [_strip_inline_markdown(c) for c in s.strip("|").split("|")]
                if len(cells) == 2 and len(cells[0]) >= 8 and len(cells[1]) >= 8:
                    if "___" in cells[0] or "___" in cells[1]:
                        continue
                    r0, r1 = _spanish_ratio(cells[0]), _spanish_ratio(cells[1])
                    es_c: str | None = None
                    nah_c: str | None = None
                    if r0 < 0.14 and r1 >= 0.14:
                        nah_c, es_c = cells[0], cells[1]
                    elif r1 < 0.14 and r0 >= 0.14:
                        es_c, nah_c = cells[0], cells[1]
                    if (
                        es_c
                        and nah_c
                        and not has_ocr_garble(es_c)
                        and not has_ocr_garble(nah_c)
                        and _english_ratio(nah_c) < 0.25
                    ):
                        key = (es_c.lower(), nah_c.lower())
                        if key not in seen_par:
                            seen_par.add(key)
                            records.append(
                                DatasetRecord(
                                    doc_group=doc_group,
                                    tier=Tier.PARALLEL_SILVER,
                                    src_lang=LanguageCode.ES,
                                    tgt_lang=LanguageCode.NAH,
                                    src_text=es_c,
                                    tgt_text=nah_c,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=domain,
                                    source=source,
                                    attribution=attribution,
                                    license=license_spdx,
                                    morph_gloss=f"page={tr.page_number}",
                                )
                            )
                continue
            non_table_lines.append(raw_line)

        # Pass 2: Extract clean Nahuatl monolingual paragraphs from remaining page text
        cleaned_page = _clean_ocr_markdown_page("\n".join(non_table_lines))
        for raw_para in re.split(r"\n{2,}", cleaned_page):
            para = _strip_inline_markdown(raw_para)
            if len(para) < min_mono_chars or len(para) > 4_000:
                continue
            if has_ocr_garble(para):
                continue
            if _spanish_ratio(para) > 0.13 or _english_ratio(para) > 0.18:
                continue
            # Reject bibliography / pure title-case proper-name lists
            words = _WORD_RE.findall(para)
            if len(words) < 8:
                continue
            low_key = para.lower()
            if low_key in seen_mono:
                continue
            seen_mono.add(low_key)
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=para,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"page={tr.page_number}",
                )
            )
    return records
