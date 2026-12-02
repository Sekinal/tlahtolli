"""Deterministic parsers for Tlahtolli v1.4 living-variant & archival sources.

Covers:
1. Born-digital SIL Mexico bilingual dictionaries via Poppler ``pdftohtml -xml -i``
   (North Puebla ``ncj`` 2nd ed. & Michoacán ``ncl``): extracts both Tier B lexical entries
   AND Tier A ``PARALLEL_GOLD`` human-written example sentence pairs.
2. Mozilla Data Collective Transcriber (``.trs`` XML) spoken-language tarballs
   (Zacatlán-Tepetzintla ``nhi`` & Tequila-Zongolica ``nlv``, CC-BY-ND-4.0 -> research_all only).
3. UNAM *Tlalocan* born-digital numbered parallel narratives (``(1)...(N)`` blocks for
   Durango Mexicanero ``nln``, Central Puebla ``ncx``, Eastern Huasteca ``nhe``, and
   Morelos ``nhm`` interlinear narratives).
"""

from __future__ import annotations

import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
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
    }
)

_EN_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "to",
        "in",
        "is",
        "was",
        "that",
        "for",
        "with",
        "as",
        "his",
        "her",
        "they",
        "from",
        "were",
        "when",
        "there",
        "then",
        "said",
        "this",
        "have",
        "had",
        "not",
        "but",
        "you",
        "are",
        "one",
        "all",
        "about",
        "into",
        "their",
        "she",
        "him",
        "them",
        "out",
        "what",
    }
)

_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÑáéíóúñüĀĒĪŌāēīōʃ']+")
_SIL_POS_RE = re.compile(
    r"^(?:s|vi|vt|vr|v|adj|adv|prep|conj|pron|interj|part|suf|pref|num|dem|art|f|m|pl|pos|loc)"
    r"(?:\s+[a-z]{1,4})*\.?$",
    re.IGNORECASE,
)
_SIL_HEADER_NOISE_RE = re.compile(
    r"^(?:NÁHUATL\s*[—–-]\s*ESPAÑOL|ESPAÑOL\s*[—–-]\s*NÁHUATL|"
    r"Diccionario\s+del\s+náhuatl.*|DICCIONARIO\s+NÁHUATL.*|\d{1,4})$",
    re.IGNORECASE,
)
_SIL_CROSSREF_RE = re.compile(r"\b(?:Véase|V\.|Sinón\.|Var\.)\b.*$", re.IGNORECASE)
_SIL_BRACKET_NOTE_RE = re.compile(r"\[[^\]]*\]")
_TRS_CODESWITCH_RE = re.compile(r"\*+([^*\n]+?)\*+")
_TRS_STUB_RE = re.compile(r"\b[A-Za-zÁÉÍÓÚÑáéíóúñü:']+\.\.\.,?")
_NUMBERED_MARKER_RE = re.compile(r"\((\d{1,4})\)\s+")
_TLALOCAN_FOOTER_RE = re.compile(
    r"(?:vol\.\s*[ivxlcdm]+.*?e-issn\s*[\d-]+|Tlalocan\s+Revista\s+de\s+fuentes.*|"
    r"https?://doi\.org/\S+)",
    re.IGNORECASE,
)
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-zÁÉÍÓÚÑáéíóúñü])-\s+([a-záčéíóúñü])")


def _stopword_ratio(text: str, stopwords: frozenset[str]) -> float:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return 0.0
    return sum(1 for w in words if w in stopwords) / len(words)


@dataclass
class _StyledSpan:
    text: str
    bold: bool
    italic: bool
    left: int
    top: int
    col: int


def _extract_pdf_styled_spans(pdf_path: Path, first_page: int, last_page: int) -> list[_StyledSpan]:
    """Run ``pdftohtml -xml -i`` and return column-ordered styled text spans."""
    proc = subprocess.run(
        [
            "pdftohtml",
            "-xml",
            "-i",
            "-f",
            str(first_page),
            "-l",
            str(last_page),
            "-stdout",
            str(pdf_path),
        ],
        capture_output=True,
        check=True,
    )
    xml_bytes = proc.stdout
    root = ET.fromstring(xml_bytes)
    spans: list[_StyledSpan] = []

    for page_el in root.findall("page"):
        width = int(page_el.attrib.get("width", "700"))
        height = int(page_el.attrib.get("height", "950"))
        mid_x = int(width * 0.48)
        fonts: dict[str, tuple[bool, bool]] = {}
        for fs in page_el.findall("fontspec"):
            fid = fs.attrib.get("id", "")
            fam = fs.attrib.get("family", "")
            fonts[fid] = ("Bold" in fam, "Italic" in fam or "Oblique" in fam)

        page_spans: list[_StyledSpan] = []
        for t_el in page_el.findall("text"):
            top = int(t_el.attrib.get("top", "0"))
            left = int(t_el.attrib.get("left", "0"))
            # Skip running page headers / footers
            if top < int(height * 0.065) or top > int(height * 0.935):
                continue
            raw_txt = "".join(t_el.itertext())
            if not raw_txt or not raw_txt.strip():
                continue
            if _SIL_HEADER_NOISE_RE.match(raw_txt.strip()):
                continue
            fid = t_el.attrib.get("font", "")
            is_bold, is_italic = fonts.get(fid, (False, False))
            if t_el.find("b") is not None:
                is_bold = True
            if t_el.find("i") is not None:
                is_italic = True
            col = 0 if left < mid_x else 1
            page_spans.append(
                _StyledSpan(
                    text=raw_txt,
                    bold=is_bold,
                    italic=is_italic,
                    left=left,
                    top=top,
                    col=col,
                )
            )
        # Sort by column, then vertical band (tolerance 4px), then horizontal left
        page_spans.sort(key=lambda s: (s.col, s.top // 5, s.left))
        spans.extend(page_spans)
    return spans


def _clean_sil_text(text: str) -> str:
    txt = _HYPHEN_WRAP_RE.sub(r"\1\2", text)
    txt = _SIL_CROSSREF_RE.sub("", txt)
    txt = _SIL_BRACKET_NOTE_RE.sub("", txt)
    txt = re.sub(r"\s+", " ", txt)
    return normalize_text(txt).strip(" .;,:—–-")


def _join_spans(parts: list[str]) -> str:
    out = ""
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and p[0].islower():
            out = out[:-1] + p
        elif out:
            out = f"{out} {p}"
        else:
            out = p
    return out


def parse_sil_xml_dictionary(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    license_spdx: SpdxLicense,
    attribution: str,
    nah_es_pages: tuple[int, int],
    es_nah_pages: tuple[int, int] | None = None,
) -> list[DatasetRecord]:
    """Parse a born-digital SIL Mexico bilingual dictionary PDF via Poppler XML font markup.

    In the Nahuatl-Spanish section, bold spans mark headwords and Nahuatl example sentences,
    italic spans mark POS tags / cross-references, and roman spans mark Spanish glosses and
    example translations. Emits both Tier B ``LEXICAL_MORPH`` entries and Tier A
    ``PARALLEL_GOLD`` human-written bilingual example sentence pairs.
    """
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str]] = set()
    seen_par: set[tuple[str, str]] = set()

    # --- 1. NAHUATL -> SPANISH section (lexical + full bilingual example sentences) ---
    spans = _extract_pdf_styled_spans(pdf_path, nah_es_pages[0], nah_es_pages[1])
    if spans:
        # Determine column left-margins to detect entry-starting un-indented headwords
        col_margins: dict[int, int] = {}
        for col in (0, 1):
            bold_lefts = sorted(s.left for s in spans if s.col == col and s.bold)
            if bold_lefts:
                col_margins[col] = bold_lefts[max(0, len(bold_lefts) // 20)]

        entries: list[list[_StyledSpan]] = []
        current: list[_StyledSpan] = []
        for sp in spans:
            margin = col_margins.get(sp.col, sp.left)
            is_new_head = (
                sp.bold
                and not sp.italic
                and sp.left <= margin + 6
                and not sp.text.strip().endswith(".")
                and len(sp.text.strip()) >= 2
                and not sp.text.strip().isdigit()
            )
            if is_new_head and current:
                entries.append(current)
                current = [sp]
            elif is_new_head or current:
                current.append(sp)
        if current:
            entries.append(current)

        for idx, entry in enumerate(entries):
            # Group contiguous spans by style (bold / italic / roman), stopping at Véase
            runs: list[tuple[str, str]] = []  # (style, text)
            for sp in entry:
                txt = sp.text.strip()
                if not txt:
                    continue
                if sp.italic and txt.lower().startswith(("véase", "sinón", "var.")):
                    break
                style = "bold" if sp.bold else ("italic" if sp.italic else "roman")
                if runs and runs[-1][0] == style:
                    runs[-1] = (style, _join_spans([runs[-1][1], txt]))
                else:
                    runs.append((style, txt))

            if len(runs) < 2 or runs[0][0] != "bold":
                continue

            headword = _clean_sil_text(runs[0][1])
            if not headword or len(headword) > 80 or has_ocr_garble(headword):
                continue

            pos_tag: str | None = None
            gloss_parts: list[str] = []
            cursor = 1
            if cursor < len(runs) and runs[cursor][0] == "italic":
                cand_pos = runs[cursor][1].strip(" .")
                if _SIL_POS_RE.match(cand_pos):
                    pos_tag = cand_pos
                    cursor += 1
            if cursor < len(runs) and runs[cursor][0] == "roman":
                gloss_parts.append(runs[cursor][1])
                cursor += 1

            spanish_gloss = _clean_sil_text(" ".join(gloss_parts))
            # Strip leading sense numbers "1." if present
            spanish_gloss = re.sub(r"^\d+\.\s*", "", spanish_gloss).strip()
            if (
                2 <= len(spanish_gloss) <= 220
                and not has_ocr_garble(spanish_gloss)
                and not spanish_gloss.isdigit()
            ):
                lex_key = (spanish_gloss.lower(), headword.lower())
                if lex_key not in seen_lex:
                    seen_lex.add(lex_key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}:lex_{idx // 20:04d}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.ES,
                            tgt_lang=LanguageCode.NAH,
                            src_text=spanish_gloss,
                            tgt_text=headword,
                            variant=variant,
                            orthography=orthography,
                            domain=Domain.DICTIONARY,
                            source=source,
                            attribution=attribution,
                            license=license_spdx,
                            morph_gloss=f"pos={pos_tag}" if pos_tag else None,
                        )
                    )

            # Extract full bilingual example sentence pairs (bold Nahuatl + roman Spanish)
            while cursor + 1 < len(runs):
                st_a, txt_a = runs[cursor]
                st_b, txt_b = runs[cursor + 1]
                if st_a == "bold" and st_b == "roman":
                    nah_ex = _clean_sil_text(txt_a)
                    es_ex = _clean_sil_text(txt_b)
                    # Strip trailing numbered sense markers or single-word illustration captions
                    es_ex = re.sub(r"\s+\d+\.?$", "", es_ex).strip()
                    es_ex = re.sub(r"([.?!])\s+[a-záéíóúñ]{2,20}$", r"\1", es_ex).strip()
                    if (
                        len(nah_ex.split()) >= 3
                        and len(es_ex.split()) >= 3
                        and len(nah_ex) >= 12
                        and len(es_ex) >= 12
                        and not has_ocr_garble(nah_ex)
                        and not has_ocr_garble(es_ex)
                        and _stopword_ratio(nah_ex, _ES_STOPWORDS) <= 0.35
                        and _stopword_ratio(es_ex, _ES_STOPWORDS) >= 0.12
                    ):
                        par_key = (es_ex.lower(), nah_ex.lower())
                        if par_key not in seen_par:
                            seen_par.add(par_key)
                            records.append(
                                DatasetRecord(
                                    doc_group=f"{source}:ex_{idx // 20:04d}",
                                    tier=Tier.PARALLEL_GOLD,
                                    src_lang=LanguageCode.ES,
                                    tgt_lang=LanguageCode.NAH,
                                    src_text=es_ex,
                                    tgt_text=nah_ex,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=Domain.CONVERSATIONAL,
                                    source=source,
                                    attribution=attribution,
                                    license=license_spdx,
                                    morph_gloss=f"headword={headword}",
                                )
                            )
                    cursor += 2
                else:
                    cursor += 1

    # --- 2. Optional SPANISH -> NAHUATL reverse lexicon section ---
    if es_nah_pages is not None:
        rev_spans = _extract_pdf_styled_spans(pdf_path, es_nah_pages[0], es_nah_pages[1])
        if rev_spans:
            col_margins_r: dict[int, int] = {}
            for col in (0, 1):
                b_lefts = sorted(s.left for s in rev_spans if s.col == col and s.bold)
                if b_lefts:
                    col_margins_r[col] = b_lefts[max(0, len(b_lefts) // 20)]

            rev_entries: list[list[_StyledSpan]] = []
            cur_r: list[_StyledSpan] = []
            for sp in rev_spans:
                margin = col_margins_r.get(sp.col, sp.left)
                if (
                    sp.bold
                    and not sp.italic
                    and sp.left <= margin + 6
                    and len(sp.text.strip()) >= 2
                ):
                    if cur_r:
                        rev_entries.append(cur_r)
                    cur_r = [sp]
                elif cur_r:
                    cur_r.append(sp)
            if cur_r:
                rev_entries.append(cur_r)

            for idx, entry in enumerate(rev_entries):
                es_parts = [s.text for s in entry if s.bold and not s.italic]
                nah_parts = [s.text for s in entry if not s.bold and not s.italic]
                pos_parts = [s.text.strip() for s in entry if s.italic]
                es_head = _clean_sil_text(_join_spans(es_parts))
                nah_eq = _clean_sil_text(_join_spans(nah_parts))
                if (
                    2 <= len(es_head) <= 120
                    and 2 <= len(nah_eq) <= 120
                    and not has_ocr_garble(es_head)
                    and not has_ocr_garble(nah_eq)
                    and len(nah_eq.split()) <= 8
                ):
                    lex_key = (es_head.lower(), nah_eq.lower())
                    if lex_key not in seen_lex:
                        seen_lex.add(lex_key)
                        pos_tag_r = (
                            pos_parts[0] if pos_parts and _SIL_POS_RE.match(pos_parts[0]) else None
                        )
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source}:rev_{idx // 25:04d}",
                                tier=Tier.LEXICAL_MORPH,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es_head,
                                tgt_text=nah_eq,
                                variant=variant,
                                orthography=orthography,
                                domain=Domain.DICTIONARY,
                                source=source,
                                attribution=attribution,
                                license=license_spdx,
                                morph_gloss=f"pos={pos_tag_r}" if pos_tag_r else None,
                            )
                        )

    return records


def _clean_trs_text(raw: str) -> str:
    txt = _TRS_CODESWITCH_RE.sub(r"\1", raw)
    txt = _TRS_STUB_RE.sub("", txt)
    txt = re.sub(r"\[[^\]]*\]", "", txt)
    txt = re.sub(r"\s+([,.;:?!])", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt)
    return normalize_text(txt).strip()


def parse_mdc_trs_xml(
    xml_bytes: bytes,
    *,
    doc_id: str,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    license_spdx: SpdxLicense,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse one Transcriber (``.trs``) XML document into clean monolingual spoken Nahuatl."""
    # Transcriber files are typically ISO-8859-1 / Windows-1252; decode safely
    try:
        text_xml = xml_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text_xml = xml_bytes.decode("cp1252", errors="replace")
    # Strip DTD declaration and encoding attribute so ET.fromstring parses uniformly
    text_xml = re.sub(r"<\?xml[^?]*\?>", "", text_xml, count=1)
    text_xml = re.sub(r"<!DOCTYPE[^>]*>", "", text_xml, count=1)
    root = ET.fromstring(text_xml.strip())

    utterances: list[str] = []
    for turn in root.iter("Turn"):
        chunks: list[str] = []
        if turn.text and turn.text.strip():
            chunks.append(turn.text.strip())
        for child in turn:
            # Skip linguistic commentary elements (<Comment desc="..."/>) and non-speech events
            if child.tag in {"Comment", "Event", "Background"}:
                if child.tail and child.tail.strip():
                    chunks.append(child.tail.strip())
                continue
            if child.text and child.text.strip():
                chunks.append(child.text.strip())
            if child.tail and child.tail.strip():
                chunks.append(child.tail.strip())
        cleaned = _clean_trs_text(" ".join(chunks))
        if (
            len(cleaned) >= 24
            and len(cleaned.split()) >= 4
            and not has_ocr_garble(cleaned)
            and _stopword_ratio(cleaned, _ES_STOPWORDS) <= 0.32
        ):
            utterances.append(cleaned)

    records: list[DatasetRecord] = []
    seen: set[str] = set()
    # Group 1-4 consecutive utterances into natural discourse chunks (up to ~600 chars)
    buf: list[str] = []
    buf_len = 0
    chunk_idx = 0

    def _flush() -> None:
        nonlocal buf, buf_len, chunk_idx
        if not buf:
            return
        merged = " ".join(buf).strip()
        buf = []
        buf_len = 0
        key = merged.lower()
        if key in seen or len(merged) < 28:
            return
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"{source}:{doc_id}_{chunk_idx // 5:03d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=merged,
                variant=variant,
                orthography=orthography,
                domain=Domain.CONVERSATIONAL,
                source=source,
                attribution=attribution,
                license=license_spdx,
            )
        )
        chunk_idx += 1

    for utt in utterances:
        if buf and (buf_len + len(utt) > 650 or len(buf) >= 4):
            _flush()
        buf.append(utt)
        buf_len += len(utt) + 1
    _flush()
    return records


def parse_mdc_trs_tarball(
    tar_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    license_spdx: SpdxLicense,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse all ``.trs`` XML files inside a Mozilla Data Collective ``.tar.gz`` archive."""
    records: list[DatasetRecord] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = sorted(
            (m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".trs")),
            key=lambda m: m.name,
        )
        for member in members:
            fh = tf.extractfile(member)
            if fh is None:
                continue
            doc_id = re.sub(r"[^a-z0-9]+", "_", Path(member.name).stem.lower()).strip("_")[:48]
            records.extend(
                parse_mdc_trs_xml(
                    fh.read(),
                    doc_id=doc_id,
                    source=source,
                    variant=variant,
                    orthography=orthography,
                    license_spdx=license_spdx,
                    attribution=attribution,
                )
            )
    return records


def _extract_numbered_blocks(raw_text: str) -> list[dict[int, str]]:
    """Extract contiguous ``(1) ... (2) ... (N)`` narrative runs from a Tlalocan article."""
    cleaned = _TLALOCAN_FOOTER_RE.sub(" ", raw_text)
    cleaned = re.sub(r"\x0c\s*\d{1,3}\s+[A-ZÁÉÍÓÚÑ][^\n]{0,80}\n", " ", cleaned)
    cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    matches = list(_NUMBERED_MARKER_RE.finditer(cleaned))
    if not matches:
        return []

    runs: list[dict[int, str]] = []
    current: dict[int, str] = {}
    last_num = 0

    for i, m in enumerate(matches):
        num = int(m.group(1))
        seg_start = m.end()
        seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        seg = normalize_text(cleaned[seg_start:seg_end]).strip()
        # Trim at obvious section break or academic heading if last item runs long
        if len(seg) > 650:
            seg = seg[:650].rsplit(".", 1)[0].strip() + "."

        if num == 1:
            if len(current) >= 10:
                runs.append(current)
            current = {1: seg}
            last_num = 1
        elif current and last_num < num <= last_num + 3:
            current[num] = seg
            last_num = num
        else:
            if len(current) >= 10:
                runs.append(current)
            current = {}
            last_num = 0

    if len(current) >= 10:
        runs.append(current)
    return runs


def parse_tlalocan_numbered_pdf(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    license_spdx: SpdxLicense,
    attribution: str,
    domain: Domain = Domain.LITERARY,
) -> list[DatasetRecord]:
    """Parse a born-digital UNAM *Tlalocan* PDF containing ``(1)...(N)`` parallel narratives."""
    raw_text = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return parse_tlalocan_numbered_text(
        raw_text,
        doc_slug=pdf_path.stem[:32],
        source=source,
        variant=variant,
        orthography=orthography,
        license_spdx=license_spdx,
        attribution=attribution,
        domain=domain,
    )


def parse_tlalocan_numbered_text(
    raw_text: str,
    *,
    doc_slug: str,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    license_spdx: SpdxLicense,
    attribution: str,
    domain: Domain = Domain.LITERARY,
) -> list[DatasetRecord]:
    """Align ``(1)...(N)`` Nahuatl, Spanish, and optional English narrative blocks."""
    runs = _extract_numbered_blocks(raw_text)
    if len(runs) < 2:
        return []

    nah_run: dict[int, str] | None = None
    es_run: dict[int, str] | None = None
    en_run: dict[int, str] | None = None

    for run in runs:
        sample = " ".join(list(run.values())[:25])
        es_r = _stopword_ratio(sample, _ES_STOPWORDS)
        en_r = _stopword_ratio(sample, _EN_STOPWORDS)
        if en_r >= 0.22 and en_r > es_r:
            if en_run is None or len(run) > len(en_run):
                en_run = run
        elif es_r >= 0.22 and es_r >= en_r:
            if es_run is None or len(run) > len(es_run):
                es_run = run
        else:
            if nah_run is None or len(run) > len(nah_run):
                nah_run = run

    if nah_run is None:
        return []

    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    clean_slug = re.sub(r"[^a-z0-9]+", "_", doc_slug.lower()).strip("_") or "tlalocan"

    for lang_code, ref_run in ((LanguageCode.ES, es_run), (LanguageCode.EN, en_run)):
        if ref_run is None:
            continue
        for num in sorted(set(nah_run) & set(ref_run)):
            nah_txt = nah_run[num].strip()
            ref_txt = ref_run[num].strip()
            if (
                len(nah_txt) < 6
                or len(ref_txt) < 6
                or has_ocr_garble(nah_txt)
                or has_ocr_garble(ref_txt)
            ):
                continue
            key = (lang_code.value, ref_txt.lower(), nah_txt.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{clean_slug}_{num // 15:03d}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=lang_code,
                    tgt_lang=LanguageCode.NAH,
                    src_text=ref_txt,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"seg={num}",
                )
            )
    return records


_BREWER_P1_MAIN_RE = re.compile(r"^\*\*([^*]{2,90})\*\*\s+\*([^*]{2,140})\*(.*)$")
_BREWER_P1_SUB_RE = re.compile(r"^([^*#]{3,90}?)\s+\*([^*]{2,140})\*(.*)$")
_BREWER_P2_ENTRY_RE = re.compile(
    r"^([a-zöōāēīūñçáéíóú¿¡'\-\s]{2,36}?)(?:\s*\((?:pl|sg|var)[^)]*\))?"
    r"(?:,\s*-[A-Z])?\s+([A-Za-záéíóúñ¿¡].{2,180})$"
)
_BOLD_LINE_RE = re.compile(r"^\*\*(.+)\*\*$")


def parse_sil_brewer_nhg_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    part2_start_page: int = 126,
    appendix_start_page: int = 245,
) -> list[DatasetRecord]:
    """Parse Brewer & Brewer (1962) Tetelcingo Nahuatl (`nhg`) Vocabulario OCR traces.

    - Pages ``< part2_start_page``: Part 1 (Spanish -> Tetelcingo ``nhg``)
    - Pages ``part2_start_page <= p < appendix_start_page``: Part 2 (Tetelcingo ``nhg`` -> Spanish)
    """
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Forrest & Jean G. Brewer (1962), Vocabulario mexicano de Tetelcingo, Morelos "
        "(SIL Mexico; research only)."
    )

    for tr in sorted(traces, key=lambda t: t.page_number):
        if tr.page_number >= appendix_start_page:
            continue
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        is_part2 = tr.page_number >= part2_start_page
        for line in raw.splitlines():
            s = normalize_text(line).strip()
            if not s or s.startswith("#") or s.isdigit() or len(s) < 5:
                continue
            if s.lower() in {"**left column**", "**right column**", "left column", "right column"}:
                continue

            es_txt = ""
            nah_txt = ""
            if not is_part2:
                m1 = _BREWER_P1_MAIN_RE.match(s)
                if m1:
                    es_txt = m1.group(1).strip(" .,:;-—–")
                    nah_txt = (m1.group(2) + m1.group(3)).replace("*", "").strip(" .,:;-—–")
                else:
                    m2 = _BREWER_P1_SUB_RE.match(s)
                    if m2 and not s.startswith("**"):
                        es_txt = m2.group(1).strip(" .,:;-—–")
                        nah_txt = (m2.group(2) + m2.group(3)).replace("*", "").strip(" .,:;-—–")
            else:
                plain = s.replace("*", "").strip()
                m3 = _BREWER_P2_ENTRY_RE.match(plain)
                if m3:
                    nah_cand = m3.group(1).strip(" .,:;-—–")
                    es_cand = m3.group(2).strip(" .,:;-—–")
                    # Ensure left side looks like Tetelcingo Nahuatl and right side is Spanish
                    if (
                        len(nah_cand.split()) <= 3
                        and _stopword_ratio(nah_cand, _ES_STOPWORDS) <= 0.25
                        and not es_cand.startswith(("pl:", "sg:"))
                    ):
                        nah_txt, es_txt = nah_cand, es_cand

            if (
                2 <= len(es_txt) <= 180
                and 2 <= len(nah_txt) <= 180
                and not has_ocr_garble(es_txt)
                and not has_ocr_garble(nah_txt)
            ):
                key = (es_txt.lower(), nah_txt.lower())
                if key in seen:
                    continue
                seen.add(key)
                is_sentence = len(nah_txt.split()) >= 4 and len(es_txt.split()) >= 4
                records.append(
                    DatasetRecord(
                        doc_group=f"sil_nhg_brewer:p{tr.page_number:04d}",
                        tier=Tier.PARALLEL_SILVER if is_sentence else Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.ES,
                        tgt_lang=LanguageCode.NAH,
                        src_text=es_txt,
                        tgt_text=nah_txt,
                        variant=NahuatlVariant.NHG,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.CONVERSATIONAL if is_sentence else Domain.DICTIONARY,
                        source="sil_nhg_brewer_vocabulario",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                    )
                )
    return records


def parse_bold_parallel_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
    domain: Domain = Domain.CONVERSATIONAL,
) -> list[DatasetRecord]:
    """Parse SIL phrasebooks where each bold Nahuatl line is followed by its Spanish line."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        idx = 0
        while idx + 1 < len(lines):
            cur = lines[idx]
            nxt = lines[idx + 1]
            m = _BOLD_LINE_RE.match(cur)
            if m and not nxt.startswith(("#", "**", "|", "-")) and not nxt.isdigit():
                nah = normalize_text(m.group(1).replace("*", "")).strip()
                es = normalize_text(nxt.replace("*", "")).strip()
                if (
                    len(nah) >= 6
                    and len(es) >= 6
                    and not nah.endswith(":")
                    and not es.endswith(":")
                    and not has_ocr_garble(nah)
                    and not has_ocr_garble(es)
                    and _stopword_ratio(nah, _ES_STOPWORDS) <= 0.35
                    and _stopword_ratio(es, _ES_STOPWORDS) >= 0.12
                ):
                    key = (es.lower(), nah.lower())
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source}:p{tr.page_number:04d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es,
                                tgt_text=nah,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=source,
                                attribution=attribution,
                                license=license_spdx,
                            )
                        )
                idx += 2
            else:
                idx += 1
    return records


def _extract_facing_lines(raw_md: str) -> list[str]:
    out: list[str] = []
    for ln in raw_md.splitlines():
        s = normalize_text(ln.replace("*", "")).strip()
        if not s or s.startswith("#") or s.isdigit() or len(s) < 4:
            continue
        if "...." in s or "…" in s:
            continue
        if s.upper() in {"NÁHUAT", "NÁHUATL", "ESPAÑOL", "NAHUAT", "NAHUATL", "ESPANOL"}:
            continue
        out.append(s)
    return out


def parse_facing_page_lines_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
    domain: Domain = Domain.CONVERSATIONAL,
) -> list[DatasetRecord]:
    """Align facing Nahuatl/Spanish pages (e.g. SIL *Hablamos náhuatl y español*) 1-to-1."""
    by_page = {tr.page_number: tr for tr in traces}
    pages = sorted(by_page)
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    used_pages: set[int] = set()

    for pg in pages:
        if pg in used_pages or (pg + 1) not in by_page:
            continue
        raw_a = by_page[pg].corrected_markdown or by_page[pg].raw_markdown
        raw_b = by_page[pg + 1].corrected_markdown or by_page[pg + 1].raw_markdown
        # Require explicit facing-page language headers to prevent shifted alignments
        if not (
            ("NÁHUAT" in raw_a.upper() and "ESPAÑOL" in raw_b.upper())
            or ("ESPAÑOL" in raw_a.upper() and "NÁHUAT" in raw_b.upper())
        ):
            continue
        lines_a = _extract_facing_lines(raw_a)
        lines_b = _extract_facing_lines(raw_b)
        if not lines_a or len(lines_a) != len(lines_b):
            continue
        es_a = _stopword_ratio(" ".join(lines_a), _ES_STOPWORDS)
        es_b = _stopword_ratio(" ".join(lines_b), _ES_STOPWORDS)
        if es_a < 0.18 and es_b >= 0.24:
            nah_lines, es_lines = lines_a, lines_b
        elif es_b < 0.18 and es_a >= 0.24:
            es_lines, nah_lines = lines_a, lines_b
        else:
            continue

        used_pages.add(pg)
        used_pages.add(pg + 1)
        for es_ln, nah_ln in zip(es_lines, nah_lines, strict=True):
            if has_ocr_garble(es_ln) or has_ocr_garble(nah_ln):
                continue
            ratio = len(nah_ln) / max(1, len(es_ln))
            if ratio < 0.35 or ratio > 2.8:
                continue
            key = (es_ln.lower(), nah_ln.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:p{pg:04d}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_ln,
                    tgt_text=nah_ln,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                )
            )
    return records
