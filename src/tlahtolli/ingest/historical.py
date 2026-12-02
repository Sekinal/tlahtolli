"""Deterministic parsers for Public-Domain historical Nahuatl lexicons and literature.

Supports:
- Fray Alonso de Molina (1571) *Vocabulario en lengua castellana y mexicana* VLM OCR traces
- Daniel G. Brinton (1887) *Ancient Nahuatl Poetry* (Gutenberg #12219): poems chunking & vocabulary
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tlahtolli.ingest.codex_extract import chunk_plain_text
from tlahtolli.ocr_traces import OcrTraceRecord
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

MOLINA_ATTRIBUTION = (
    "Fray Alonso de Molina (1571), Vocabulario en lengua castellana y mexicana, "
    "Public Domain (Internet Archive vocabularioenlen00moli)."
)
BRINTON_ANP_ATTRIBUTION = (
    "Daniel G. Brinton (1887), Ancient Nahuatl Poetry, "
    "Public Domain (Project Gutenberg #12219 / Archive.org)."
)
BRINTON_RVA_ATTRIBUTION = (
    "Daniel G. Brinton (1890), Rig Veda Americanus: Sacred Songs of the Ancient Mexicans, "
    "Public Domain (Project Gutenberg #14993 / Archive.org)."
)
SIMEON_1885_ATTRIBUTION = (
    "Rémi Siméon (1885), Dictionnaire de la langue nahuatl ou mexicaine, "
    "Public Domain (Internet Archive dictionnairedela00sime)."
)
ARENAS_1611_ATTRIBUTION = (
    "Pedro de Arenas (1611 / 1728 ed.), Vocabulario manual de las lenguas castellana y mexicana, "
    "Public Domain (Internet Archive vocabulariomanua02aren)."
)
ROBELO_1904_ATTRIBUTION = (
    "Cecilio A. Robelo (1904), Diccionario de aztequismos, "
    "Public Domain (Internet Archive diccionariodeazt00robeuoft)."
)
SIMEON_1889_CHIMALPAHIN_ATTRIBUTION = (
    "Rémi Siméon (1889), Annales de Domingo Francisco de San Antón Muñón Chimalpahin "
    "Quauhtlehuanitzin (6e et 7e relations), Public Domain (Archive.org annalesdedoming00simgoog)."
)

_MOLINA_HEADER_RE = re.compile(
    r"^(?:#+\s*)?[A-ZÇÑ]\s+ANTE\s+[A-Z,\s]+(?:\d+)?\.?$",
    re.IGNORECASE,
)
_MOLINA_VALENCE_RE = re.compile(
    r"^(?P<val>(?:ni|n|nicno|nic|nitla|nite|nin|nino|nitetla|nitete|no|te|tla|tepan|ipan|itlan|mo|tic)"
    r"(?:,\s*(?:tla|te|no|mo))?)\.\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_MOLINA_PRET_RE = re.compile(
    r"\b(?:Preterito|Prete|Pret|Pre|Pr)\.?\s+(?P<pret>[^.]+(?:\.|$))",
    re.IGNORECASE,
)
_MOLINA_CONT_START_RE = re.compile(
    r"^(?:Preterito|Prete|Pret|Pre|Pr|Metaph)\b",
    re.IGNORECASE,
)
_MOLINA_BUSCA_RE = re.compile(r"\bbusca\b.*$", re.IGNORECASE)
_BRINTON_ENTRY_RE = re.compile(
    r"^(?P<head>[A-ZÀ-ÖØ-Ý\-\s']+?),\s*(?:_(?P<pos>[^_]+)_\.?\s*)?(?P<gloss>.+)$"
)
_BRINTON_SONG_REF_RE = re.compile(r"\s+[IVXLCDM]+,\s*\d+(?:[.,;\s]+\d+)*\.?$")


def _unwrap_molina_lines(raw_text: str) -> list[str]:
    """Rejoin wrapped Molina dictionary lines (hyphens, lowercase wraps, Pre. lines)."""
    entries: list[str] = []
    for raw_line in raw_text.splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.strip()
        is_header = stripped.startswith("#") or bool(_MOLINA_HEADER_RE.match(stripped))
        if is_header or stripped.isdigit():
            entries.append(stripped)
            continue

        prev = entries[-1] if entries else ""
        prev_is_header = (
            not prev
            or prev.startswith("#")
            or prev.isdigit()
            or bool(_MOLINA_HEADER_RE.match(prev))
        )
        is_cont = not prev_is_header and (
            prev.endswith("-")
            or raw_line.startswith(("  ", "\t"))
            or stripped[0].islower()
            or bool(_MOLINA_CONT_START_RE.match(stripped))
        )
        if is_cont:
            if prev.endswith("-"):
                entries[-1] = prev[:-1] + stripped
            else:
                entries[-1] = f"{prev} {stripped}"
        else:
            entries.append(stripped)
    return entries


def parse_molina_ocr_trace(
    trace: OcrTraceRecord,
    *,
    part2_start_page: int = 260,
) -> list[DatasetRecord]:
    """Parse one Molina (1571) OCR trace page into Tier B `LEXICAL_MORPH` records.

    - Pages `< part2_start_page`: Part 1 (Spanish -> Classical Nahuatl)
    - Pages `>= part2_start_page`: Part 2 (Classical Nahuatl -> Spanish)
    """
    is_part2 = trace.page_number >= part2_start_page
    text = trace.corrected_markdown or trace.raw_markdown
    lines = _unwrap_molina_lines(text)
    records: list[DatasetRecord] = []

    for line in lines:
        clean = normalize_text(line).strip()
        if not clean or clean.startswith("#") or _MOLINA_HEADER_RE.match(clean):
            continue
        if clean.isdigit() or len(clean) < 6 or _MOLINA_CONT_START_RE.match(clean):
            continue

        # Strip pure cross-references ("idem.", "lo mesmo.", "busca ...")
        lower = clean.lower()
        if " idem" in lower or lower.endswith("idem.") or "lo mesmo" in lower:
            continue

        parsed = _parse_molina_part2_entry(clean) if is_part2 else _parse_molina_part1_entry(clean)

        if parsed is None:
            continue
        spanish_gloss, nahuatl_lemma, morph_gloss = parsed
        if len(spanish_gloss) < 2 or len(nahuatl_lemma) < 2:
            continue

        records.append(
            DatasetRecord(
                doc_group=f"molina_1571:p{trace.page_number:04d}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=spanish_gloss,
                tgt_text=nahuatl_lemma,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="molina_1571_vocabulario",
                attribution=MOLINA_ATTRIBUTION,
                license=SpdxLicense.PUBLIC_DOMAIN,
                morph_gloss=morph_gloss,
            )
        )

    return records


def _parse_molina_part2_entry(line: str) -> tuple[str, str, str | None] | None:
    """Parse a Molina Part 2 line: `Nahuatl. [valence.] Spanish gloss. [Preterito. ...]`."""
    dot_idx = line.find(".")
    if dot_idx <= 1 or dot_idx >= len(line) - 2:
        return None
    head = line[:dot_idx].strip()
    rest = line[dot_idx + 1 :].strip()
    if not head or not rest:
        return None

    morph_parts: list[str] = []
    val_match = _MOLINA_VALENCE_RE.match(rest)
    if val_match:
        valence = val_match.group("val").strip()
        rest = val_match.group("rest").strip()
        morph_parts.append(f"valence={valence}.")

    pret_match = _MOLINA_PRET_RE.search(rest)
    if pret_match:
        pret = pret_match.group("pret").strip().rstrip(".")
        if pret:
            morph_parts.append(f"preterito={pret}")
        rest = _MOLINA_PRET_RE.sub("", rest).strip()

    if "metaph" in rest.lower():
        morph_parts.append("metaphor")
        rest = re.sub(r"\bMetaph(?:ora|o)?\.?", "", rest, flags=re.IGNORECASE).strip()

    rest = _MOLINA_BUSCA_RE.sub("", rest).strip(" .;&")
    if not rest or rest.lower() in {"idem", "aduerbio", "adverbio"}:
        return None

    # Clean trailing grammatical tag into morph_gloss if present
    if rest.lower().endswith(("aduerbio", "adverbio")):
        morph_parts.append("pos=adv")
        rest = re.sub(r"\.?\s*ad[uv]erbio\.?$", "", rest, flags=re.IGNORECASE).strip(" .")

    if not rest:
        return None
    morph_gloss = " | ".join(morph_parts) if morph_parts else None
    return rest, head, morph_gloss


def _parse_molina_part1_entry(line: str) -> tuple[str, str, str | None] | None:
    """Parse a Molina Part 1 line: `Spanish gloss. nahuatl_translation.`."""
    cleaned = _MOLINA_BUSCA_RE.sub("", line).strip()
    dot_idx = cleaned.find(".")
    if dot_idx <= 1 or dot_idx >= len(cleaned) - 2:
        return None
    spanish = cleaned[:dot_idx].strip(" .")
    nahuatl = cleaned[dot_idx + 1 :].strip(" .")
    if not spanish or not nahuatl:
        return None
    # Skip entries referring back to previous headword ("assi", "tal") without standalone meaning
    if len(spanish.split()) <= 2 and spanish.lower().endswith(("assi", "tal")):
        return None
    return spanish, nahuatl, None


def _read_text_utf8_or_cp1252(txt_path: Path) -> str:
    """Read text preferring UTF-8, falling back to CP1252/Latin-1 for legacy Gutenberg texts."""
    raw_bytes = txt_path.read_bytes()
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("cp1252")


def extract_brinton_anp_poems_chunks(txt_path: Path, *, max_chars: int = 6_000) -> list[str]:
    """Extract the 27 bilingual poems section of Brinton (1887) and chunk cleanly."""
    raw = _read_text_utf8_or_cp1252(txt_path)
    start = raw.find("I.\n\n_CUICAPEUHCAYOTL._")
    if start == -1:
        msg = f"Could not locate Poem I start marker in {txt_path}"
        raise ValueError(msg)
    end = raw.find("\nNOTES.\n", start)
    if end == -1:
        msg = f"Could not locate NOTES end marker in {txt_path}"
        raise ValueError(msg)
    poems_text = raw[start:end].strip()
    return chunk_plain_text(poems_text, max_chars=max_chars)


def _unwrap_indented_lines(raw_text: str) -> list[str]:
    """Rejoin indented continuation lines for Brinton's Gutenberg vocabulary."""
    entries: list[str] = []
    for raw_line in raw_text.splitlines():
        if not raw_line.strip():
            continue
        is_continuation = raw_line.startswith(("  ", "\t"))
        stripped = raw_line.strip()
        if is_continuation and entries:
            prev = entries[-1]
            if prev.endswith("-"):
                entries[-1] = prev[:-1] + stripped
            else:
                entries[-1] = f"{prev} {stripped}"
        else:
            entries.append(stripped)
    return entries


def parse_brinton_anp_vocabulary(txt_path: Path) -> list[DatasetRecord]:
    """Deterministically parse Brinton's (1887) *Ancient Nahuatl Poetry* vocabulary section."""
    raw = _read_text_utf8_or_cp1252(txt_path)
    start = raw.find("\nVOCABULARY.\n", 100_000)
    if start == -1:
        msg = f"Could not locate VOCABULARY section in {txt_path}"
        raise ValueError(msg)
    end = raw.find("INDEX OF NAHUATL PROPER NAMES", start)
    if end == -1:
        end = len(raw)

    body = raw[start:end]
    # Skip the introductory header paragraph about abbreviations
    intro_end = body.find("\n\nA, _adv_.")
    if intro_end != -1:
        body = body[intro_end + 2 :]

    entries = _unwrap_indented_lines(body)
    records: list[DatasetRecord] = []

    for entry in entries:
        clean = normalize_text(entry).strip()
        match = _BRINTON_ENTRY_RE.match(clean)
        if not match:
            continue

        head_raw = match.group("head").strip()
        pos_raw = (match.group("pos") or "").strip().strip(".")
        gloss_raw = match.group("gloss").strip()

        # Skip pure "See XXV, 8, note." cross-references without an actual English gloss
        if re.match(r"^(?:See|For)\s+", gloss_raw, flags=re.IGNORECASE) and "." not in gloss_raw:
            continue
        if re.match(r"^See\s+[IVXLCDM]+,", gloss_raw, flags=re.IGNORECASE):
            continue

        # Remove trailing song/verse citations (e.g. "I, 3.") and Gutenberg italics underscores
        gloss = _BRINTON_SONG_REF_RE.sub("", gloss_raw).replace("_", "").strip(" .;")
        if len(gloss) < 2:
            continue

        nah_lemma = head_raw.lower()
        morph_parts: list[str] = []
        if pos_raw:
            morph_parts.append(f"pos={pos_raw}")
        if "lit." in gloss.lower() or "freq." in gloss.lower() or "comp." in gloss.lower():
            morph_parts.append("etymology_in_gloss")
        morph_gloss = " | ".join(morph_parts) if morph_parts else None

        records.append(
            DatasetRecord(
                doc_group=f"brinton_anp_vocab:{nah_lemma[0]}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=gloss,
                tgt_text=nah_lemma,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="ancient_nahuatl_poetry_1887",
                attribution=BRINTON_ANP_ATTRIBUTION,
                license=SpdxLicense.PUBLIC_DOMAIN,
                morph_gloss=morph_gloss,
            )
        )

    return records


_RVA_ENTRY_RE = re.compile(
    r"^(?P<head>[A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\s+[a-zà-öø-ÿ'-]+){0,2}),\s*"
    r"(?:(?:[IVXLCDM]+,\s*\d[\d,\s;]*\.?\s*)|(?:_(?P<pos>[^_]+)_,?\s*))*"
    r"(?P<gloss>.+)$"
)


def parse_brinton_rig_veda_glossary(txt_path: Path) -> list[DatasetRecord]:
    """Deterministically parse Brinton's (1890) *Rig Veda Americanus* Public-Domain glossary."""
    raw = _read_text_utf8_or_cp1252(txt_path)
    start = raw.find("GLOSSARY.")
    if start == -1:
        msg = f"Could not locate GLOSSARY section in {txt_path}"
        raise ValueError(msg)
    end = raw.find("INDEX.", start)
    if end == -1:
        end = raw.find("End of the Project Gutenberg", start)
    if end == -1:
        end = len(raw)

    body = raw[start + len("GLOSSARY.") : end]
    entries = _unwrap_indented_lines(body)
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        clean = normalize_text(entry).strip()
        if len(clean) < 6 or re.fullmatch(r"[A-Z]", clean):
            continue
        m = _RVA_ENTRY_RE.match(clean)
        if not m:
            continue
        head = m.group("head").strip().lower()
        gloss = m.group("gloss").replace("_", "").strip(" .;")
        gloss = re.sub(r"^(?:[IVXLCDM]+,\s*\d[\d,\s;]*\.?\s*)+", "", gloss).strip(" .;")
        if len(head) < 2 or len(gloss) < 3:
            continue
        if re.match(r"^See\s+", gloss, flags=re.IGNORECASE):
            continue
        key = (gloss.lower(), head)
        if key in seen:
            continue
        seen.add(key)
        pos = (m.group("pos") or "").strip().strip(".")
        records.append(
            DatasetRecord(
                doc_group=f"brinton_rva_glossary:{head[0]}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.EN,
                tgt_lang=LanguageCode.NAH,
                src_text=gloss[:320],
                tgt_text=head,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="brinton_rig_veda_1890",
                attribution=BRINTON_RVA_ATTRIBUTION,
                license=SpdxLicense.PUBLIC_DOMAIN,
                morph_gloss=f"pos={pos}" if pos else None,
            )
        )
    return records


_SIMEON_ENTRY_RE = re.compile(
    r"^(?:\*\*)?(?P<head>[A-ZÀ-ÖØ-ÝÇÑ][A-ZÀ-ÖØ-ÝÇÑ\-\s']{1,42}?)(?:\*\*)?,\s*"
    r"(?P<pos>(?:s\.|v\.\s*[anr]\.|v\.|adj\.|adv\.|prep\.|prép\.|conj\.|interj\.|pron\.|"
    r"part\.|num\.|n\.|p\.|imp\.|fig\.)(?:\s*(?:a\.|n\.|r\.|v\.|d\.|poss\.|p\.|imp\.|pl\.))*)\s+"
    r"(?P<body>.+)$"
)
_SIMEON_ROOTS_RE = re.compile(r"\bR{1,2}\.\s*\*?([^.*\n]+)\*?\.?")
_SMALL_CAPS_TRANS = str.maketrans(
    "ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘǫʀꜱᴛᴜᴠᴡʏᴢ",
    "abcdefghijklmnopqrstuvwyz",
)


def parse_simeon_1885_ocr_traces(traces: list[OcrTraceRecord]) -> list[DatasetRecord]:
    """Parse Rémi Siméon (1885) *Dictionnaire* VLM OCR traces into `FR -> NCI` lexical records."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    ordered = sorted(traces, key=lambda t: (t.source_pdf, t.page_number))

    # Concatenate pages so entries wrapping across column/page boundaries stay intact
    blocks: list[tuple[int, str]] = []
    for tr in ordered:
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        for para in re.split(r"\n{2,}", raw):
            s = re.sub(r"\s+", " ", para).strip()
            if not s or "DICTIONNAIRE DE LA LANGUE" in s.upper():
                continue
            if _SIMEON_ENTRY_RE.match(s):
                blocks.append((tr.page_number, s))
            elif blocks and not s.isdigit() and len(s) > 4:
                pg, prev = blocks[-1]
                blocks[-1] = (pg, f"{prev} {s}")

    for page_num, entry in blocks:
        m = _SIMEON_ENTRY_RE.match(entry)
        if not m:
            continue
        head_raw = normalize_text(m.group("head")).strip().lower()
        pos_raw = re.sub(r"\s+", " ", m.group("pos")).strip()
        body_raw = m.group("body").strip()
        if len(head_raw) < 2 or body_raw.lower().startswith(("v. ", "voy.")):
            continue

        morph_parts = [f"pos={pos_raw}"]
        roots_m = _SIMEON_ROOTS_RE.search(body_raw)
        if roots_m:
            roots = roots_m.group(1).replace("*", "").strip(" .;:")
            if roots:
                morph_parts.append(f"roots={roots[:120]}")
            body_raw = _SIMEON_ROOTS_RE.sub("", body_raw)

        gloss = normalize_text(
            re.sub(r"\s+", " ", body_raw.translate(_SMALL_CAPS_TRANS).replace("*", ""))
        ).strip(" .;:")
        if len(gloss) < 3 or gloss.lower() == head_raw:
            continue
        key = (gloss[:120].lower(), head_raw)
        if key in seen:
            continue
        seen.add(key)

        records.append(
            DatasetRecord(
                doc_group=f"simeon_1885_nci:{head_raw[0]}_{page_num // 20:02d}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.FR,
                tgt_lang=LanguageCode.NAH,
                src_text=gloss[:420],
                tgt_text=head_raw,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="simeon_1885_dictionnaire_pd",
                attribution=SIMEON_1885_ATTRIBUTION,
                license=SpdxLicense.PUBLIC_DOMAIN,
                morph_gloss=" | ".join(morph_parts),
            )
        )
    return records


def _clean_arenas_cell(cell: str) -> str:
    txt = re.sub(r"-\s*<br\s*/?>\s*", "", cell, flags=re.IGNORECASE)
    txt = re.sub(r"<br\s*/?>", " ", txt, flags=re.IGNORECASE)
    txt = txt.replace("**", "").replace("*", "")
    txt = re.sub(r"\s+", " ", txt).strip().rstrip("-–—").strip()
    return normalize_text(txt).strip()


def parse_arenas_1728_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    part2_start_page: int = 110,
) -> list[DatasetRecord]:
    """Parse Pedro de Arenas (1611/1728) Public-Domain conversational phrasebook tables."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    for tr in sorted(traces, key=lambda t: t.page_number):
        if tr.page_number < 19:
            continue
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        is_part2 = tr.page_number >= part2_start_page
        for line in raw.splitlines():
            s = line.strip()
            if not (s.startswith("|") and s.endswith("|")) or "---" in s:
                continue
            parts = [c.strip() for c in s.strip("|").split("|")]
            if len(parts) != 2:
                continue
            left = _clean_arenas_cell(parts[0])
            right = _clean_arenas_cell(parts[1])
            if len(left) < 3 or len(right) < 3:
                continue
            es_txt, nah_txt = (right, left) if is_part2 else (left, right)
            if es_txt.lower() == nah_txt.lower():
                continue
            key = (es_txt.lower(), nah_txt.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"arenas_1728_nci:p_{tr.page_number // 5:02d}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt,
                    tgt_text=nah_txt,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.CONVERSATIONAL,
                    source="arenas_1611_vocabulario_manual_pd",
                    attribution=ARENAS_1611_ATTRIBUTION,
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    morph_gloss=f"page={tr.page_number}",
                )
            )
    return records


_CONF_SPLIT_RE = re.compile(
    r"(?m)^\s*(?:#{1,4}\s*)?(?:\*\*)?"
    r"(?:Castellano|Español|Spanish|Columna\s+derecha|Right\s+column)"
    r"(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)
_CONF_HEADER_RE = re.compile(
    r"^(?:❧.*❧|Confessionario\b.*|en\s+lengua\s+Mexicana.*|"
    r"(?:#{1,4}\s*)?(?:\*\*)?(?:Nahuatl|Náhuatl|Mexicana|Columna\s+izquierda|Left\s+column)"
    r"(?:\*\*)?\s*:?)$",
    re.IGNORECASE,
)


def _clean_confessionario_chunk(chunk: str) -> str:
    kept: list[str] = []
    for line in chunk.splitlines():
        s = line.strip()
        if not s or _CONF_HEADER_RE.match(s) or s.isdigit():
            continue
        kept.append(s)
    joined = "\n".join(kept)
    joined = re.sub(r"-\s*\n\s*", "", joined)
    return joined


def _extract_pilcrow_blocks(text: str) -> list[str]:
    if "¶" not in text:
        return []
    blocks: list[str] = []
    for part in text.split("¶")[1:]:
        cleaned = normalize_text(re.sub(r"\s+", " ", part)).strip()
        if len(cleaned) >= 18:
            blocks.append(cleaned)
    return blocks


_ES_STOPWORDS = frozenset(
    {"de", "la", "el", "los", "las", "que", "por", "para", "con", "una", "del", "has", "les", "en"}
)


def _es_ratio(txt: str) -> float:
    ws = re.findall(r"[a-zA-Záéíóúñ]+", txt.lower())
    return sum(1 for w in ws if w in _ES_STOPWORDS) / max(1, len(ws))


def parse_colonial_confessionario_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse 16th-17th c. Public-Domain facing-column Confessionarios (`ES <-> nci`)."""
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        doc_group = f"{source}:p_{tr.page_number // 6:02d}"
        # Pass 1: Markdown 2-column parallel tables `| Nahuatl | Spanish |`
        table_found = False
        for line in raw.splitlines():
            s = line.strip()
            if not (s.startswith("|") and s.endswith("|")) or "---" in s:
                continue
            parts = [c.strip() for c in s.strip("|").split("|")]
            if len(parts) != 2:
                continue
            left = _clean_arenas_cell(parts[0])
            right = _clean_arenas_cell(parts[1])
            if len(left) < 12 or len(right) < 12:
                continue
            l_es, r_es = _es_ratio(left), _es_ratio(right)
            if l_es < 0.14 and r_es >= 0.14:
                nah_txt, es_txt = left, right
            elif r_es < 0.14 and l_es >= 0.14:
                es_txt, nah_txt = left, right
            else:
                continue
            table_found = True
            key = (es_txt.lower(), nah_txt.lower())
            if key not in seen_par:
                seen_par.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.PARALLEL_SILVER,
                        src_lang=LanguageCode.ES,
                        tgt_lang=LanguageCode.NAH,
                        src_text=es_txt,
                        tgt_text=nah_txt,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source=source,
                        attribution=attribution,
                        license=SpdxLicense.PUBLIC_DOMAIN,
                        morph_gloss=f"page={tr.page_number}",
                    )
                )
        if table_found:
            continue

        m_split = _CONF_SPLIT_RE.search(raw)
        if m_split:
            left_clean = _clean_confessionario_chunk(raw[: m_split.start()])
            right_clean = _clean_confessionario_chunk(raw[m_split.end() :])
            left_p = _extract_pilcrow_blocks(left_clean)
            right_p = _extract_pilcrow_blocks(right_clean)
            if left_p and len(left_p) == len(right_p):
                for lp, rp in zip(left_p, right_p, strict=True):
                    l_es, r_es = _es_ratio(lp), _es_ratio(rp)
                    if l_es < 0.14 and r_es >= 0.14:
                        nah_txt, es_txt = lp, rp
                    elif r_es < 0.14 and l_es >= 0.14:
                        es_txt, nah_txt = lp, rp
                    else:
                        continue
                    key = (es_txt.lower(), nah_txt.lower())
                    if key in seen_par:
                        continue
                    seen_par.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=doc_group,
                            tier=Tier.PARALLEL_SILVER,
                            src_lang=LanguageCode.ES,
                            tgt_lang=LanguageCode.NAH,
                            src_text=es_txt,
                            tgt_text=nah_txt,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.HISTORICAL,
                            source=source,
                            attribution=attribution,
                            license=SpdxLicense.PUBLIC_DOMAIN,
                            morph_gloss=f"page={tr.page_number}",
                        )
                    )
                continue

            # Non-matching pilcrow counts: keep clean Nahuatl column as CPT_MONO
            nah_col = left_clean if _es_ratio(left_clean) < _es_ratio(right_clean) else right_clean
            for para in re.split(r"\n{2,}", nah_col):
                p_clean = normalize_text(re.sub(r"\s+", " ", para.replace("¶", ""))).strip()
                if len(p_clean) < 60 or _es_ratio(p_clean) > 0.13:
                    continue
                low = p_clean.lower()
                if low in seen_mono:
                    continue
                seen_mono.add(low)
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=p_clean[:3_500],
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source=source,
                        attribution=attribution,
                        license=SpdxLicense.PUBLIC_DOMAIN,
                        morph_gloss=f"page={tr.page_number}",
                    )
                )
    return records


_WS_TEMPLATE_RE = re.compile(r"\{\{[^}]*\}\}")
_WS_HTML_RE = re.compile(r"<[^>]+>")
_WS_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_WS_ITALIC_NOTE_RE = re.compile(r"^''.*''$")
_WS_CATEGORY_RE = re.compile(r"\[\[Category:[^\]]+\]\]", re.IGNORECASE)


def ingest_wikisource_pd_nahuatl(json_path: Path) -> list[DatasetRecord]:
    """Ingest colonial Public-Domain Nahuatl primary texts fetched from multilingual Wikisource."""
    pages: list[dict[str, str]] = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[DatasetRecord] = []
    for page in pages:
        title = str(page.get("title") or "").strip()
        wikitext = str(page.get("wikitext") or "")
        if not title or not wikitext:
            continue
        cleaned = _WS_CATEGORY_RE.sub("", wikitext)
        cleaned = _WS_TEMPLATE_RE.sub("", cleaned)
        cleaned = _WS_HTML_RE.sub("", cleaned)
        cleaned = _WS_LINK_RE.sub(r"\1", cleaned)
        cleaned = cleaned.replace("&nbsp;", " ")
        # Drop editorial English/Spanish intro lines (italicized headers or breadcrumbs)
        lines: list[str] = []
        for raw_line in cleaned.splitlines():
            s = raw_line.strip().lstrip(":")
            if not s or _WS_ITALIC_NOTE_RE.match(s):
                continue
            if s.startswith("Nahuatl >") or "the following is" in s.lower():
                continue
            lines.append(s)
        body = "\n".join(lines)
        paragraphs = [
            normalize_text(re.sub(r"\s+", " ", p)).strip()
            for p in re.split(r"\n{2,}", body)
            if len(p.strip()) >= 35
        ]
        # Fall back to single combined chunk if line-broken without blank lines
        if not paragraphs and len(body.strip()) >= 35:
            paragraphs = [normalize_text(re.sub(r"\s+", " ", body)).strip()]

        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48] or "doc"
        for idx, para in enumerate(paragraphs):
            records.append(
                DatasetRecord(
                    doc_group=f"wikisource_pd_nci:{slug}_{idx // 4:02d}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=para,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source="classical_pd_codices",
                    attribution=(
                        f"Colonial Nahuatl Primary Document ({title}, 16th-18th c., "
                        "Public Domain via multilingual Wikisource)."
                    ),
                    license=SpdxLicense.PUBLIC_DOMAIN,
                )
            )
    return records


_ROBELO_ENTRY_RE = re.compile(
    r"^\*\*([A-Za-zÁÉÍÓÚÑáéíóúñüÇç'\-\s]{2,48})\*\*\s*(?:[\.…·\s]{2,}|[:—–-])\s*(.+)$"
)
_ROBELO_TOPONYM_QUOTE_RE = re.compile(
    r"^(?P<etym>[^«\"“]{4,260}?):\s*[«\"“](?P<gloss>[^»\"”]{3,220})[»\"”]"
)
_ROBELO_FOOTNOTE_REF_RE = re.compile(r"\(\s*\d+\s*\)\.?\s*$")


def _split_leading_balanced_parens(text: str) -> tuple[str, str] | None:
    """Split a leading ``(etymology (V.))`` prefix handling nested parentheses."""
    if not text.startswith("("):
        return None
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                inner = text[1:idx]
                after = text[idx + 1 :].lstrip(" .")
                return inner, after
        if idx > 420:
            break
    return None


def parse_robelo_1904_ocr_traces(traces: list[OcrTraceRecord]) -> list[DatasetRecord]:
    """Parse Cecilio A. Robelo (1904) *Diccionario de aztequismos* VLM OCR traces.

    Extracts both main aztequismo entries (with Nahuatl morphological etymologies and Spanish
    definitions) and Nahuatl toponym decompositions (`NOMBRES GEOGRAFICOS`) into Public-Domain
    Tier B `LEXICAL_MORPH` (`ES -> nci`) records.
    """
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        blocks = [b.strip() for b in re.split(r"\n{2,}", raw) if b.strip()]
        for blk in blocks:
            flat = normalize_text(re.sub(r"\s+", " ", blk)).strip()
            m = _ROBELO_ENTRY_RE.match(flat)
            if not m:
                continue
            head = m.group(1).strip(" .,:;")
            rest = m.group(2).strip()
            if (
                len(head) < 2
                or len(rest) < 6
                or head.upper() in {"EJERCICIOS", "NOTAS", "APENDICE"}
            ):
                continue

            morph_gloss: str | None = None
            spanish_def = rest

            split_p = _split_leading_balanced_parens(rest)
            if split_p is not None:
                etym = split_p[0].replace("*", "").strip(" .;")
                after = split_p[1].replace("*", "").strip()
                morph_gloss = etym[:300]
                if len(after) >= 6:
                    spanish_def = after
                else:
                    q = re.search(r"[«\"“]([^»\"”]{3,200})[»\"”]", etym)
                    spanish_def = q.group(1).strip() if q else etym
            else:
                m_topo = _ROBELO_TOPONYM_QUOTE_RE.match(rest)
                if m_topo:
                    morph_gloss = m_topo.group("etym").replace("*", "").strip(" .;")[:300]
                    spanish_def = m_topo.group("gloss").replace("*", "").strip(" .;")
                else:
                    spanish_def = rest.replace("*", "").strip()

            spanish_def = _ROBELO_FOOTNOTE_REF_RE.sub("", spanish_def).strip(" .;:)")
            if len(spanish_def) < 3 or len(spanish_def) > 1_200:
                continue
            if spanish_def.lower().startswith(("véase ", "v. ", "idem")):
                continue

            key = (head.lower(), spanish_def.lower()[:120])
            if key in seen:
                continue
            seen.add(key)

            records.append(
                DatasetRecord(
                    doc_group=f"robelo_1904_aztequismos:p{tr.page_number:04d}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=spanish_def,
                    tgt_text=head,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.DICTIONARY,
                    source="robelo_1904_aztequismos_pd",
                    attribution=ROBELO_1904_ATTRIBUTION,
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    morph_gloss=morph_gloss,
                )
            )
    return records


_FR_STOPWORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "de",
        "du",
        "des",
        "un",
        "une",
        "et",
        "en",
        "dans",
        "qui",
        "que",
        "pour",
        "avec",
        "sur",
        "par",
        "est",
        "sont",
        "fut",
        "furent",
        "avait",
        "était",
        "il",
        "ils",
        "elle",
        "elles",
        "on",
        "son",
        "sa",
        "ses",
        "leur",
        "leurs",
        "ce",
        "cette",
        "ces",
        "au",
        "aux",
        "année",
        "alors",
        "mais",
        "pas",
        "ne",
        "se",
        "tout",
        "tous",
        "nous",
        "vous",
    }
)
_SUP_DIGIT_RE = re.compile(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+")
_CHIM_HYPHEN_RE = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿÇç])-\s+([a-zà-öø-ÿç])")
_ROBELO_TOPO_HEAD_RE = re.compile(r"^\*\*([A-Za-zÁÉÍÓÚÑáéíóúñüÇç'\-\s]{2,48})\.?\*\*\s*(.+)$")
_ROBELO_SIGNIFICA_RE = re.compile(r"significa\s*:?\s*[«\"“]([^»\"”]{3,240})[»\"”]", re.IGNORECASE)


def _fr_ratio(text: str) -> float:
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text)]
    if not words:
        return 0.0
    return sum(1 for w in words if w in _FR_STOPWORDS) / len(words)


def _clean_chimalpahin_para(raw: str) -> str:
    txt = _CHIM_HYPHEN_RE.sub(r"\1\2", raw)
    txt = _SUP_DIGIT_RE.sub("", txt)
    txt = re.sub(r"\s+", " ", txt.replace("*", ""))
    return normalize_text(txt).strip()


def parse_simeon_1889_chimalpahin_ocr_traces(
    traces: list[OcrTraceRecord],
) -> list[DatasetRecord]:
    """Parse Rémi Siméon's (1889) Public-Domain Chimalpahin Nahuatl <-> French parallel OCR traces.

    Supports both alternating Nahuatl / italicized French paragraph blocks and 2-column Markdown
    tables, emitting Public-Domain ``PARALLEL_GOLD`` (``FR -> nci``) plus ``CPT_MONO`` fallback.
    """
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        doc_group = f"simeon_1889_chimalpahin:p{tr.page_number:04d}"

        # Pass 1: Markdown 2-column tables
        table_hit = False
        for line in raw.splitlines():
            s = line.strip()
            if not (s.startswith("|") and s.endswith("|")) or "---" in s:
                continue
            cells = [_clean_chimalpahin_para(c) for c in s.strip("|").split("|")]
            if len(cells) != 2 or len(cells[0]) < 25 or len(cells[1]) < 25:
                continue
            r0, r1 = _fr_ratio(cells[0]), _fr_ratio(cells[1])
            if r0 <= 0.12 and r1 >= 0.22:
                nah_t, fr_t = cells[0], cells[1]
            elif r1 <= 0.12 and r0 >= 0.22:
                fr_t, nah_t = cells[0], cells[1]
            else:
                continue
            table_hit = True
            key = (fr_t.lower()[:120], nah_t.lower()[:120])
            if key not in seen_par:
                seen_par.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.FR,
                        tgt_lang=LanguageCode.NAH,
                        src_text=fr_t[:3_500],
                        tgt_text=nah_t[:3_500],
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source="simeon_1889_chimalpahin_pd",
                        attribution=SIMEON_1889_CHIMALPAHIN_ATTRIBUTION,
                        license=SpdxLicense.PUBLIC_DOMAIN,
                        morph_gloss=f"page={tr.page_number}",
                    )
                )
        if table_hit:
            continue

        # Pass 2: Alternating Nahuatl and French paragraph blocks
        raw_blocks = [
            b.strip()
            for b in re.split(r"\n{2,}", raw)
            if b.strip() and not b.strip().startswith("#") and not b.strip().isdigit()
        ]
        nah_blocks: list[str] = []
        fr_blocks: list[str] = []
        for blk in raw_blocks:
            clean = _clean_chimalpahin_para(blk)
            if len(clean) < 30:
                continue
            fr_r = _fr_ratio(clean)
            if fr_r >= 0.22:
                fr_blocks.append(clean)
            elif fr_r <= 0.12:
                nah_blocks.append(clean)

        if nah_blocks and fr_blocks:
            if len(nah_blocks) == len(fr_blocks):
                pairs = list(zip(fr_blocks, nah_blocks, strict=True))
            else:
                pairs = [(" ".join(fr_blocks), " ".join(nah_blocks))]
            for fr_t, nah_t in pairs:
                ratio = len(nah_t) / max(1, len(fr_t))
                if not (0.25 <= ratio <= 3.5):
                    continue
                key = (fr_t.lower()[:120], nah_t.lower()[:120])
                if key not in seen_par:
                    seen_par.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=doc_group,
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.FR,
                            tgt_lang=LanguageCode.NAH,
                            src_text=fr_t[:3_500],
                            tgt_text=nah_t[:3_500],
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.HISTORICAL,
                            source="simeon_1889_chimalpahin_pd",
                            attribution=SIMEON_1889_CHIMALPAHIN_ATTRIBUTION,
                            license=SpdxLicense.PUBLIC_DOMAIN,
                            morph_gloss=f"page={tr.page_number}",
                        )
                    )
        elif nah_blocks:
            merged = " ".join(nah_blocks)[:3_500]
            low = merged.lower()[:120]
            if len(merged) >= 50 and low not in seen_mono:
                seen_mono.add(low)
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=merged,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source="simeon_1889_chimalpahin_pd",
                        attribution=SIMEON_1889_CHIMALPAHIN_ATTRIBUTION,
                        license=SpdxLicense.PUBLIC_DOMAIN,
                        morph_gloss=f"page={tr.page_number}",
                    )
                )
    return records


def parse_robelo_toponyms_ocr_traces(
    traces: list[OcrTraceRecord],
    *,
    source: str,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse Robelo's Morelos (1897) & Estado de México (1900) Nahuatl toponym dictionaries."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        for blk in re.split(r"\n{2,}", raw):
            flat = normalize_text(re.sub(r"\s+", " ", blk)).strip()
            m = _ROBELO_TOPO_HEAD_RE.match(flat)
            if not m:
                continue
            head = m.group(1).strip(" .,:;")
            body = m.group(2).replace("*", "").strip()
            if len(head) < 3 or len(body) < 12 or head.upper() in {"NOTA", "NOTAS", "ADVERTENCIA"}:
                continue
            m_sig = _ROBELO_SIGNIFICA_RE.search(body)
            gloss = m_sig.group(1).strip(" .;") if m_sig else body[:280].strip(" .;")
            if len(gloss) < 3:
                continue
            key = (head.lower(), gloss.lower()[:100])
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:p{tr.page_number:04d}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=gloss,
                    tgt_text=head,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.DICTIONARY,
                    source=source,
                    attribution=attribution,
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    morph_gloss=body[:260] if m_sig else None,
                )
            )
    return records


_CORTES_INLINE_Q_RE = re.compile(r"^\*([^*]{12,320})\*\s+([^*]{12,360})$")
_CORTES_ITALIC_LINE_RE = re.compile(r"^\*([^*]{2,160})\*$")


def parse_cortes_1765_guadalajara_ocr_traces(
    traces: list[OcrTraceRecord],
) -> list[DatasetRecord]:
    """Parse Cortés y Zedeño (1765) Guadalajara Western Nahuatl Vocabulario & Confessionario.

    - Vocabulario section: Spanish line followed by italicized ``*Nahuatl.*`` line
      (``LEXICAL_MORPH``, ``Public-Domain``).
    - Confessionario section: italicized ``*Spanish question?* Nahuatl translation?`` pairs
      (``PARALLEL_GOLD``, ``Public-Domain``).
    """
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Gerónimo Tomás de Aquino Cortés y Zedeño (1765), Arte, vocabulario y confessionario "
        "en el idioma mexicano (Obispado de Guadalajara), Public Domain "
        "(Archive.org artevocabularioy00cort)."
    )

    for tr in sorted(traces, key=lambda t: t.page_number):
        raw = tr.corrected_markdown or tr.raw_markdown
        if not raw or raw.strip() == "[blank]":
            continue
        doc_group = f"cortes_1765_guadalajara:p{tr.page_number:04d}"

        # Pass 1: Inline italicized `*Spanish* Nahuatl` parallel sentences (Confessionario)
        for blk in re.split(r"\n{2,}", raw):
            flat = normalize_text(re.sub(r"\s+", " ", blk)).strip()
            m_q = _CORTES_INLINE_Q_RE.match(flat)
            if m_q:
                es_t = m_q.group(1).strip()
                nah_t = m_q.group(2).strip()
                if _es_ratio(es_t) >= 0.22 and _es_ratio(nah_t) <= 0.22:
                    key = (es_t.lower(), nah_t.lower())
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=doc_group,
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es_t,
                                tgt_text=nah_t,
                                variant=NahuatlVariant.NCI,
                                orthography=Orthography.TRADITIONAL,
                                domain=Domain.HISTORICAL,
                                source="cortes_1765_guadalajara_pd",
                                attribution=attribution,
                                license=SpdxLicense.PUBLIC_DOMAIN,
                                morph_gloss=f"page={tr.page_number}|western_guadalajara",
                            )
                        )

        # Pass 2: Vocabulario two-line pairs (`Spanish.` + `*Nahuatl.*`)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        idx = 0
        while idx + 1 < len(lines):
            cur = lines[idx]
            nxt = lines[idx + 1]
            m_it = _CORTES_ITALIC_LINE_RE.match(nxt)
            if (
                m_it
                and not cur.startswith(("#", "*", "**", "|"))
                and not cur.isdigit()
                and not re.match(r"^[A-Z]\.\s*ant[eé]\s+[A-Z]", cur, re.IGNORECASE)
            ):
                es_t = normalize_text(re.sub(r"\*[^*]+\*", "", cur)).strip(" .,:;")
                nah_t = normalize_text(
                    re.sub(r"([a-zA-Z])-\s*([a-z])", r"\1\2", m_it.group(1))
                ).strip(" .,:;")
                if 2 <= len(es_t) <= 140 and 2 <= len(nah_t) <= 140:
                    key = (es_t.lower(), nah_t.lower())
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=doc_group,
                                tier=Tier.LEXICAL_MORPH,
                                src_lang=LanguageCode.ES,
                                tgt_lang=LanguageCode.NAH,
                                src_text=es_t,
                                tgt_text=nah_t,
                                variant=NahuatlVariant.NCI,
                                orthography=Orthography.TRADITIONAL,
                                domain=Domain.DICTIONARY,
                                source="cortes_1765_guadalajara_pd",
                                attribution=attribution,
                                license=SpdxLicense.PUBLIC_DOMAIN,
                                morph_gloss=f"page={tr.page_number}|western_guadalajara",
                            )
                        )
                idx += 2
            else:
                idx += 1
    return records
