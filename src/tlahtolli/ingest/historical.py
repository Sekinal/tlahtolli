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


def extract_brinton_anp_poems_chunks(txt_path: Path, *, max_chars: int = 6_000) -> list[str]:
    """Extract the 27 bilingual poems section of Brinton (1887) and chunk cleanly."""
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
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
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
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
