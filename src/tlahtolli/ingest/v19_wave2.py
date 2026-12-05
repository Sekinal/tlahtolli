"""Deterministic parsers for Tlahtolli v1.9 Wave-2 digital, Pipil, USFM, MDC, CV27 & PD OCR.

Covers:
1. Wikimedia Incubator ``Wt/ppl/`` Pipil/Nawat Wiktionary (``CC-BY-SA-4.0``, trilingual glosses
   and full parallel example sentences ``ppl <-> ES/EN``).
2. Pipil/Nawat Wikipedia plaintext Parquet (``ppl.wikipedia.org``, ``CC-BY-SA-4.0``).
3. Living Dictionaries full JSON entries (``nahuatl`` + ``pipil``; ``research_all``).
4. Huasteca Oriental (``nhe``) Old Testament Parquet (``research_all``, ``Domain.RELIGIOUS``).
5. eBible USFM verse-aligned parallel ``NAH <-> ES`` Bibles (``nhx``, ``nsu``, ``nheNT`` aligned
   against ``spaRV1909``; ``research_all``, ``Domain.RELIGIOUS``).
6. ScriptureEarth born-digital rare-variant & OT PDFs (``nhm``, ``nuz``, ``ngu``, ``nhi``) +
   Codex VLM OCR traces for scanned ``ncl`` OT (Jonah & Daniel).
7. Mozilla Data Collective ``Tetelancingo Nahuatl`` (``CC-BY-NC-4.0``, ``nhi <-> ES`` spoken
   narratives in both traditional and modern orthographies).
8. Mozilla Common Voice Scripted Speech 27.0 (``CC0-1.0`` Public Domain; ``nhi``, ``ncx``, ``nlv``).
9. Public-Domain Codex VLM OCR traces:
   - Aubin (1893) *Histoire de la nation mexicaine / Codex Aubin 1576* (``nci <-> FR``, PD).
   - Biondelli (1869) *Glossarium Azteco-Latinum* (``nci <-> LA``, PD).
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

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
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_WIKI_FILE_RE = re.compile(r"\[\[(?:File|Image|Category):[^\]]+\]\]", re.I)
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_MAGIC_RE = re.compile(r"__[A-Z]+__|type=create|bgcolor=|preload=", re.I)

# USFM cleanup patterns
_USFM_FOOTNOTE_RE = re.compile(r"\\[fx]\s+.*?\\[fx]\*", re.S)
_USFM_ATTR_RE = re.compile(r"\|[a-z0-9_-]+=\"[^\"]*\"", re.I)
_USFM_INLINE_TAG_RE = re.compile(r"\\\+?[a-z0-9+]+\*?")
_USFM_BOOK_ID_RE = re.compile(r"^\\id\s+([A-Z0-9]{3})\b", re.M)
_USFM_CHAPTER_RE = re.compile(r"\\c\s+(\d+)")
_USFM_VERSE_RE = re.compile(r"\\v\s+(\d+(?:-\d+)?)\s+(.*?)(?=(?:\\v\s+\d|\\c\s+\d|\Z))", re.S)

# Biondelli 1869 Azteco-Latinum entry regex:
# e.g. "Hualquiça (ni), v. *ascendo, supernato.* Præt. onihualquiz."
_BIONDELLI_ENTRY_RE = re.compile(
    r"^([A-ZÁÉÍÓÚÑÇ][A-Za-záéíóúñçāēīōūĀĒĪŌŪ\-\s]{1,40}?)"
    r"(?:\s*\(([^)]{1,25})\))?,\s*"
    r"(?:(?:v|n|adj|adv|pron|prep|conj|interj|part|num|vel)\.?\s*)+"
    r"\*([^*]{2,200})\*"
    r"(?:\s*(Pr[æae]t\.?\s*[^.\n]{2,80}))?",
)
_BIONDELLI_HEADER_RE = re.compile(r"^[A-Z]{2,4}\s*[\u2003\u3000—\-⟷❧\s]+\d+")

_AUBIN_FOLIO_NUM_RE = re.compile(r"^\s*(\d{1,3})\.?\s*$")
_AUBIN_FR_PAGE_RE = re.compile(r"^##\s*Page\s+(\d{1,3})\b", re.I | re.M)


# ---------------------------------------------------------------------------
# 1. Wikimedia Incubator Wt/ppl/ Pipil/Nawat Wiktionary (CC-BY-SA-4.0)
# ---------------------------------------------------------------------------


def _clean_wikitext_line(text: str) -> str:
    text = _WIKI_FILE_RE.sub(" ", text)
    text = _WIKI_TEMPLATE_RE.sub(" ", text)
    text = _WIKI_LINK_RE.sub(r"\1", text)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"<[^>]+>", " ", text)
    return normalize_text(_WS_RE.sub(" ", text).strip())


def parse_incubator_wt_ppl(json_path: Path) -> list[DatasetRecord]:
    """Parse Wikimedia Incubator ``Wt/ppl/`` dump into ``ppl <-> ES/EN`` glosses & examples."""
    if not json_path.exists():
        return []
    pages = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str, str]] = set()
    seen_par: set[tuple[str, str, str]] = set()
    attribution = (
        "Wikimedia Incubator contributors — Pipil/Nawat Wiktionary (Wt/ppl, CC-BY-SA-4.0)."
    )

    for page in pages:
        title = str(page.get("title") or "")
        if not title.startswith("Wt/ppl/"):
            continue
        headword = title.removeprefix("Wt/ppl/").strip()
        if not headword or ":" in headword or headword.lower() in {"main page", "achtu amat"}:
            continue
        headword_clean = normalize_text(headword)
        if len(headword_clean) < 2 or has_ocr_garble(headword_clean):
            continue
        bucket = headword_clean.lstrip("-")[0].lower() if headword_clean.lstrip("-") else "x"
        wikitext = str(page.get("wikitext") or "")
        if not wikitext or wikitext.lstrip().lower().startswith("#redirect"):
            continue

        # Split sections by === Español === / === English ===
        sections: dict[str, str] = {}
        sec_matches = list(re.finditer(r"^={2,4}\s*([^=\n]+?)\s*={2,4}\s*$", wikitext, re.M))
        for idx, m in enumerate(sec_matches):
            sec_name = m.group(1).strip().lower()
            start = m.end()
            end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else len(wikitext)
            body = wikitext[start:end]
            if "español" in sec_name or "spanish" in sec_name:
                sections["es"] = body
            elif "english" in sec_name or "inglés" in sec_name:
                sections["en"] = body

        for lang_key, tgt_lang in (("es", LanguageCode.ES), ("en", LanguageCode.EN)):
            body = sections.get(lang_key)
            if not body:
                continue
            # Strip trailing categories
            body = re.sub(r"\[\[Category:[^\]]+\]\]", "", body, flags=re.I)
            raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
            got_gloss = False
            for p_idx, raw_p in enumerate(raw_paras):
                # Some pages put multiple colon-separated examples on consecutive lines
                # inside one paragraph; check line-by-line if lines have ":"
                lines = [ln.strip() for ln in raw_p.splitlines() if ln.strip()]
                if (
                    p_idx == 0
                    and not got_gloss
                    and not any(":" in ln and len(ln.split(":")[0].split()) >= 2 for ln in lines)
                ):
                    gloss = _clean_wikitext_line(" ".join(lines))
                    gloss = re.sub(r"^[#*:\s]+", "", gloss).strip()
                    if 2 <= len(gloss) <= 220 and not has_ocr_garble(gloss):
                        lk = (headword_clean.lower(), gloss.lower(), lang_key)
                        if lk not in seen_lex:
                            seen_lex.add(lk)
                            records.append(
                                DatasetRecord(
                                    doc_group=f"wt_ppl_{bucket}",
                                    tier=Tier.LEXICAL_MORPH,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=tgt_lang,
                                    src_text=headword_clean,
                                    tgt_text=gloss,
                                    variant=NahuatlVariant.PPL,
                                    orthography=Orthography.SEP,
                                    domain=Domain.DICTIONARY,
                                    source="wikimedia_incubator_wt_ppl",
                                    license=SpdxLicense.CC_BY_SA_4_0,
                                    attribution=attribution,
                                )
                            )
                        got_gloss = True
                    continue

                # Parse parallel example sentences ("Nawat sentence: Spanish/English translation")
                # Re-join wrapped continuation lines that don't contain ":"
                merged: list[str] = []
                for ln in lines:
                    if ":" in ln or not merged:
                        merged.append(ln)
                    else:
                        merged[-1] = merged[-1] + " " + ln
                for cand in merged:
                    if ":" not in cand:
                        continue
                    left, right = cand.split(":", 1)
                    ppl_s = _clean_wikitext_line(re.sub(r"^[#*•\-\s]+", "", left))
                    tr_s = _clean_wikitext_line(right)
                    if (
                        len(ppl_s.split()) < 3
                        or len(tr_s.split()) < 2
                        or has_ocr_garble(ppl_s)
                        or has_ocr_garble(tr_s)
                    ):
                        continue
                    if ppl_s.lower() == tr_s.lower():
                        continue
                    pk = (ppl_s.lower(), tr_s.lower(), lang_key)
                    if pk in seen_par:
                        continue
                    seen_par.add(pk)
                    records.append(
                        DatasetRecord(
                            doc_group=f"wt_ppl_ex_{bucket}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=tgt_lang,
                            src_text=ppl_s,
                            tgt_text=tr_s,
                            variant=NahuatlVariant.PPL,
                            orthography=Orthography.SEP,
                            domain=Domain.DICTIONARY,
                            source="wikimedia_incubator_wt_ppl_examples",
                            license=SpdxLicense.CC_BY_SA_4_0,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 2. Pipil/Nawat Wikipedia Plaintext Parquet (ppl.wikipedia.org, CC-BY-SA-4.0)
# ---------------------------------------------------------------------------


def parse_pipil_wikipedia_parquet(parquet_path: Path) -> list[DatasetRecord]:
    """Parse ``ppl.wikipedia.org`` plaintext Parquet (``CC-BY-SA-4.0``, ``ppl``)."""
    if not parquet_path.exists():
        return []
    tbl = pq.read_table(parquet_path)
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "Wikipedia contributors — Pipil/Nawat Wikipedia (ppl.wikipedia.org, CC-BY-SA-4.0)."
    )

    for idx, row in enumerate(tbl.to_pylist()):
        title = str(row.get("title") or "").strip()
        if ":" in title:
            continue
        raw = str(row.get("text") or "").strip()
        if not raw or _WIKI_MAGIC_RE.search(raw):
            continue
        raw = re.sub(r"={2,5}\s*([^=\n]+?)\s*={2,5}", r"\1. ", raw)
        text = normalize_text(_WS_RE.sub(" ", raw).strip())
        if len(text.split()) < 12 or has_ocr_garble(text):
            continue
        if (
            _stopword_ratio(text, _ES_STOPWORDS) > 0.25
            or _stopword_ratio(text, _EN_STOPWORDS) > 0.20
        ):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"pplwiki_{idx // 10}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                tgt_lang=None,
                src_text=text,
                tgt_text=None,
                variant=NahuatlVariant.PPL,
                orthography=Orthography.SEP,
                domain=Domain.ENCYCLOPEDIC,
                source="wikipedia_ppl_2026",
                license=SpdxLicense.CC_BY_SA_4_0,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 3. Living Dictionaries JSONL (nahuatl + pipil; research_all)
# ---------------------------------------------------------------------------


def parse_living_dictionaries_jsonl(
    jsonl_path: Path,
    *,
    variant: NahuatlVariant,
    source_name: str,
) -> list[DatasetRecord]:
    """Parse Living Dictionaries full entry JSONL into lexical records with morphology."""
    if not jsonl_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    attribution = f"Living Tongues Institute — Living Dictionaries ({source_name}; research only)."

    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        entry = obj.get("entry") or obj
        main = entry.get("main") or {}
        lex_dict = main.get("lexeme") or {}
        hw = ""
        if isinstance(lex_dict, dict):
            hw = str(lex_dict.get("default") or next(iter(lex_dict.values()), "") or "")
        elif isinstance(lex_dict, str):
            hw = lex_dict
        hw = normalize_text(_WS_RE.sub(" ", hw).strip())
        if len(hw) < 2 or has_ocr_garble(hw):
            continue
        morph_raw = main.get("morphology")
        morph = normalize_text(str(morph_raw).strip()) if morph_raw else None
        bucket = hw.lstrip("-")[0].lower() if hw.lstrip("-") else "x"

        for sense in entry.get("senses") or []:
            glosses = sense.get("glosses") or {}
            if not isinstance(glosses, dict):
                continue
            for lang_key, tgt_lang in (("es", LanguageCode.ES), ("en", LanguageCode.EN)):
                g_raw = glosses.get(lang_key)
                if not g_raw:
                    continue
                gloss = normalize_text(_WS_RE.sub(" ", str(g_raw).strip()))
                if len(gloss) < 2 or has_ocr_garble(gloss):
                    continue
                k = (hw.lower(), gloss.lower(), lang_key)
                if k in seen:
                    continue
                seen.add(k)
                records.append(
                    DatasetRecord(
                        doc_group=f"livingdict_{source_name}_{bucket}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=tgt_lang,
                        src_text=hw,
                        tgt_text=gloss,
                        variant=variant,
                        orthography=Orthography.ACK if "ā" in hw or "ē" in hw else Orthography.SEP,
                        domain=Domain.DICTIONARY,
                        source=f"living_dictionaries_{source_name}",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                        morph_gloss=morph,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 4. Huasteca Oriental (nhe) Old Testament Parquet (research_all)
# ---------------------------------------------------------------------------


def parse_nhe_old_testament_parquet(parquet_path: Path) -> list[DatasetRecord]:
    """Parse Huasteca Oriental (``nhe``) Old Testament Parquet into ``CPT_MONO`` records."""
    if not parquet_path.exists():
        return []
    tbl = pq.read_table(parquet_path)
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "Biblia Antiguo Testamento Náhuatl de la Huasteca Oriental (nhe; research only)."

    for idx, row in enumerate(tbl.to_pylist()):
        book = str(row.get("Source") or "ot").strip().lower().replace(" ", "_")
        raw = str(row.get("Text") or "").strip()
        cleaned = normalize_text(_WS_RE.sub(" ", raw).strip())
        if not _is_strict_nahuatl(cleaned, min_words=8, min_nah_density=0.22):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"nhe_ot_{book}_{idx // 15}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                tgt_lang=None,
                src_text=cleaned,
                tgt_text=None,
                variant=NahuatlVariant.NHE,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.RELIGIOUS,
                source="nhe_old_testament_bible",
                license=SpdxLicense.UNKNOWN,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 5. eBible USFM Verse-Aligned Parallel Bibles (nhx, nsu, nheNT <-> spaRV1909)
# ---------------------------------------------------------------------------


def _extract_usfm_verses(zip_path: Path) -> dict[tuple[str, int, str], str]:
    """Extract ``(book_id, chapter, verse) -> clean_text`` from an eBible ``*_usfm.zip``."""
    verses: dict[tuple[str, int, str], str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith((".usfm", ".sfm")):
                continue
            raw = zf.read(name).decode("utf-8", errors="replace")
            bm = _USFM_BOOK_ID_RE.search(raw)
            if not bm:
                continue
            book_id = bm.group(1).upper()
            # Split by chapters
            chap_splits = list(_USFM_CHAPTER_RE.finditer(raw))
            for ci, cm in enumerate(chap_splits):
                chap_num = int(cm.group(1))
                c_start = cm.end()
                c_end = chap_splits[ci + 1].start() if ci + 1 < len(chap_splits) else len(raw)
                chap_body = raw[c_start:c_end]
                for vm in _USFM_VERSE_RE.finditer(chap_body):
                    v_num = vm.group(1).strip()
                    v_raw = vm.group(2)
                    # Cut off section headings (\s1, \s2, \r, \ms) that belong to next section
                    v_raw = re.split(r"\\(?:s\d?|ms\d?|mr|r|d)\b", v_raw, maxsplit=1)[0]
                    v_raw = _USFM_FOOTNOTE_RE.sub(" ", v_raw)
                    v_raw = _USFM_ATTR_RE.sub("", v_raw)
                    v_raw = _USFM_INLINE_TAG_RE.sub(" ", v_raw)
                    cleaned = normalize_text(_WS_RE.sub(" ", v_raw).strip())
                    if cleaned and not has_ocr_garble(cleaned):
                        verses[(book_id, chap_num, v_num)] = cleaned
    return verses


def parse_ebible_usfm_parallel(
    nah_usfm_zip: Path,
    spa_usfm_zip: Path,
    *,
    variant: NahuatlVariant,
    source_name: str,
    orthography: Orthography = Orthography.SEP,
) -> list[DatasetRecord]:
    """Parse an eBible ``*_usfm.zip`` and align verse-for-verse against Spanish ``spaRV1909``."""
    if not nah_usfm_zip.exists() or not spa_usfm_zip.exists():
        return []
    nah_verses = _extract_usfm_verses(nah_usfm_zip)
    spa_verses = _extract_usfm_verses(spa_usfm_zip)
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        f"eBible.org — {source_name} ({variant.value}) aligned with spaRV1909 (research only)."
    )

    for (book_id, chap, v_num), nah_txt in sorted(nah_verses.items()):
        if len(nah_txt.split()) < 3:
            continue
        k = nah_txt.lower()
        if k in seen:
            continue
        seen.add(k)
        # Resolve verse ranges like "1-2" by concatenating Spanish verses if present
        spa_txt = spa_verses.get((book_id, chap, v_num))
        if not spa_txt and "-" in v_num:
            parts = v_num.split("-", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                joined = [
                    spa_verses[(book_id, chap, str(n))]
                    for n in range(int(parts[0]), int(parts[1]) + 1)
                    if (book_id, chap, str(n)) in spa_verses
                ]
                if joined:
                    spa_txt = " ".join(joined)

        if spa_txt and len(spa_txt.split()) >= 3:
            records.append(
                DatasetRecord(
                    doc_group=f"{source_name}_{book_id}_c{chap}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.ES,
                    src_text=nah_txt,
                    tgt_text=spa_txt,
                    variant=variant,
                    orthography=orthography,
                    domain=Domain.RELIGIOUS,
                    source=source_name,
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
        else:
            records.append(
                DatasetRecord(
                    doc_group=f"{source_name}_{book_id}_c{chap}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=nah_txt,
                    tgt_text=None,
                    variant=variant,
                    orthography=orthography,
                    domain=Domain.RELIGIOUS,
                    source=source_name,
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 6. ScriptureEarth Born-Digital Rare-Variant & OT PDFs + Scanned NCL Traces
# ---------------------------------------------------------------------------


def parse_scriptureearth_pdf_dir(
    root_dir: Path,
) -> list[DatasetRecord]:
    """Parse born-digital ScriptureEarth PDFs under ``root_dir/<iso>/*.pdf``."""
    variant_map = {
        "nhm": (NahuatlVariant.NHM, Orthography.SEP),
        "nuz": (NahuatlVariant.NUZ, Orthography.TRADITIONAL),
        "ngu": (NahuatlVariant.NGU, Orthography.SEP),
        "nhi": (NahuatlVariant.NHI, Orthography.TRADITIONAL),
    }
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    for code, (var, ortho) in variant_map.items():
        vdir = root_dir / code
        if not vdir.is_dir():
            continue
        attr = f"ScriptureEarth / La Liga Bíblica — {code} born-digital PDFs (research only)."
        for pdf in sorted(vdir.glob("*.pdf")):
            raw = subprocess.run(
                ["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=False
            ).stdout
            if len(raw.split()) < 100:
                continue
            pages = raw.split("\f")
            for p_idx, pg in enumerate(pages):
                # Strip isolated page numbers & running headers
                clean_lines: list[str] = []
                for ln in pg.splitlines():
                    s = ln.strip()
                    if not s or re.fullmatch(r"\d{1,4}", s):
                        continue
                    if any(
                        kw in s.lower()
                        for kw in (
                            "©la liga bíblica",
                            "liga bíblica",
                            "sagradas escrituras para todos",
                            "derechos reservados",
                            "versión electrónica",
                            "scriptureearth.org",
                            "isbn",
                        )
                    ):
                        continue
                    clean_lines.append(s)
                if not clean_lines:
                    continue
                # Join into paragraphs separated by blank lines or chunk ~12 lines
                block = normalize_text(_WS_RE.sub(" ", " ".join(clean_lines)).strip())
                if not _is_strict_nahuatl(
                    block, min_words=10, min_nah_density=0.22, max_es_ratio=0.14
                ):
                    continue
                k = block.lower()
                if k in seen:
                    continue
                seen.add(k)
                records.append(
                    DatasetRecord(
                        doc_group=f"scriptureearth_{code}_{pdf.stem}_p{p_idx // 5}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=block,
                        tgt_text=None,
                        variant=var,
                        orthography=ortho,
                        domain=Domain.RELIGIOUS,
                        source=f"scriptureearth_{code}_{pdf.stem}",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
    return records


def parse_scriptureearth_ncl_ot_traces(traces_path: Path) -> list[DatasetRecord]:
    """Parse Codex VLM OCR traces for scanned ScriptureEarth Michoacán (``ncl``) Jonah & Daniel."""
    if not traces_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "ScriptureEarth / La Liga Bíblica — El libro de Jonás & Daniel en Náhuatl de Michoacán "
        "(ncl, VLM OCR; research only)."
    )

    for line in traces_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            tr = OcrTraceRecord.model_validate_json(line)
        except ValueError:
            continue
        text = (tr.corrected_markdown or tr.raw_markdown).strip()
        if not text or text == "[blank]":
            continue
        # Strip markdown headings & page numbers
        lines = [
            re.sub(r"^#+\s*", "", ln).strip()
            for ln in text.splitlines()
            if ln.strip() and not re.fullmatch(r"[—\-\s]*\d{1,3}[—\-\s]*", ln.strip())
        ]
        cleaned = normalize_text(_WS_RE.sub(" ", " ".join(lines)).strip())
        if not _is_strict_nahuatl(cleaned, min_words=8, min_nah_density=0.20, max_es_ratio=0.18):
            continue
        k = cleaned.lower()
        if k in seen:
            continue
        seen.add(k)
        records.append(
            DatasetRecord(
                doc_group=f"scriptureearth_ncl_{Path(tr.source_pdf).stem}_p{tr.page_number // 5}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                tgt_lang=None,
                src_text=cleaned,
                tgt_text=None,
                variant=NahuatlVariant.NCL,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.RELIGIOUS,
                source="scriptureearth_ncl_ot_jonas_daniel",
                license=SpdxLicense.UNKNOWN,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 7. Mozilla Data Collective Tetelancingo Nahuatl TSV (CC-BY-NC-4.0, nhi)
# ---------------------------------------------------------------------------


def parse_mdc_tetelancingo_tsv(tsv_path: Path) -> list[DatasetRecord]:
    """Parse MDC ``tetelancingo_nahuatl/corpus.tsv`` (``CC-BY-NC-4.0``, ``nhi <-> ES``)."""
    if not tsv_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Kaltepetlahtol / Mozilla Data Collective — Tetelancingo Nahuatl Spoken Corpus "
        "(nhi, CC-BY-NC-4.0)."
    )

    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            speaker = str(row.get("speaker") or "spk").strip()
            es = normalize_text(_WS_RE.sub(" ", str(row.get("spanish_sentence") or "").strip()))
            trad = normalize_text(_WS_RE.sub(" ", str(row.get("sentence") or "").strip()))
            mod = normalize_text(_WS_RE.sub(" ", str(row.get("original_sentence") or "").strip()))

            for nah, ortho, tag in (
                (trad, Orthography.TRADITIONAL, "trad"),
                (mod, Orthography.INALI, "mod"),
            ):
                if len(nah.split()) < 2 or has_ocr_garble(nah):
                    continue
                if es and len(es.split()) >= 2 and not has_ocr_garble(es):
                    key = (nah.lower(), es.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"mdc_tetelancingo_{speaker}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah,
                            tgt_text=es,
                            variant=NahuatlVariant.NHI,
                            orthography=ortho,
                            domain=Domain.CONVERSATIONAL,
                            source=f"mdc_tetelancingo_nhi_{tag}",
                            license=SpdxLicense.CC_BY_NC_4_0,
                            attribution=attribution,
                        )
                    )
                else:
                    key = (nah.lower(), "")
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"mdc_tetelancingo_{speaker}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=nah,
                            tgt_text=None,
                            variant=NahuatlVariant.NHI,
                            orthography=ortho,
                            domain=Domain.CONVERSATIONAL,
                            source=f"mdc_tetelancingo_nhi_{tag}",
                            license=SpdxLicense.CC_BY_NC_4_0,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 8. Mozilla Common Voice Scripted Speech 27.0 (CC0-1.0, nhi / ncx / nlv)
# ---------------------------------------------------------------------------


def parse_common_voice_v27_dir(
    root_dir: Path,
    *,
    variant: NahuatlVariant,
) -> list[DatasetRecord]:
    """Parse Mozilla Common Voice 27.0 TSVs (``CC0-1.0`` Public Domain) for one locale."""
    if not root_dir.is_dir():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        f"Mozilla Common Voice Scripted Speech 27.0 — {variant.value} (CC0-1.0 Public Domain)."
    )
    allowed_tsvs = {
        "validated.tsv",
        "train.tsv",
        "dev.tsv",
        "test.tsv",
        "other.tsv",
        "validated_sentences.tsv",
        "unvalidated_sentences.tsv",
    }

    for tsv in sorted(root_dir.rglob("*.tsv")):
        if tsv.name not in allowed_tsvs:
            continue
        with tsv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for idx, row in enumerate(reader):
                sent = normalize_text(_WS_RE.sub(" ", str(row.get("sentence") or "").strip()))
                if len(sent.split()) < 3 or has_ocr_garble(sent):
                    continue
                if (
                    _stopword_ratio(sent, _ES_STOPWORDS) > 0.30
                    or _stopword_ratio(sent, _EN_STOPWORDS) > 0.25
                ):
                    continue
                k = sent.lower()
                if k in seen:
                    continue
                seen.add(k)
                client = str(row.get("client_id") or "")[:12] or f"grp{idx // 50}"
                records.append(
                    DatasetRecord(
                        doc_group=f"cv27_{variant.value}_{client}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=sent,
                        tgt_text=None,
                        variant=variant,
                        orthography=Orthography.INALI,
                        domain=Domain.CONVERSATIONAL,
                        source=f"common_voice_v27_{variant.value}",
                        license=SpdxLicense.CC0_1_0,
                        attribution=attribution,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 9. Public-Domain VLM OCR: Aubin (1893) Codex Aubin 1576 (nci <-> FR)
# ---------------------------------------------------------------------------


def parse_aubin_1893_codex_traces(traces_path: Path) -> list[DatasetRecord]:
    """Parse Aubin (1893) *Codex Aubin 1576* VLM OCR traces (Public Domain, ``nci <-> FR``)."""
    if not traces_path.exists():
        return []
    traces: list[OcrTraceRecord] = []
    for line in traces_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            traces.append(OcrTraceRecord.model_validate_json(line))
        except ValueError:
            continue
    traces.sort(key=lambda t: t.page_number)

    nah_folios: dict[int, str] = {}
    fr_folios: dict[int, list[str]] = {}
    current_fr_folio: int | None = None

    for tr in traces:
        txt = (tr.corrected_markdown or tr.raw_markdown).strip()
        if not txt or txt == "[blank]":
            continue
        if tr.page_number <= 168:
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if not lines:
                continue
            m = _AUBIN_FOLIO_NUM_RE.match(lines[0])
            folio = int(m.group(1)) if m else tr.page_number
            body_lines = lines[1:] if m else lines
            # Rejoin hyphenated Colonial line breaks
            joined = re.sub(r"-\s*\n\s*", "", "\n".join(body_lines))
            cleaned = normalize_text(_WS_RE.sub(" ", joined).strip())
            if (
                len(cleaned.split()) >= 5
                and not has_ocr_garble(cleaned)
                and _stopword_ratio(cleaned, _ES_STOPWORDS) <= 0.25
            ):
                nah_folios[folio] = cleaned
        else:
            # French translation section with "## Page N" headers
            parts = _AUBIN_FR_PAGE_RE.split(txt)
            # parts = [prefix, num1, body1, num2, body2, ...]
            if parts[0].strip() and current_fr_folio is not None:
                fr_folios.setdefault(current_fr_folio, []).append(parts[0].strip())
            for i in range(1, len(parts) - 1, 2):
                current_fr_folio = int(parts[i])
                fr_folios.setdefault(current_fr_folio, []).append(parts[i + 1].strip())

    records: list[DatasetRecord] = []
    attribution = (
        "Joseph Marius Alexis Aubin (1893), Histoire de la nation mexicaine (Codex Aubin 1576), "
        "Public Domain."
    )
    for folio, nah_txt in sorted(nah_folios.items()):
        fr_chunks = fr_folios.get(folio)
        fr_txt = ""
        if fr_chunks:
            raw_fr = " ".join(fr_chunks)
            raw_fr = re.sub(r"—\s*\d+\s*—", " ", raw_fr)
            raw_fr = raw_fr.replace("*", "")
            fr_txt = normalize_text(_WS_RE.sub(" ", raw_fr).strip())

        if fr_txt and len(fr_txt.split()) >= 5 and not has_ocr_garble(fr_txt):
            records.append(
                DatasetRecord(
                    doc_group=f"aubin_1893_codex_f{folio // 10}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.FR,
                    src_text=nah_txt,
                    tgt_text=fr_txt,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source="aubin_1893_codex_fr_nci_pd",
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    attribution=attribution,
                )
            )
        else:
            records.append(
                DatasetRecord(
                    doc_group=f"aubin_1893_codex_f{folio // 10}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=nah_txt,
                    tgt_text=None,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source="aubin_1893_codex_fr_nci_pd",
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 10. Public-Domain VLM OCR: Biondelli (1869) Glossarium Azteco-Latinum (nci <-> LA)
# ---------------------------------------------------------------------------


def parse_biondelli_1869_glossarium_traces(traces_path: Path) -> list[DatasetRecord]:
    """Parse Biondelli (1869) *Glossarium Azteco-Latinum* VLM OCR traces (PD, ``nci <-> LA``)."""
    if not traces_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Bernardino Biondelli (1869), Glossarium Azteco-Latinum et Latino-Aztecum, Public Domain."
    )

    for line in traces_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            tr = OcrTraceRecord.model_validate_json(line)
        except ValueError:
            continue
        # Pages 9..139 are Azteco-Latinum (Nahuatl headword -> Latin gloss)
        if not (9 <= tr.page_number <= 139):
            continue
        txt = (tr.corrected_markdown or tr.raw_markdown).strip()
        if not txt or txt == "[blank]":
            continue
        for para in re.split(r"\n\s*\n+", txt):
            flat = _WS_RE.sub(" ", para).strip()
            if not flat or _BIONDELLI_HEADER_RE.match(flat):
                continue
            m = _BIONDELLI_ENTRY_RE.match(flat)
            if not m:
                continue
            hw = normalize_text(m.group(1).strip())
            pron = (m.group(2) or "").strip()
            latin = normalize_text(m.group(3).strip().rstrip("."))
            praet = normalize_text((m.group(4) or "").strip())
            if len(hw) < 2 or len(latin) < 2 or has_ocr_garble(hw) or has_ocr_garble(latin):
                continue
            k = (hw.lower(), latin.lower())
            if k in seen:
                continue
            seen.add(k)
            morph_parts = [p for p in (f"({pron})" if pron else "", praet) if p]
            morph_gloss = " ".join(morph_parts) or None
            bucket = hw[0].lower() if hw[0].isalpha() else "x"
            records.append(
                DatasetRecord(
                    doc_group=f"biondelli_1869_{bucket}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.LA,
                    src_text=hw,
                    tgt_text=latin,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.DICTIONARY,
                    source="biondelli_1869_glossarium_pd",
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    attribution=attribution,
                    morph_gloss=morph_gloss,
                )
            )
    return records
