"""Deterministic parsers for Tlahtolli v1.6 archival, institutional, and open-web sources.

Covers:
1. University of Oregon Early Nahuatl Library (trilingual colonial tables; research_all).
2. University of Oregon Online Nahuatl Dictionary (~25k entries; research_all).
3. Copenhagen Nahuatl Dictionary Project — CoNDiP (roots, words, analyzed colonial texts;
   research_all).
4. Universal Dependencies & Tetelahtzincocah CoNLL-U/CoNLL parallel corpora (``azz``, ``nhi``;
   CC-BY-SA-4.0 for UD -> open_share_alike, NOASSERTION for Tetelahtzincocah -> research_all).
5. Kaikki.org English Wiktionary Nahuan JSONL dumps (``nci``, ``nhn``, ``nch``, ``nhe``, ``nhg``;
   CC-BY-SA-3.0 -> open_share_alike).
6. Nahuatl Wiktionary XML dump (``nahwiktionary``; CC-BY-SA-4.0 -> open_share_alike).
7. CLDF wordlists (Lexibank Uto-Aztecan & Intercontinental Dictionary Series; CC-BY-4.0 -> apache2).
8. Tlaxcalteca Parallel Corpus CSV (``nhn``, CC-BY-NC-4.0 -> research_all) & Aulex Nah-ES zip.
9. Born-digital University of Warsaw *Totlahtol* books & INALI PDFs (``nhe``, ``nhn``, ``ngu``).
10. Wave 9 Public-Domain pre-1929 Archive.org OCR traces (``Public-Domain`` -> apache2).
"""

from __future__ import annotations

import bz2
import csv
import html as html_lib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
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
        "ahora",
        "siempre",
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
        "ese",
        "esa",
        "eso",
        "unos",
        "unas",
        "uno",
        "dos",
        "tres",
        "sí",
        "no",
        "ni",
        "o",
        "ya",
        "le",
        "me",
        "te",
        "si",
        "qué",
        "cómo",
        "dónde",
        "cuándo",
        "quién",
        "están",
        "está",
        "eran",
        "era",
        "habían",
        "fueron",
        "ser",
        "hacer",
        "tener",
        "decir",
        "puede",
        "pueden",
        "debe",
        "según",
        "hacia",
        "bajo",
        "contra",
        "durante",
        "mediante",
        "aunque",
        "mientras",
        "además",
    }
)

_EN_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "and",
        "to",
        "is",
        "that",
        "for",
        "it",
        "as",
        "was",
        "with",
        "be",
        "at",
        "by",
        "this",
        "have",
        "from",
        "or",
        "one",
        "had",
        "but",
        "not",
        "what",
        "all",
        "were",
        "we",
        "when",
        "your",
        "can",
        "said",
        "there",
        "which",
        "she",
        "their",
        "will",
        "other",
        "about",
        "out",
        "many",
        "then",
        "them",
        "these",
        "some",
        "would",
        "into",
        "has",
        "more",
        "her",
        "two",
        "they",
        "are",
        "his",
        "been",
        "also",
        "between",
        "where",
        "such",
        "through",
        "most",
        "very",
    }
)

_NAH_MARKERS = re.compile(
    r"(?:tl|tz|hu|qu|kw|ts|ch|lli\b|tli\b|tla|tle|tlo|cuau|xoch|tepe|calli|"
    r"\bin\b|\byn\b|\bihuan\b|\byhuan\b|\biwan\b|\bhuan\b|"
    r"\btlen\b|\bamo\b|\bax\b|\bcampa\b|\bkampa\b|\bipan\b|\bpan\b|\bica\b|\bika\b|"
    r"\bnochi\b|\bquema\b|\bkema\b|\bni[a-z]{3,}|\bti[a-z]{3,}|\bqui[a-z]{3,}|\bki[a-z]{3,})",
    re.IGNORECASE,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_OND_CITATION_RE = re.compile(
    r"\s+(?:James Lockhart|Frances Karttunen|Alonso de Molina|Horacio Carochi|"
    r"Rémi Siméon|John Bierhorst|Louise M\. Burkhart|Stephanie Wood|Una Canger|"
    r"Jonathan D\. Amith|R\. Joe Campbell|Barry D\. Sell|Arthur J\. O\. Anderson|"
    r"Bernardino de Sahagún|Fray Alonso de Molina|IDIEZ|See an image|"
    r"http://|https://).*$",
    re.DOTALL,
)
_CANGER_VOWEL_MAP = str.maketrans(
    {"ä": "ā", "ë": "ē", "ï": "ī", "ö": "ō", "Ä": "Ā", "Ë": "Ē", "Ï": "Ī", "Ö": "Ō"}
)
_CANGER_FOOTNOTE_RE = re.compile(r"#\d+|\*")
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]")
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WIKI_FILE_RE = re.compile(
    r"\[\[(?:File|Image|Archivo|Ixiptli|Category|Categoría):[^\]]+\]\]",
    re.IGNORECASE,
)


def _clean_html(raw: str) -> str:
    txt = _HTML_TAG_RE.sub(" ", raw)
    txt = html_lib.unescape(txt)
    return normalize_text(_WS_RE.sub(" ", txt).strip())


def _stopword_ratio(text: str, stopwords: frozenset[str]) -> float:
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīō]+", text.lower())
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in stopwords) / len(toks)


# Public aliases for reuse by downstream ingestors.
ES_STOPWORDS = _ES_STOPWORDS
EN_STOPWORDS = _EN_STOPWORDS
NAH_MARKERS = _NAH_MARKERS
stopword_ratio = _stopword_ratio


def _is_clean_nahuatl(text: str, *, min_words: int = 3) -> bool:
    words = text.split()
    if len(words) < min_words:
        return False
    if has_ocr_garble(text):
        return False
    if _stopword_ratio(text, _ES_STOPWORDS) > 0.24:
        return False
    if _stopword_ratio(text, _EN_STOPWORDS) > 0.22:
        return False
    return bool(_NAH_MARKERS.search(text))


# ---------------------------------------------------------------------------
# 1. University of Oregon Early Nahuatl Library (ENL)
# ---------------------------------------------------------------------------


def parse_enl_oregon_dir(html_dir: Path) -> list[DatasetRecord]:
    """Parse trilingual colonial tables from Early Nahuatl Library HTML snapshots."""
    records: list[DatasetRecord] = []
    attribution = (
        "University of Oregon Wired Humanities — Early Nahuatl Library "
        "(https://enl.wired-humanities.org; research only)."
    )
    table_re = re.compile(r"<table[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
    row_re = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
    cell_re = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)

    for html_path in sorted(html_dir.glob("*.html")):
        raw = html_path.read_text(encoding="utf-8", errors="replace")
        m_tbl = table_re.search(raw)
        if not m_tbl:
            continue
        rows = row_re.findall(m_tbl.group(1))
        if len(rows) < 2:
            continue
        headers = [_clean_html(c).lower() for c in cell_re.findall(rows[0])]
        nah_idx = next((i for i, h in enumerate(headers) if "transcription" in h), None)
        en_idx = next((i for i, h in enumerate(headers) if "english" in h), None)
        es_idx = next((i for i, h in enumerate(headers) if "spanish" in h), None)
        if nah_idx is None:
            continue

        doc_slug = html_path.stem
        hdr_re = re.compile(
            r"^\s*\[(?:Transcription|Translation|Paleography|Spanish|English|Nahuatl)[^\]]*\]\s*",
            re.IGNORECASE,
        )
        for r_html in rows[1:]:
            cells = [hdr_re.sub("", _clean_html(c)).strip() for c in cell_re.findall(r_html)]
            if nah_idx >= len(cells):
                continue
            nah = cells[nah_idx]
            if len(nah.split()) < 4 or has_ocr_garble(nah):
                continue

            if en_idx is not None and en_idx < len(cells):
                en = cells[en_idx]
                if len(en.split()) >= 4 and not has_ocr_garble(en):
                    records.append(
                        DatasetRecord(
                            doc_group=f"enl_oregon_{doc_slug}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.EN,
                            src_text=nah,
                            tgt_text=en,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.HISTORICAL,
                            source=f"enl_oregon_{doc_slug}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
            if es_idx is not None and es_idx < len(cells):
                es = cells[es_idx]
                if len(es.split()) >= 4 and not has_ocr_garble(es):
                    records.append(
                        DatasetRecord(
                            doc_group=f"enl_oregon_{doc_slug}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah,
                            tgt_text=es,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.HISTORICAL,
                            source=f"enl_oregon_{doc_slug}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 2. University of Oregon Online Nahuatl Dictionary (OND)
# ---------------------------------------------------------------------------


def parse_ond_oregon_jsonl(jsonl_path: Path) -> list[DatasetRecord]:
    """Parse Online Nahuatl Dictionary JSONL entries into clean lexical records."""
    records: list[DatasetRecord] = []
    attribution = (
        "University of Oregon Wired Humanities — Online Nahuatl Dictionary "
        "(https://nahuatl.wired-humanities.org; research only)."
    )
    seen: set[tuple[str, str]] = set()
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        hw = normalize_text(str(obj.get("headword", "")).strip().rstrip("."))
        tr_raw = str(obj.get("translation_en", "")).strip()
        tr = normalize_text(_OND_CITATION_RE.sub("", tr_raw).strip().rstrip(".,;"))
        if not hw or not tr or len(hw) < 2 or len(tr) < 2:
            continue
        if has_ocr_garble(hw) or has_ocr_garble(tr):
            continue
        key = (hw.lower(), tr.lower())
        if key in seen:
            continue
        seen.add(key)
        bucket = hw[0].lower() if hw[0].isalpha() else "other"
        records.append(
            DatasetRecord(
                doc_group=f"ond_oregon_{bucket}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.EN,
                src_text=hw,
                tgt_text=tr,
                variant=NahuatlVariant.NCI,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY,
                source="ond_oregon_dictionary",
                license=SpdxLicense.UNKNOWN,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 3. Copenhagen Nahuatl Dictionary Project (CoNDiP)
# ---------------------------------------------------------------------------


def _clean_canger_text(raw: str) -> str:
    txt = _CANGER_FOOTNOTE_RE.sub("", raw)
    txt = txt.translate(_CANGER_VOWEL_MAP)
    txt = _WS_RE.sub(" ", txt).strip()
    return normalize_text(txt)


def parse_condip_dir(repo_dir: Path) -> list[DatasetRecord]:
    """Parse CoNDiP roots, words (EN & ES), and analyzed 16th-century texts."""
    records: list[DatasetRecord] = []
    attribution = (
        "Una Canger & Michael Thomsen — Copenhagen Nahuatl Dictionary Project (CoNDiP; "
        "https://github.com/Maunus/CONDIP; research only)."
    )
    dict_path = repo_dir / "site" / "data" / "dictionary.json"
    if dict_path.exists():
        dj = json.loads(dict_path.read_text(encoding="utf-8"))
        for entry in dj.get("words", []):
            if not isinstance(entry, list) or len(entry) < 7:
                continue
            nor = _clean_canger_text(str(entry[2] or "").lstrip("-"))
            ort = normalize_text(str(entry[3] or "").strip())
            hw = nor if nor and len(nor) >= 2 else ort
            eng = normalize_text(str(entry[5] or "").strip())
            spa = normalize_text(str(entry[6] or "").strip())
            if not hw or len(hw) < 2 or has_ocr_garble(hw):
                continue
            ortho = Orthography.ACK if any(c in hw for c in "āēīōĀĒĪŌ") else Orthography.TRADITIONAL
            bucket = hw[0].lower() if hw[0].isalpha() else "other"
            if eng and len(eng) >= 2 and not has_ocr_garble(eng):
                records.append(
                    DatasetRecord(
                        doc_group=f"condip_dict_{bucket}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.EN,
                        src_text=hw,
                        tgt_text=eng,
                        variant=NahuatlVariant.NCI,
                        orthography=ortho,
                        domain=Domain.DICTIONARY,
                        source="condip_canger_dictionary",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
            if spa and len(spa) >= 2 and not has_ocr_garble(spa):
                records.append(
                    DatasetRecord(
                        doc_group=f"condip_dict_{bucket}",
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.ES,
                        src_text=hw,
                        tgt_text=spa,
                        variant=NahuatlVariant.NCI,
                        orthography=ortho,
                        domain=Domain.DICTIONARY,
                        source="condip_canger_dictionary",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )

    texts_path = repo_dir / "site" / "data" / "texts.json"
    if texts_path.exists():
        tj = json.loads(texts_path.read_text(encoding="utf-8"))
        src_map = {
            int(s[0]): str(s[1])
            for s in tj.get("sources", [])
            if isinstance(s, list) and len(s) >= 2
        }
        for s in tj.get("sentences", []):
            if not isinstance(s, list) or len(s) < 9:
                continue
            tra_raw = str(s[6] or "")
            pal_raw = str(s[7] or "")
            eng_raw = str(s[8] or "")
            if pal_raw.startswith("$") or eng_raw.startswith("$") or tra_raw.startswith("<"):
                continue
            nah = _clean_canger_text(pal_raw)
            eng = normalize_text(_WS_RE.sub(" ", eng_raw).strip())
            if len(nah.split()) < 3 or len(eng.split()) < 3:
                continue
            if has_ocr_garble(nah) or has_ocr_garble(eng):
                continue
            if _stopword_ratio(nah, _ES_STOPWORDS) > 0.30:
                continue
            book_code = src_map.get(int(s[1]), "CONDIP")
            ortho = (
                Orthography.ACK if any(c in nah for c in "āēīōĀĒĪŌ") else Orthography.TRADITIONAL
            )
            records.append(
                DatasetRecord(
                    doc_group=f"condip_texts_{book_code.lower()}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.EN,
                    src_text=nah,
                    tgt_text=eng,
                    variant=NahuatlVariant.NCI,
                    orthography=ortho,
                    domain=Domain.HISTORICAL,
                    source=f"condip_texts_{book_code.lower()}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 4. Universal Dependencies & Tetelahtzincocah CoNLL-U/CoNLL Parallel Corpora
# ---------------------------------------------------------------------------


def parse_conllu_parallel(
    conll_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    license_spdx: SpdxLicense,
    attribution: str,
    orthography: Orthography = Orthography.UNKNOWN,
    domain: Domain = Domain.CONVERSATIONAL,
) -> list[DatasetRecord]:
    """Parse CoNLL-U or CoNLL blocks containing ``# text`` and Spanish/English translations."""
    records: list[DatasetRecord] = []
    raw = conll_path.read_text(encoding="utf-8", errors="replace")
    doc_group = f"{source}_{conll_path.stem}"
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        nah = ""
        es = ""
        en = ""
        for ln in block.splitlines():
            if ln.startswith("# text = "):
                nah = normalize_text(ln[9:].strip())
            elif ln.startswith("# text[spa] = "):
                es = normalize_text(ln[14:].strip())
            elif ln.startswith("# text_es = "):
                es = normalize_text(ln[12:].strip())
            elif ln.startswith("# text[es] = "):
                es = normalize_text(ln[13:].strip())
            elif ln.startswith("# text[eng] = "):
                en = normalize_text(ln[14:].strip())
            elif ln.startswith("# text_en = "):
                en = normalize_text(ln[12:].strip())
            elif ln.startswith("# text[en] = "):
                en = normalize_text(ln[13:].strip())

        if not nah or len(nah.split()) < 2 or has_ocr_garble(nah):
            continue
        if es and len(es.split()) >= 2 and not has_ocr_garble(es):
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.ES,
                    src_text=nah,
                    tgt_text=es,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
        if en and len(en.split()) >= 2 and not has_ocr_garble(en):
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.EN,
                    src_text=nah,
                    tgt_text=en,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 5. Kaikki.org English Wiktionary JSONL (CC-BY-SA-3.0 -> open_share_alike)
# ---------------------------------------------------------------------------

_WIKT_META_PREFIXES = (
    "alternative spelling of ",
    "alternative form of ",
    "obsolete spelling of ",
    "nonstandard spelling of ",
    "misspelling of ",
    "plural of ",
    "inflection of ",
    "diminutive of ",
    "honorific of ",
    "possessed form of ",
    "first-person ",
    "second-person ",
    "third-person ",
)


def parse_kaikki_wiktionary_jsonl(
    jsonl_path: Path,
    *,
    variant: NahuatlVariant,
    source: str,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse Kaikki.org Wiktionary JSONL into lexical definitions and parallel examples."""
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str]] = set()
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        word = normalize_text(str(obj.get("word", "")).strip())
        if not word or len(word) < 2 or has_ocr_garble(word):
            continue
        ortho = Orthography.ACK if any(c in word for c in "āēīōĀĒĪŌ") else Orthography.UNKNOWN
        bucket = word[0].lower() if word[0].isalpha() else "other"

        for sense in obj.get("senses", []):
            glosses = [normalize_text(str(g).strip()) for g in sense.get("glosses", []) if g]
            for gloss in glosses:
                low = gloss.lower()
                if len(gloss) < 2 or has_ocr_garble(gloss):
                    continue
                if any(low.startswith(p) for p in _WIKT_META_PREFIXES):
                    continue
                key = (word.lower(), low)
                if key not in seen_lex:
                    seen_lex.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_{bucket}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.EN,
                            src_text=word,
                            tgt_text=gloss,
                            variant=variant,
                            orthography=ortho,
                            domain=Domain.DICTIONARY,
                            source=source,
                            license=SpdxLicense.CC_BY_SA_3_0,
                            attribution=attribution,
                        )
                    )
            for ex in sense.get("examples", []):
                ex_nah = normalize_text(str(ex.get("text", "")).strip())
                ex_en = normalize_text(
                    str(ex.get("english", "") or ex.get("translation", "")).strip()
                )
                if (
                    len(ex_nah.split()) >= 3
                    and len(ex_en.split()) >= 3
                    and not has_ocr_garble(ex_nah)
                    and not has_ocr_garble(ex_en)
                ):
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_ex_{bucket}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.EN,
                            src_text=ex_nah,
                            tgt_text=ex_en,
                            variant=variant,
                            orthography=ortho,
                            domain=Domain.DICTIONARY,
                            source=source,
                            license=SpdxLicense.CC_BY_SA_3_0,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 6. Nahuatl Wiktionary XML dump (CC-BY-SA-4.0 -> open_share_alike)
# ---------------------------------------------------------------------------


def _clean_wikitext(raw: str) -> str:
    txt = _WIKI_FILE_RE.sub("", raw)
    txt = _WIKI_LINK_RE.sub(r"\1", txt)
    for _ in range(3):
        txt = _WIKI_TEMPLATE_RE.sub("", txt)
    txt = re.sub(r"'{2,3}", "", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = _WS_RE.sub(" ", txt).strip()
    return normalize_text(txt)


def parse_nahwiktionary_xml_bz2(xml_bz2_path: Path) -> list[DatasetRecord]:
    """Parse nah.wiktionary.org XML dump for EN/ES->NAH glosses and NAH definitions."""
    records: list[DatasetRecord] = []
    attribution = "Nahuatl Wiktionary contributors (https://nah.wiktionary.org, CC-BY-SA-4.0)."
    seen_lex: set[tuple[str, str, str]] = set()
    nah_sect_re = re.compile(r"\{\{-(nci|nah|nhn|nhe|nhw|ngu|azz)-\}\}", re.IGNORECASE)
    foreign_sect_re = re.compile(r"\{\{-(en|es)-\}\}", re.IGNORECASE)
    def_line_re = re.compile(r"^(?:;\s*\d+\s*:|\*\s*\[\d+\]|#\s*)(.+)$")

    with bz2.open(xml_bz2_path, "rb") as fh:
        for _ev, elem in ET.iterparse(fh, events=("end",)):
            if not elem.tag.endswith("page"):
                continue
            ns = elem.findtext("{*}ns")
            title = normalize_text((elem.findtext("{*}title") or "").strip())
            body = elem.findtext("{*}revision/{*}text") or ""
            elem.clear()

            if ns != "0" or not title or ":" in title or body.lower().startswith("#redirect"):
                continue

            bucket = title[0].lower() if title[0].isalpha() else "other"
            fm = foreign_sect_re.search(body)
            if fm:
                lang_str = fm.group(1).lower()
                tgt_lang = LanguageCode.EN if lang_str == "en" else LanguageCode.ES
                for ln in body.splitlines():
                    dm = def_line_re.match(ln.strip())
                    if not dm:
                        continue
                    cleaned = _clean_wikitext(dm.group(1)).strip(".,; ")
                    if not cleaned or len(cleaned) < 2 or len(cleaned.split()) > 10:
                        continue
                    if has_ocr_garble(cleaned) or has_ocr_garble(title):
                        continue
                    if cleaned.lower() == title.lower():
                        continue
                    key = (cleaned.lower(), title.lower(), tgt_lang.value)
                    if key in seen_lex:
                        continue
                    seen_lex.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"nahwiktionary_{tgt_lang.value}_{bucket}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=tgt_lang,
                            src_text=cleaned,
                            tgt_text=title,
                            variant=NahuatlVariant.UNKNOWN,
                            orthography=Orthography.UNKNOWN,
                            domain=Domain.DICTIONARY,
                            source="nahwiktionary_xml",
                            license=SpdxLicense.CC_BY_SA_4_0,
                            attribution=attribution,
                        )
                    )

            nm = nah_sect_re.search(body)
            if nm:
                code = nm.group(1).lower()
                var_map = {
                    "nci": NahuatlVariant.NCI,
                    "nhn": NahuatlVariant.NHN,
                    "nhe": NahuatlVariant.NHE,
                    "nhw": NahuatlVariant.NHW,
                    "ngu": NahuatlVariant.NGU,
                    "azz": NahuatlVariant.AZZ,
                }
                variant = var_map.get(code, NahuatlVariant.UNKNOWN)
                for ln in body.splitlines():
                    dm = def_line_re.match(ln.strip())
                    if not dm:
                        continue
                    cleaned = _clean_wikitext(dm.group(1))
                    if _is_clean_nahuatl(cleaned, min_words=4):
                        records.append(
                            DatasetRecord(
                                doc_group=f"nahwiktionary_mono_{bucket}",
                                tier=Tier.CPT_MONO,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=None,
                                src_text=f"{title}: {cleaned}",
                                tgt_text=None,
                                variant=variant,
                                orthography=Orthography.UNKNOWN,
                                domain=Domain.DICTIONARY,
                                source="nahwiktionary_mono",
                                license=SpdxLicense.CC_BY_SA_4_0,
                                attribution=attribution,
                            )
                        )
    return records


# ---------------------------------------------------------------------------
# 7. CLDF Wordlists (Lexibank Uto-Aztecan & IDS -> CC-BY-4.0 -> apache2!)
# ---------------------------------------------------------------------------


def parse_cldf_wordlist(
    cldf_dir: Path,
    *,
    source: str,
    license_spdx: SpdxLicense,
    attribution: str,
    lang_map: dict[str, NahuatlVariant],
) -> list[DatasetRecord]:
    """Parse CLDF ``forms.csv`` + ``parameters.csv`` for mapped Nahuan languages."""
    params_path = cldf_dir / "parameters.csv"
    forms_path = cldf_dir / "forms.csv"
    if not (params_path.exists() and forms_path.exists()):
        return []

    params: dict[str, str] = {}
    with params_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("ID") or "").strip()
            name = normalize_text((row.get("Name") or row.get("Concepticon_Gloss") or "").strip())
            if pid and name:
                params[pid] = name

    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    with forms_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            lid = (row.get("Language_ID") or "").strip()
            if lid not in lang_map:
                continue
            variant = lang_map[lid]
            form = normalize_text((row.get("Form") or row.get("Value") or "").strip())
            gloss = params.get((row.get("Parameter_ID") or "").strip(), "")
            if not form or not gloss or len(form) < 2 or has_ocr_garble(form):
                continue
            key = (variant.value, form.lower(), gloss.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}_{variant.value}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.EN,
                    src_text=form,
                    tgt_text=gloss,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 8. Tlaxcalteca Parallel Corpus CSV & Aulex Nah-ES Zip
# ---------------------------------------------------------------------------


def parse_tlaxcalteca_csv(csv_path: Path) -> list[DatasetRecord]:
    """Parse Nancy Galicia Cocoletzi et al. Spanish-Tlaxcalteca Nahuatl parallel CSV."""
    records: list[DatasetRecord] = []
    attribution = (
        "Nancy Galicia Cocoletzi et al. (2025), Nahuatl-Tlaxcalteca Parallel Corpus "
        "(https://github.com/EricL1109/Nahuatl-Tlaxcalteca-Parallel-Corpus; CC-BY-NC-4.0)."
    )
    raw_bytes = csv_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    reader = csv.reader(text.splitlines())
    for idx, row in enumerate(reader):
        if idx == 0 or len(row) < 2:
            continue
        es = normalize_text(row[0].strip())
        nah = normalize_text(row[1].strip())
        if not es or not nah or len(nah) < 2 or has_ocr_garble(nah) or has_ocr_garble(es):
            continue
        tier = Tier.PARALLEL_GOLD if len(nah.split()) >= 3 else Tier.LEXICAL_MORPH
        records.append(
            DatasetRecord(
                doc_group=f"tlaxcalteca_nhn_{idx // 100}",
                tier=tier,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.ES,
                src_text=nah,
                tgt_text=es,
                variant=NahuatlVariant.NHN,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.CONVERSATIONAL if tier == Tier.PARALLEL_GOLD else Domain.DICTIONARY,
                source="tlaxcalteca_parallel_nhn",
                license=SpdxLicense.CC_BY_NC_4_0,
                attribution=attribution,
            )
        )
    return records


def parse_aulex_zip(zip_path: Path) -> list[DatasetRecord]:
    """Parse Aulex ``nah-es.htm`` zip dictionary into lexical & phrase records."""
    records: list[DatasetRecord] = []
    attribution = (
        "Manuel Rodríguez Villegas — Diccionario Aulex Náhuatl-Español "
        "(aulex.ohui.net; research only)."
    )
    entry_re = re.compile(
        r"<span\s+class=dict>(.*?)</span>\s*<span\s+class=text>(.*?)</span>",
        re.IGNORECASE | re.DOTALL,
    )
    seen: set[tuple[str, str]] = set()
    with zipfile.ZipFile(zip_path) as zf:
        html_name = next(
            (n for n in zf.namelist() if n.lower().endswith((".htm", ".html"))),
            None,
        )
        if html_name is None:
            return []
        raw = zf.read(html_name).decode("utf-8", errors="replace")

    for m in entry_re.finditer(raw):
        nah = _clean_html(m.group(1)).rstrip(":").strip()
        es = _clean_html(m.group(2)).strip()
        if not nah or not es or len(nah) < 2 or len(es) < 2:
            continue
        if has_ocr_garble(nah) or has_ocr_garble(es):
            continue
        key = (nah.lower(), es.lower())
        if key in seen:
            continue
        seen.add(key)
        tier = Tier.PARALLEL_SILVER if len(nah.split()) >= 4 else Tier.LEXICAL_MORPH
        bucket = nah[0].lower() if nah[0].isalpha() else "other"
        records.append(
            DatasetRecord(
                doc_group=f"aulex_nah_es_{bucket}",
                tier=tier,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.ES,
                src_text=nah,
                tgt_text=es,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.SEP,
                domain=Domain.CONVERSATIONAL if tier == Tier.PARALLEL_SILVER else Domain.DICTIONARY,
                source="aulex_nah_es",
                license=SpdxLicense.UNKNOWN,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 9. Born-Digital Modern Nahuatl Books (UW Totlahtol & INALI PDFs)
# ---------------------------------------------------------------------------


def parse_modern_nahuatl_pdf(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    attribution: str,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
    start_page: int = 1,
    end_page: int | None = None,
    domain: Domain = Domain.LITERARY,
    min_words: int = 6,
    strict_nah_density: float = 0.0,
) -> list[DatasetRecord]:
    """Extract clean monolingual Nahuatl paragraphs from a born-digital PDF."""
    cmd = ["pdftotext", "-f", str(start_page)]
    if end_page is not None:
        cmd.extend(["-l", str(end_page)])
    cmd.extend([str(pdf_path), "-"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return []

    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for page_idx, page_txt in enumerate(res.stdout.split("\x0c"), start=start_page):
        for raw_para in re.split(r"\n\s*\n", page_txt):
            lines = [ln.strip() for ln in raw_para.splitlines() if ln.strip()]
            lines = [
                ln
                for ln in lines
                if not re.fullmatch(r"\d{1,4}", ln)
                and ".indb" not in ln.lower()
                and "isbn" not in ln.lower()
                and "http://" not in ln.lower()
                and "https://" not in ln.lower()
            ]
            if not lines:
                continue
            joined = ""
            for ln in lines:
                if joined.endswith("-") and not joined.endswith(" -"):
                    joined = joined[:-1] + ln
                else:
                    joined = f"{joined} {ln}" if joined else ln
            para = normalize_text(_WS_RE.sub(" ", joined).strip())
            if not _is_clean_nahuatl(para, min_words=min_words):
                continue
            if strict_nah_density > 0.0:
                if _stopword_ratio(para, _ES_STOPWORDS) > 0.12:
                    continue
                toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīōÎîÊêÔôÂâŠš]+", para)
                if not toks:
                    continue
                if sum(1 for t in toks if _NAH_MARKERS.search(t)) / len(toks) < strict_nah_density:
                    continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}_p{page_idx // 5}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 10. Wave 9 Public-Domain Pre-1929 Archive.org OCR Traces (apache2!)
# ---------------------------------------------------------------------------

_PD_LEX_LINE_RE = re.compile(
    r"^\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīō'’-]{2,40}(?:\s+[a-zA-Záéíóúñāēīō'’-]{1,25})?)"
    r"\s*(?:\.—|\.-|\.\s+—|\s+—|\s*=\s*|\s*:\s*|\.\s+-\s+)\s*(.{3,320})$"
)
_PD_NUMBERED_PAIR_RE = re.compile(
    r"(?:^|\s)(?:\*\*)?\d{1,4}\.\s*[—–-]\s*(?:\*\*)?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s]{2,45}?)\.?\*\*"
    r"\s*\*([A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīōìà'’\s-]{2,45}?)\.?\*"
)
_PD_PENAFIEL_ENTRY_RE = re.compile(
    r"\*\*([A-ZÁÉÍÓÚÑ][A-Za-zÁÉÍÓÚÑáéíóúñç'’-]{2,35})\.?\*\*\s*[—–-]\s*"
    r"([A-Za-zÁÉÍÓÚÑáéíóúñç'’–-]{2,45})\s*[—–-][^\n]+\n+\s*([^\n]{8,420})"
)
_PD_ITALIC_GLOSS_RE = re.compile(
    r"(?<!\*)\*([A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīōìà'’-]{3,35})\*(?!\*)"
    r"(?:,\s*|\s+)([a-záéíóúüñ][a-záéíóúüñA-ZÁÉÍÓÚÑ\s,;/()-]{2,60}?)(?=[.;:!\n]|—|$)"
)
_PD_META_GLOSS_PREFIXES = (
    "se compone",
    "se deriva",
    "se refiere",
    "se dice",
    "se usa",
    "se convierte",
    "se añade",
    "se muda",
    "se pronuncia",
    "es una",
    "es un",
    "es el",
    "es la",
    "son los",
    "son las",
    "en singular",
    "en plural",
    "en el",
    "en la",
    "en algunos",
    "del verbo",
    "de los",
    "de las",
    "de la",
    "del nombre",
    "forma ",
    "significa también",
    "ó ",
    "o ",
    "y ",
    "que ",
    "como ",
    "cuando ",
    "porque ",
    "aunque ",
    "pero ",
    "para ",
    "por ",
)


def parse_pd_bilingual_ocr_traces(
    traces_jsonl: Path,
    *,
    source: str,
    attribution: str,
    tgt_lang: LanguageCode = LanguageCode.ES,
    domain: Domain = Domain.DICTIONARY,
    variant: NahuatlVariant = NahuatlVariant.NCI,
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.PUBLIC_DOMAIN,
) -> list[DatasetRecord]:
    """Parse VLM OCR traces of Public-Domain grammars, vocabularies, and toponym books."""
    if not traces_jsonl.exists():
        return []
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    def _add_lex(nah_raw: str, gloss_raw: str, page_num: int) -> None:
        nah = normalize_text(nah_raw.strip(" .,:;—–-*"))
        gloss = normalize_text(gloss_raw.strip(" .,:;—–-*"))
        if len(nah) < 2 or len(gloss) < 2:
            return
        if has_ocr_garble(nah) or has_ocr_garble(gloss):
            return
        if not _NAH_MARKERS.search(nah):
            return
        if _stopword_ratio(nah, _ES_STOPWORDS) > 0.25:
            return
        key = (nah.lower(), gloss.lower())
        if key in seen_lex:
            return
        seen_lex.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"{source}_p{page_num // 10}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.NAH,
                tgt_lang=tgt_lang,
                src_text=nah,
                tgt_text=gloss,
                variant=variant,
                orthography=orthography,
                domain=domain,
                source=source,
                license=license_spdx,
                attribution=attribution,
            )
        )

    for raw_line in traces_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        trace = OcrTraceRecord.model_validate_json(raw_line)
        text = trace.corrected_markdown or trace.raw_markdown or ""
        if not text.strip():
            continue

        # Pass 1A: Numbered Spanish-Nahuatl entries (e.g. Robelo 1888)
        for m_num in _PD_NUMBERED_PAIR_RE.finditer(text):
            es_term = m_num.group(1).strip()
            nah_term = m_num.group(2).strip()
            _add_lex(nah_term, es_term, trace.page_number)

        # Pass 1A2: Peñafiel 1885 toponym entries (**Xalac.**—Xal-a-c.—*Xalac.*\nEtymology...)
        for m_pen in _PD_PENAFIEL_ENTRY_RE.finditer(text):
            toponym = normalize_text(m_pen.group(1).strip(" .,:;"))
            morph = normalize_text(m_pen.group(2).strip(" .,:;").replace("–", "-"))
            defn = normalize_text(re.sub(r"[*_`]", "", m_pen.group(3)).strip())
            if (
                len(toponym) >= 3
                and len(defn) >= 8
                and not has_ocr_garble(toponym)
                and not has_ocr_garble(defn)
            ):
                key = (toponym.lower(), defn.lower())
                if key not in seen_lex:
                    seen_lex.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_p{trace.page_number // 10}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=tgt_lang,
                            src_text=toponym,
                            tgt_text=defn,
                            variant=variant,
                            orthography=orthography,
                            domain=domain,
                            source=source,
                            license=license_spdx,
                            attribution=attribution,
                            morph_gloss=morph if "-" in morph else None,
                        )
                    )

        # Pass 1B: Inline italic Nahuatl glosses (e.g. "*Nemi*, vivir", "*cualli* bueno")
        for m_it in _PD_ITALIC_GLOSS_RE.finditer(text):
            nah_term = m_it.group(1).strip()
            gloss_term = m_it.group(2).strip()
            low_g = gloss_term.lower()
            if any(low_g.startswith(p) for p in _PD_META_GLOSS_PREFIXES):
                continue
            if len(gloss_term.split()) > 10:
                continue
            _add_lex(nah_term, gloss_term, trace.page_number)

        # Pass 1C: Markdown table rows & line-initial "Headword — Gloss" lines
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [re.sub(r"[*_`]", "", c).strip() for c in stripped.strip("|").split("|")]
                if len(cells) >= 2 and not all(set(c) <= set("-: ") for c in cells):
                    c0, c1 = cells[0], cells[1]
                    if (
                        c0
                        and c1
                        and c0.lower() not in {"nahuatl", "mexicano", "castellano", "latin"}
                    ):
                        c0_nah = bool(_NAH_MARKERS.search(c0))
                        c1_nah = bool(_NAH_MARKERS.search(c1))
                        if c0_nah and not c1_nah:
                            _add_lex(c0, c1, trace.page_number)
                        elif c1_nah and not c0_nah and len(c1.split()) <= 4:
                            _add_lex(c1, c0, trace.page_number)
                        elif c0_nah:
                            _add_lex(c0, c1, trace.page_number)
                continue

            clean_ln = re.sub(r"[*_`#]", "", line).strip()
            m = _PD_LEX_LINE_RE.match(clean_ln)
            if not m:
                continue
            left = m.group(1).strip(" .,:;—-")
            right = m.group(2).strip()
            left_nah = bool(_NAH_MARKERS.search(left))
            right_nah = bool(_NAH_MARKERS.search(right))
            if not left_nah and not right_nah:
                continue
            if (
                right_nah
                and not left_nah
                and len(right.split()) <= 3
                and _stopword_ratio(right, _ES_STOPWORDS) == 0.0
            ):
                _add_lex(right, left, trace.page_number)
            else:
                _add_lex(left, right, trace.page_number)

        # Pass 2: Pure Nahuatl prose/dialogue paragraphs (strict Nahuatl token density)
        latin_stops = frozenset(
            {
                "est",
                "sunt",
                "quod",
                "cum",
                "et",
                "sed",
                "non",
                "ad",
                "per",
                "pro",
                "aut",
                "vel",
                "ex",
                "ab",
                "tibi",
                "tuo",
                "deo",
                "domino",
                "filia",
                "quae",
                "qui",
            }
        )
        for raw_para in re.split(r"\n\s*\n", text):
            para = normalize_text(_WS_RE.sub(" ", re.sub(r"[*_`#]", "", raw_para)).strip())
            if not _is_clean_nahuatl(para, min_words=8):
                continue
            if _stopword_ratio(para, _ES_STOPWORDS) > 0.08:
                continue
            if _stopword_ratio(para, latin_stops) > 0.08:
                continue
            toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīō]+", para)
            if not toks:
                continue
            nah_tok_ratio = sum(1 for t in toks if _NAH_MARKERS.search(t)) / len(toks)
            if nah_tok_ratio < 0.28:
                continue
            pkey = para.lower()
            if pkey in seen_mono:
                continue
            seen_mono.add(pkey)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}_mono_p{trace.page_number // 10}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=variant,
                    orthography=orthography,
                    domain=Domain.HISTORICAL,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
    return records


_RINCON_ENTRY_RE = re.compile(
    r"^\s*¶?\s*([A-Za-zÁÉÍÓÚáéíóúñç'’-]{2,32})"
    r"(?:\s*[.,]\s*(?:vel\s+[a-z]+\s*)?(?:ni[ct]l?a?|nino|nimo|ni|no|mo|te|tla))?"
    r"\s*[.,:]\s*([A-Za-zÁÉÍÓÚáéíóúñ][^|\n]{2,110})$"
)


def parse_rincon_1595_vocab_ocr_traces(
    traces_jsonl: Path,
    *,
    min_page: int = 175,
) -> list[DatasetRecord]:
    """Parse the 1595 Antonio del Rincón *Vocabulario Breve* appendix (pages >= 175)."""
    if not traces_jsonl.exists():
        return []
    attribution = (
        "Padre Antonio del Rincón (1595), Arte mexicana — Vocabulario Breve, "
        "Public Domain (Archive.org artemexicana00rinc)."
    )
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    for raw_line in traces_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        trace = OcrTraceRecord.model_validate_json(raw_line)
        if trace.page_number < min_page:
            continue
        text = trace.corrected_markdown or trace.raw_markdown or ""
        for ln in text.splitlines():
            clean = re.sub(r"[*_`#]", "", ln).strip()
            if not clean or clean.startswith("[…]") or len(clean) < 5:
                continue
            m = _RINCON_ENTRY_RE.match(clean)
            if not m:
                continue
            nah = normalize_text(m.group(1).strip(" .,:;¶"))
            es = normalize_text(m.group(2).strip(" .,:;"))
            if len(nah) < 2 or len(es) < 2 or has_ocr_garble(nah) or has_ocr_garble(es):
                continue
            if re.fullmatch(r"[A-Z],?\s*\d+", clean):
                continue
            key = (nah.lower(), es.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"rincon_1595_vocab_p{trace.page_number // 5}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.ES,
                    src_text=nah,
                    tgt_text=es,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.DICTIONARY,
                    source="rincon_1595_vocabulario_pd",
                    license=SpdxLicense.PUBLIC_DOMAIN,
                    attribution=attribution,
                )
            )
    return records
