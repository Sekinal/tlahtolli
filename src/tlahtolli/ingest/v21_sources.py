"""Deterministic parsers for Tlahtolli v2.1 institutional, UNAM IIH, and Wave 1-2 OCR corpora.

Covers:
1. INPI México (2021–2026) born-digital bilingual Nahuatl books (``-bbox-layout`` column-aware
   extraction emitting ``PARALLEL_GOLD`` on aligned bilingual pages and ``CPT_MONO`` otherwise,
   tagged by living dialect: ``azz``, ``nlv``, ``ngu``, ``nhn``, ``nhe``, ``ncl``, ``nhm``).
2. UNAM IIH born-digital critical Nahuatl editions:
   - ``779pdf``: Bernardino de Sahagún (2022 ed.), *Sígvense unos sermones de dominicas y de
     sanctos en lengua mexicana* (65+ complete 2-column ``nci <-> ES`` sermons).
   - ``550t4pdf``: *Cantares mexicanos Vol. III* (facing-page ``nci <-> ES`` manuscripts beyond
     Fábulas de Esopo).
   - ``081bpdf``: *Los manifiestos en náhuatl de Emiliano Zapata* (``nhm <-> ES``).
   - ``711pdf``, ``512pdf``, ``735pdf``, ``334pdf``: UNAM IIH born-digital Nahuatl linguistic &
     chronicle citations.
3. Open-access modern Mexican institutional & academic PDFs (INALI *Lectura del Náhuatl*,
   Bravo Vargas 2014, eScholarship Colonial Petitions, White Rose & UWO dissertations).
4. Tlahtolli v2.1 VLM OCR books (``schultze_jena_pipiles_izalco_ppl``, ``teotamachilizti_1600_ppl``,
   ``san_nicolas_1605_vida_nci``, ``lasso_1649_huei_tlamahuizoltica_nci``,
   ``vazquez_gastelu_1693_arte_nci``, ``colloquio_1714_santa_cruz_nci``,
   ``clara_1887_catecismo_nci``, ``sahagun_1958_ritos_sacerdotes_nci``,
   ``olmos_1553_hechicerias_nci``, scanned INPI books, and Wave 2 UNAM IIH / PD colonial books).
"""

from __future__ import annotations

import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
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
from tlahtolli.ingest.v17_sources import (
    is_strict_nahuatl as _is_strict_nahuatl,
)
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
_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌŪāēīōūŠšČč'’]+")
_HYPHEN_BR_RE = re.compile(r"-\s*\n\s*")
_FOOTNOTE_NUM_RE = re.compile(r"(?<=[a-záéíóúñ.,;:!?\"”\]])\d{1,3}(?=\s|$|[.,;:!?])")
_UNAM_HEADER_RE = re.compile(
    r"(?:DR\s*©|Universidad Nacional Autónoma de México|Instituto de Investigaciones Históricas|"
    r"Disponible en:|Formato:\s*PDF|Publicado en línea:|Se autoriza la reproducción|"
    r"ISBN\s*[\d\-X]+|Ediciones\s+[A-Z]|pp\.\s*\d+|\(\d{4}[a-z]?\)\.\s+[A-Z])",
    re.I,
)

# Modern + t-dialect + Pipil/Nawat lexical hints complementing v17 is_strict_nahuatl
# (deliberately excludes ambiguous tokens like "in", "nahuatl", "se", "ne", "pal")
_MODERN_NAH_HINTS = re.compile(
    r"\b(?:yn|uan|wan|iuan|ika|ica|ipan|itech|tein|tlen|tlein|kema|quema|amo|axkan|axka|"
    r"nochi|noche|kuali|cualli|semi|senka|cenca|ome|yei|naui|makuili|taltipak|tlaltikpak|"
    r"tlalli|tali|kali|calli|atl|tepetl|tepet|xochitl|xochit|kuauitl|cuahuitl|"
    r"maseual|macehual|tlakatl|takat|tagat|siuatl|siwat|siuat|konetl|konet|tlahtol|tlajtol|"
    r"tahtol|nawat|yehuatl|yaja|yejua|tejuamej|nejua|nika|nikan|nigan|ompa|kampa|"
    r"keman|keniw|keni|toni|tlin|katka|nemi|yaui|ualaj|kichiua|kichiwak|okitak|okile|kitosneki|"
    r"ipampa|niman|auh|oncan|zan|çan|mixtli|tonatiuh|metztli|yollotl|yolot|tik|"
    r"muchintim|tutecuio|tutecuyo|gichiua|ginegi|tiuit|tiut|mutuga|texemet|yexemet|"
    r"ashkan|askan|musta|kemanian|tlamantli|teotl|toteucyo|totecuyo|yevatl|yvan|yhuan|"
    r"motoca|mochiua|mochiuh|quichihua|quichiuh|quimati|quimolhuili|oquilhui|oquittac)\b",
    re.I,
)

_NAH_SUFFIX_RE = re.compile(
    r"(?:tli|tl|tzin|tsin|meh|mej|tin|kan|can|pan|tlan|tan|yan|lis|liz|tia|lia|tok|toc|"
    r"kij|kej|keh|yaj|yah|que|qui|huan|tzitzin|tzintli|liztli|tlan|catl|met|ket|gat|tuk)$"
)

_COLONIAL_ES_EXTRA = frozenset(
    {
        "vn",
        "vna",
        "assi",
        "ansi",
        "quando",
        "quanto",
        "dixo",
        "hazer",
        "dezir",
        "auia",
        "estaua",
        "tambien",
        "señor",
        "nuestro",
        "nuestra",
        "padre",
        "madre",
        "hijo",
        "hijos",
        "hombre",
        "muger",
        "cielo",
        "tierra",
        "pecado",
        "pueblo",
        "maíz",
        "agua",
        "casa",
        "día",
        "noche",
        "tiempo",
        "mundo",
        "vida",
        "muerte",
    }
)
_ES_EXTENDED = _ES_STOPWORDS | _COLONIAL_ES_EXTRA

_LATIN_STOPWORDS = frozenset(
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
        "quae",
        "qui",
        "ergo",
        "enim",
        "fili",
        "si",
        "peccatores",
        "nobiscum",
        "contra",
        "autem",
        "domine",
        "christus",
        "iesus",
    }
)


_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:\d{1,4}\s*[—–\-]\s*)?[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ\s,.:;—–\-\d]{5,}(?:\s*[—–\-]\s*\d{1,4})?\s*$"
)
_FOOTNOTE_PARA_RE = re.compile(
    r"^\s*(?:\^\d+|[¹²³⁴⁵⁶⁷⁸⁹⁰]+|N(?:s)?\.\s*\d+|Nota\s+\d+|Cód\.\s*Flor\.|Cf\.|Vid\.)\s",
    re.I,
)
_FOOTNOTE_APPARATUS_RE = re.compile(
    r"(?:Cód\.\s*Flor\.|CMRP|abreviatura\s+de|Debe\s+leerse\s+como|Corresponde\s+este|"
    r"En\s+el\s+original|Véase\s+supra|Véase\s+infra|folios?\s+\d+\s*[rv]\.?)",
    re.I,
)


def _strip_page_chrome(raw_text: str) -> str:
    """Remove code fences and all-caps running page headers from VLM OCR pages."""
    lines = [ln for ln in raw_text.splitlines() if not ln.strip().startswith("```")]
    while lines and (not lines[0].strip() or _RUNNING_HEADER_RE.match(lines[0].strip())):
        lines.pop(0)
    while lines and (not lines[-1].strip() or re.match(r"^\s*\d{1,4}\s*$", lines[-1])):
        lines.pop()
    return "\n".join(lines)


def _is_scholarly_footnote(para: str) -> bool:
    return bool(_FOOTNOTE_PARA_RE.match(para) or _FOOTNOTE_APPARATUS_RE.search(para))


def _clean_text(text: str, *, strip_footnotes: bool = False) -> str:
    s = _HYPHEN_BR_RE.sub("", text)
    s = s.replace("\u00ad", "")  # soft hyphen
    if strip_footnotes:
        s = _FOOTNOTE_NUM_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return normalize_text(s)


_EN_EXTENDED = _EN_STOPWORDS | frozenset(
    {
        "use",
        "used",
        "using",
        "new",
        "spain",
        "mexico",
        "mexican",
        "spanish",
        "english",
        "colonial",
        "indigenous",
        "language",
        "languages",
        "cultural",
        "culture",
        "century",
        "chapter",
        "table",
        "figure",
        "archives",
        "text",
        "texts",
        "study",
        "studies",
        "work",
        "works",
        "history",
        "historical",
        "people",
        "world",
        "modern",
        "ancient",
        "between",
        "through",
        "during",
        "about",
        "these",
        "those",
        "their",
        "there",
        "where",
        "which",
        "while",
        "within",
        "without",
    }
)


def _fold_ascii(text: str) -> str:
    """Fold Unicode combining diacritics (macrons, Pipil accents) for lexical scoring."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def is_nah_or_pipil(text: str, *, min_words: int = 5, allow_pipil: bool = False) -> bool:
    """Strict Nahuan / Pipil detector rejecting Spanish, English, and Latin."""
    folded = _fold_ascii(text)
    words = _WORD_RE.findall(folded)
    if len(words) < min_words:
        return False
    es = _stopword_ratio(folded, _ES_EXTENDED)
    en = _stopword_ratio(folded, _EN_EXTENDED)
    la = _stopword_ratio(folded, _LATIN_STOPWORDS)
    if es >= 0.18 or en >= 0.14 or la >= 0.20:
        return False
    if _is_strict_nahuatl(folded):
        return True
    hits = len(_MODERN_NAH_HINTS.findall(folded))
    morph = sum(1 for w in words if _NAH_SUFFIX_RE.search(w.lower()))
    # Pipil Izalco phonetic markers (gichiua/ginegi/yaxa/kuaguni/tei/ga/ne/uan/pal/tik/muchi/kan)
    pipil_hits = 0
    if allow_pipil:
        pipil_hits = len(
            re.findall(
                r"\b(?:ne|ga|uan|pal|tik|tei|teine|muchi|yaxa|yaxane|yexemet|texemet|kan|kanne|"
                r"kuak|kuakne|kuaguni|inte|yaui|yauit|gichiua|ginegi|gilia|giliat|nigida|tigidat|"
                r"nemi|nemia|nemiy|panutuk|gipia|gitaliat|gisa|gisat|musta|askan|ashkan|se|ume|"
                r"yei|naui|supan|tunal|tagat|siuat|kalt|kal|tal|at|kuuat|nakat|sinti|et|kuauit)\b",
                folded,
                re.I,
            )
        )
    score = (hits + morph + pipil_hits) / len(words)
    if allow_pipil and score >= 0.18 and es < 0.12 and en < 0.08:
        return True
    return score >= 0.24 and es < 0.12 and en < 0.08


def is_spanish_prose(text: str, *, min_words: int = 5) -> bool:
    """Detect clean Spanish prose using core Spanish function words (not loanwords)."""
    folded = _fold_ascii(text)
    words = _WORD_RE.findall(folded)
    if len(words) < min_words:
        return False
    es_core = _stopword_ratio(folded, _ES_STOPWORDS)
    es_ext = _stopword_ratio(folded, _ES_EXTENDED)
    en = _stopword_ratio(folded, _EN_STOPWORDS)
    return (
        es_core >= 0.16
        and es_ext >= 0.22
        and en < 0.14
        and not is_nah_or_pipil(text, min_words=min_words)
    )


def _extract_bbox_pages(
    pdf: Path,
    *,
    strip_footnotes: bool = False,
) -> list[tuple[float, list[tuple[float, float, float, str]]]]:
    """Run ``pdftotext -bbox-layout`` and return ``[(page_w, [(xMin, xMax, yMin, text), ...])]``."""
    xml_bytes = subprocess.check_output(
        ["pdftotext", "-bbox-layout", str(pdf), "-"],
        stderr=subprocess.DEVNULL,
        timeout=90,
    )
    root = ET.fromstring(xml_bytes)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    pages: list[tuple[float, list[tuple[float, float, float, str]]]] = []
    for page in root.findall(".//x:page", ns):
        pw = float(page.attrib.get("width", "612"))
        blocks: list[tuple[float, float, float, str]] = []
        for blk in page.findall(".//x:block", ns):
            xmin = float(blk.attrib["xMin"])
            xmax = float(blk.attrib["xMax"])
            ymin = float(blk.attrib["yMin"])
            lines: list[str] = []
            for ln in blk.findall(".//x:line", ns):
                wtxt = " ".join((w.text or "") for w in ln.findall(".//x:word", ns)).strip()
                if wtxt:
                    lines.append(wtxt)
            if not lines:
                continue
            txt = _clean_text("\n".join(lines), strip_footnotes=strip_footnotes)
            if not txt or _UNAM_HEADER_RE.search(txt) or has_ocr_garble(txt):
                continue
            blocks.append((xmin, xmax, ymin, txt))
        pages.append((pw, blocks))
    return pages


# ---------------------------------------------------------------------------
# 1. INPI México 2021–2026 Born-Digital Bilingual Nahuatl Books
# ---------------------------------------------------------------------------

_INPI_SKIP_HINTS = (
    "afromexican",
    "mi-phaa",
    "chichimeca",
    "chilenas-de-la-costa",
    "catalogo-manos-indigenas",
    "loteria-dia-de-muertos",
    "loteria-biodiversidad",
    "nombres-mexicanos",
)


def infer_inpi_variant(filename: str) -> tuple[NahuatlVariant, Orthography, Domain]:
    low = filename.lower()
    dom = Domain.LITERARY
    if any(k in low for k in ("derechos", "escazu", "unesco", "declaracion")):
        dom = Domain.CIVIC
    elif any(k in low for k in ("plantas-medicinales", "nopal", "hongos", "pulque")):
        dom = Domain.EDUCATIONAL
    elif any(
        k in low
        for k in ("filosofia", "tlamatinime", "tonalpohualli", "victoria-mexica", "presagios")
    ):
        dom = Domain.HISTORICAL

    if (
        "cuetzalan" in low
        or "muerte-de-agua" in low
        or "yowaloselot" in low
        or "tlamatinime" in low
        or "chignautla" in low
    ):
        return NahuatlVariant.AZZ, Orthography.SEP, dom
    if "zongolica" in low:
        return NahuatlVariant.NLV, Orthography.SEP, dom
    if "guerrero" in low or "uejkani" in low or "nahuales" in low:
        return NahuatlVariant.NGU, Orthography.SEP, dom
    if "huasteca" in low:
        return NahuatlVariant.NHE, Orthography.SEP, dom
    if "michoacan" in low:
        return NahuatlVariant.NCL, Orthography.SEP, dom
    if "morelos" in low:
        return NahuatlVariant.NHM, Orthography.SEP, dom
    if any(
        k in low
        for k in ("milpa-alta", "xochimilco", "teuhtli", "tlaxcala", "tenochtitlan", "mexica")
    ):
        return NahuatlVariant.NHN, Orthography.TRADITIONAL, dom
    return NahuatlVariant.UNKNOWN, Orthography.SEP, dom


def parse_inpi_born_digital_dir(inpi_dir: Path) -> list[DatasetRecord]:
    """Parse born-digital INPI 2021–2026 Nahuatl PDFs using ``-bbox-layout``."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for pdf in sorted(inpi_dir.glob("*.pdf")):
        low = pdf.name.lower()
        if any(sk in low for sk in _INPI_SKIP_HINTS):
            continue
        variant, ortho, domain = infer_inpi_variant(pdf.name)
        slug = re.sub(r"[^a-z0-9]+", "_", pdf.stem.lower()).strip("_")[:48]
        attr = f"INPI México — {pdf.stem} (born-digital institutional PDF; research only)."
        try:
            pages = _extract_bbox_pages(pdf)
        except Exception:
            continue
        for _p_idx, (_pw, blks) in enumerate(pages, start=1):
            nah_blocks = [b for b in blks if is_nah_or_pipil(b[3], min_words=5)]
            es_blocks = [b for b in blks if is_spanish_prose(b[3], min_words=5)]
            if not nah_blocks:
                continue

            # If a single page cleanly has both Nahuatl and Spanish prose with comparable length,
            # join each side in reading order and emit a PARALLEL_GOLD record.
            nah_joined = " ".join(b[3] for b in sorted(nah_blocks, key=lambda x: (x[2], x[0])))
            es_joined = " ".join(b[3] for b in sorted(es_blocks, key=lambda x: (x[2], x[0])))
            nw = len(nah_joined.split())
            ew = len(es_joined.split())
            if nw < 6:
                continue
            dedup_key = nah_joined.lower()
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            if ew >= 6 and 0.45 <= (ew / nw) <= 2.4:
                records.append(
                    DatasetRecord(
                        doc_group=f"inpi_v21_{slug}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.ES,
                        src_text=nah_joined,
                        tgt_text=es_joined,
                        variant=variant,
                        orthography=ortho,
                        domain=domain,
                        source=f"inpi_v21_{slug}",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
            else:
                records.append(
                    DatasetRecord(
                        doc_group=f"inpi_v21_{slug}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=nah_joined,
                        tgt_text=None,
                        variant=variant,
                        orthography=ortho,
                        domain=domain,
                        source=f"inpi_v21_{slug}",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 2. UNAM IIH Born-Digital Critical Editions (779pdf, 550t4pdf, 081bpdf, etc.)
# ---------------------------------------------------------------------------


def parse_unam_779_sahagun_sermones(book_dir: Path) -> list[DatasetRecord]:
    """Parse UNAM IIH 779pdf (Sahagún 2022 *Sígvense unos sermones*, 2-col ``nci <-> ES``)."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attr = (
        "Bernardino de Sahagún / Mario Alberto Sánchez Aguilera & Berenice Alcántara Rojas "
        "(2022), Sígvense unos sermones de dominicas y de sanctos en lengua mexicana "
        "(UNAM IIH, Ms. 1485 Ayer Collection; research only)."
    )
    for pdf in sorted(book_dir.glob("*.pdf")):
        if "sermon" not in pdf.name.lower() and "prologo" not in pdf.name.lower():
            continue
        sermon_slug = re.sub(r"[^a-z0-9]+", "_", pdf.stem.lower()).strip("_")
        try:
            pages = _extract_bbox_pages(pdf, strip_footnotes=True)
        except Exception:
            continue
        for p_idx, (pw, blks) in enumerate(pages, start=1):
            if p_idx == 1:
                continue  # UNAM cover sheet
            mid = pw * 0.48
            left_parts: list[str] = []
            right_parts: list[str] = []
            for xmin, xmax, ymin, txt in sorted(blks, key=lambda x: (x[2], x[0])):
                # Skip top running header & bottom footnote band
                if ymin < 72 or ymin > 565:
                    continue
                xcenter = (xmin + xmax) / 2.0
                if xcenter < mid:
                    left_parts.append(txt)
                else:
                    right_parts.append(txt)
            left_txt = _clean_text(" ".join(left_parts))
            right_txt = _clean_text(" ".join(right_parts))
            if not left_txt or len(left_txt.split()) < 10:
                continue
            if not is_nah_or_pipil(left_txt, min_words=8):
                continue
            key = left_txt.lower()
            if key in seen:
                continue
            seen.add(key)

            lw = len(left_txt.split())
            rw = len(right_txt.split())
            if rw >= 10 and is_spanish_prose(right_txt, min_words=8) and 0.5 <= (rw / lw) <= 2.3:
                records.append(
                    DatasetRecord(
                        doc_group=f"unam_779_{sermon_slug}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.ES,
                        src_text=left_txt,
                        tgt_text=right_txt,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.RELIGIOUS,
                        source="unam_779_sahagun_sermones_nci_es",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
            else:
                records.append(
                    DatasetRecord(
                        doc_group=f"unam_779_{sermon_slug}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=left_txt,
                        tgt_text=None,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.RELIGIOUS,
                        source="unam_779_sahagun_sermones_nci",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
    return records


def parse_unam_born_digital_book(
    book_dir: Path,
    *,
    source_prefix: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    domain: Domain,
    attribution: str,
    skip_files: tuple[str, ...] = ("forros", "introduccion", "advertencias", "fabulas"),
) -> list[DatasetRecord]:
    """Parse born-digital UNAM IIH facing-page or prose Nahuatl books (550t4, 081b, 711, 512)."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for pdf in sorted(book_dir.glob("*.pdf")):
        low = pdf.name.lower()
        if any(sk in low for sk in skip_files):
            continue
        chap = re.sub(r"[^a-z0-9]+", "_", pdf.stem.lower()).strip("_")[:40]
        try:
            pages = _extract_bbox_pages(pdf, strip_footnotes=True)
        except Exception:
            continue

        # Classify each page as NAH-dominant, ES-dominant, or mixed (facing-page pairing)
        page_texts: list[tuple[int, str, str]] = []  # (page_num, lang_tag, joined_text)
        for p_idx, (_pw, blks) in enumerate(pages, start=1):
            if p_idx == 1:
                continue
            body_blks = [b for b in blks if 65 <= b[2] <= 590]
            nah_b = [b[3] for b in body_blks if is_nah_or_pipil(b[3], min_words=5)]
            es_b = [b[3] for b in body_blks if is_spanish_prose(b[3], min_words=5)]
            nw = sum(len(x.split()) for x in nah_b)
            ew = sum(len(x.split()) for x in es_b)
            if nw >= 20 and nw >= ew * 1.8:
                page_texts.append((p_idx, "nah", " ".join(nah_b)))
            elif ew >= 20 and ew >= nw * 1.8:
                page_texts.append((p_idx, "es", " ".join(es_b)))
            elif nw >= 8:
                # Mixed page (interlinear Zapata or quoted passages): emit clean NAH blocks
                for nb in nah_b:
                    if len(nb.split()) >= 8 and nb.lower() not in seen:
                        seen.add(nb.lower())
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source_prefix}_{chap}",
                                tier=Tier.CPT_MONO,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=None,
                                src_text=nb,
                                tgt_text=None,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=source_prefix,
                                license=SpdxLicense.UNKNOWN,
                                attribution=attribution,
                            )
                        )

        # Pair consecutive facing pages (nah page followed by es page) when ratio is clean
        i = 0
        while i < len(page_texts):
            p_num, lang, txt = page_texts[i]
            if lang == "nah":
                key = txt.lower()
                if key not in seen:
                    seen.add(key)
                    paired = False
                    if (
                        i + 1 < len(page_texts)
                        and page_texts[i + 1][1] == "es"
                        and page_texts[i + 1][0] == p_num + 1
                    ):
                        es_txt = page_texts[i + 1][2]
                        ratio = len(es_txt.split()) / max(1, len(txt.split()))
                        if 0.55 <= ratio <= 2.2:
                            records.append(
                                DatasetRecord(
                                    doc_group=f"{source_prefix}_{chap}",
                                    tier=Tier.PARALLEL_GOLD,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.ES,
                                    src_text=txt,
                                    tgt_text=es_txt,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=domain,
                                    source=f"{source_prefix}_es",
                                    license=SpdxLicense.UNKNOWN,
                                    attribution=attribution,
                                )
                            )
                            paired = True
                            i += 2
                            continue
                    if not paired:
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source_prefix}_{chap}",
                                tier=Tier.CPT_MONO,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=None,
                                src_text=txt,
                                tgt_text=None,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=source_prefix,
                                license=SpdxLicense.UNKNOWN,
                                attribution=attribution,
                            )
                        )
            i += 1
    return records


# ---------------------------------------------------------------------------
# 3. Open-Access Modern Institutional & Academic PDFs
# ---------------------------------------------------------------------------


def parse_modern_oa_pdfs(
    pdfs: list[tuple[Path, str, NahuatlVariant, Orthography, Domain, str]],
) -> list[DatasetRecord]:
    """Extract verified Nahuatl blocks from born-digital modern institutional & thesis PDFs."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for pdf, source, variant, ortho, domain, attr in pdfs:
        if not pdf.exists():
            continue
        try:
            pages = _extract_bbox_pages(pdf, strip_footnotes=True)
        except Exception:
            continue
        for _pw, blks in pages:
            for _xmin, _xmax, _ymin, txt in blks:
                if len(txt.split()) < 10:
                    continue
                if sum(c.isdigit() for c in txt) / max(1, len(txt)) > 0.08:
                    continue
                if not is_nah_or_pipil(txt, min_words=10):
                    continue
                key = txt.lower()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=source,
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=txt,
                        tgt_text=None,
                        variant=variant,
                        orthography=ortho,
                        domain=domain,
                        source=source,
                        license=SpdxLicense.UNKNOWN,
                        attribution=attr,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 4. VLM OCR Trace Parsers for Tlahtolli v2.1 Scanned Books
# ---------------------------------------------------------------------------


def parse_v21_ocr_traces_generic(
    traces_jsonl: Path,
    *,
    source: str,
    doc_group_prefix: str,
    variant: NahuatlVariant,
    orthography: Orthography,
    domain: Domain,
    license_spdx: SpdxLicense,
    attribution: str,
    allow_pipil: bool = False,
) -> list[DatasetRecord]:
    """Parse VLM OCR ``traces.jsonl`` supporting 2-col splits, tables, and facing pages."""
    if not traces_jsonl.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    rows: list[OcrTraceRecord] = []
    for line in traces_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = OcrTraceRecord.model_validate_json(line)
        body = (rec.corrected_markdown or rec.raw_markdown).strip()
        if body:
            rows.append(rec)
    rows.sort(key=lambda r: (r.source_pdf, r.page_number))

    # First check per-page horizontal-rule 2-col splits (`---`) and markdown tables,
    # then clean mono/facing-page paragraphs.
    page_mono_buf: list[tuple[str, int, str, str]] = []  # (source_pdf, page_num, lang, text)
    for rec in rows:
        raw_text = _strip_page_chrome(rec.corrected_markdown or rec.raw_markdown)
        p_num = rec.page_number

        # A. Explicit 2-column horizontal-rule split (`\n---\n`, e.g. Schultze Jena ppl <-> ES)
        # Skip if the second half is merely a scholarly footnote apparatus!
        hr_parts = [p.strip() for p in re.split(r"\n\s*---+\s*\n", raw_text) if p.strip()]
        if len(hr_parts) == 2 and not _is_scholarly_footnote(hr_parts[1]):
            left_clean = _clean_text(re.sub(r"[*_`]+", "", hr_parts[0]), strip_footnotes=True)
            right_clean = _clean_text(re.sub(r"[*_`]+", "", hr_parts[1]), strip_footnotes=True)
            lw_hr = len(left_clean.split())
            rw_hr = len(right_clean.split())
            if (
                lw_hr >= 8
                and rw_hr >= 8
                and 0.45 <= (rw_hr / lw_hr) <= 2.4
                and not has_ocr_garble(left_clean)
                and not has_ocr_garble(right_clean)
            ):
                l_nah = is_nah_or_pipil(left_clean, min_words=5, allow_pipil=allow_pipil)
                r_nah = is_nah_or_pipil(right_clean, min_words=5, allow_pipil=allow_pipil)
                l_es = is_spanish_prose(left_clean, min_words=5)
                r_es = is_spanish_prose(right_clean, min_words=5)
                if (l_nah and r_es) or (r_nah and l_es):
                    nah_raw, es_raw = (
                        (hr_parts[0], hr_parts[1]) if l_nah else (hr_parts[1], hr_parts[0])
                    )
                    nah_ps = [
                        _clean_text(re.sub(r"^#+\s*|[*_`]+", "", x), strip_footnotes=True)
                        for x in re.split(r"\n\s*\n", nah_raw)
                        if len(x.split()) >= 4
                    ]
                    es_ps = [
                        _clean_text(re.sub(r"^#+\s*|[*_`]+", "", x), strip_footnotes=True)
                        for x in re.split(r"\n\s*\n", es_raw)
                        if len(x.split()) >= 4
                    ]
                    # If paragraph counts match, align 1:1; else pair whole page cleanly
                    if nah_ps and len(nah_ps) == len(es_ps):
                        for np, ep in zip(nah_ps, es_ps, strict=True):
                            if has_ocr_garble(np) or has_ocr_garble(ep) or np.lower() in seen:
                                continue
                            seen.add(np.lower())
                            records.append(
                                DatasetRecord(
                                    doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                                    tier=Tier.PARALLEL_GOLD,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.ES,
                                    src_text=np,
                                    tgt_text=ep,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=domain,
                                    source=f"{source}_es",
                                    license=license_spdx,
                                    attribution=attribution,
                                )
                            )
                    else:
                        nj, ej = (left_clean, right_clean) if l_nah else (right_clean, left_clean)
                        if nj.lower() not in seen:
                            seen.add(nj.lower())
                            records.append(
                                DatasetRecord(
                                    doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                                    tier=Tier.PARALLEL_GOLD,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.ES,
                                    src_text=nj,
                                    tgt_text=ej,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=domain,
                                    source=f"{source}_es",
                                    license=license_spdx,
                                    attribution=attribution,
                                )
                            )
                    continue

        table_lines = [
            ln.strip()
            for ln in raw_text.splitlines()
            if ln.strip().startswith("|") and ln.strip().endswith("|")
        ]
        used_table = False
        if len(table_lines) >= 3:
            for ln in table_lines:
                if re.match(r"^\|[\s:\-|]+\|$", ln):
                    continue
                cells = [c.strip() for c in ln.strip("|").split("|") if c.strip()]
                if len(cells) < 2:
                    continue
                c0 = _clean_text(re.sub(r"[*_`]+", "", cells[0]))
                c1 = _clean_text(re.sub(r"[*_`]+", "", cells[1]))
                if not c0 or not c1 or has_ocr_garble(c0) or has_ocr_garble(c1):
                    continue
                if any(
                    h in c0.lower() or h in c1.lower()
                    for h in ("español", "nahuatl", "náhuatl", "nāhuatl", "mexicano", "castellano")
                ):
                    continue
                c0_nah = is_nah_or_pipil(c0, min_words=4, allow_pipil=allow_pipil)
                c1_nah = is_nah_or_pipil(c1, min_words=4, allow_pipil=allow_pipil)
                c0_es = is_spanish_prose(c0, min_words=4)
                c1_es = is_spanish_prose(c1, min_words=4)
                if c0_nah and c1_es:
                    key = c0.lower()
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=LanguageCode.ES,
                                src_text=c0,
                                tgt_text=c1,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=f"{source}_es",
                                license=license_spdx,
                                attribution=attribution,
                            )
                        )
                        used_table = True
                elif c1_nah and c0_es:
                    key = c1.lower()
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=LanguageCode.ES,
                                src_text=c1,
                                tgt_text=c0,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=f"{source}_es",
                                license=license_spdx,
                                attribution=attribution,
                            )
                        )
                        used_table = True

        if used_table:
            continue

        # Strip markdown pipe-table lines and footnote separator rules
        prose_only = "\n".join(
            ln
            for ln in raw_text.splitlines()
            if not (ln.strip().startswith("|") and ln.strip().endswith("|"))
            and not re.match(r"^\s*---+\s*$", ln)
        )

        # Non-table prose: split into paragraphs, drop footnotes, and classify page
        nah_paras: list[str] = []
        es_paras: list[str] = []
        for raw_p in re.split(r"\n\s*\n", prose_only):
            stripped_raw = raw_p.strip()
            if not stripped_raw or _is_scholarly_footnote(stripped_raw):
                continue
            cleaned_p = re.sub(r"^#+\s*", "", stripped_raw)
            cleaned_p = re.sub(r"[*_`]+", "", cleaned_p)
            cleaned_p = _clean_text(cleaned_p, strip_footnotes=True)
            if len(cleaned_p.split()) < 5 or has_ocr_garble(cleaned_p):
                continue
            if is_nah_or_pipil(cleaned_p, min_words=5, allow_pipil=allow_pipil):
                nah_paras.append(cleaned_p)
            elif is_spanish_prose(cleaned_p, min_words=5):
                es_paras.append(cleaned_p)

        nw = sum(len(x.split()) for x in nah_paras)
        ew = sum(len(x.split()) for x in es_paras)
        if nah_paras and es_paras and 0.45 <= (ew / max(1, nw)) <= 2.3 and nw >= 12:
            # Same-page bilingual (e.g. 2-column OCR emitted sequentially as left then right)
            nj = " ".join(nah_paras)
            ej = " ".join(es_paras)
            key = nj.lower()
            if key not in seen:
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.ES,
                        src_text=nj,
                        tgt_text=ej,
                        variant=variant,
                        orthography=orthography,
                        domain=domain,
                        source=f"{source}_es",
                        license=license_spdx,
                        attribution=attribution,
                    )
                )
        elif nw >= 15 and nw >= ew * 1.8:
            page_mono_buf.append((rec.source_pdf, p_num, "nah", " ".join(nah_paras)))
        elif ew >= 15 and ew >= nw * 1.8:
            page_mono_buf.append((rec.source_pdf, p_num, "es", " ".join(es_paras)))
        elif nah_paras:
            for np in nah_paras:
                if len(np.split()) >= 7 and np.lower() not in seen:
                    seen.add(np.lower())
                    records.append(
                        DatasetRecord(
                            doc_group=f"{doc_group_prefix}_p{p_num:04d}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=np,
                            tgt_text=None,
                            variant=variant,
                            orthography=orthography,
                            domain=domain,
                            source=source,
                            license=license_spdx,
                            attribution=attribution,
                        )
                    )

    # Facing-page pairing on page_mono_buf (same PDF, consecutive pages p -> p+1)
    i = 0
    while i < len(page_mono_buf):
        pdf_a, pg_a, lang, txt = page_mono_buf[i]
        if lang == "nah":
            key = txt.lower()
            if key not in seen:
                seen.add(key)
                if (
                    i + 1 < len(page_mono_buf)
                    and page_mono_buf[i + 1][0] == pdf_a
                    and page_mono_buf[i + 1][1] == pg_a + 1
                    and page_mono_buf[i + 1][2] == "es"
                ):
                    es_txt = page_mono_buf[i + 1][3]
                    ratio = len(es_txt.split()) / max(1, len(txt.split()))
                    if 0.5 <= ratio <= 2.3:
                        records.append(
                            DatasetRecord(
                                doc_group=f"{doc_group_prefix}_g{pg_a:04d}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=LanguageCode.ES,
                                src_text=txt,
                                tgt_text=es_txt,
                                variant=variant,
                                orthography=orthography,
                                domain=domain,
                                source=f"{source}_es",
                                license=license_spdx,
                                attribution=attribution,
                            )
                        )
                        i += 2
                        continue
                records.append(
                    DatasetRecord(
                        doc_group=f"{doc_group_prefix}_g{pg_a:04d}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=txt,
                        tgt_text=None,
                        variant=variant,
                        orthography=orthography,
                        domain=domain,
                        source=source,
                        license=license_spdx,
                        attribution=attribution,
                    )
                )
        i += 1

    return records


def _americanist_to_sep(text: str) -> str:
    """Convert ColMex Americanist phonetic Nahuatl notation to clean SEP orthography."""
    s = text.replace("λ", "tl").replace("kʷ", "kw").replace("kwʷ", "kw").replace("kʷʷ", "kw")
    s = s.replace("c", "ts").replace("č", "ch").replace("š", "x").replace("ʔ", "'")
    s = s.replace(":", "")
    s = re.sub(r"(?<=[A-Za-zÁÉÍÓÚáéíóúñ'])-(?=[A-Za-zÁÉÍÓÚáéíóúñ'])", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return normalize_text(s)


def parse_eric_acaxochitlan_traces(traces_jsonl: Path) -> list[DatasetRecord]:
    """Parse ERIC ED378796 / ColMex (1980) Acaxochitlán, Hidalgo bilingual questionnaire."""
    if not traces_jsonl.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attr = (
        "Yolanda Lastra de Suárez (1980), Náhuatl de Acaxochitlán, Hidalgo "
        "(Archivo de Lenguas Indígenas de México, El Colegio de México / ERIC ED378796; "
        "research only)."
    )
    rows: list[OcrTraceRecord] = []
    for line in traces_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(OcrTraceRecord.model_validate_json(line))
    rows.sort(key=lambda r: r.page_number)

    full_text = "\n\n".join(
        _strip_page_chrome(r.corrected_markdown or r.raw_markdown)
        for r in rows
        if r.page_number >= 36
    )
    for raw_blk in re.split(r"\n\s*\n", full_text):
        lines = [ln.strip() for ln in raw_blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        es_line = re.sub(r"^\d{1,3}\.\s*", "", lines[0])
        es_line = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", es_line)
        es_line = _clean_text(es_line, strip_footnotes=True)
        if es_line.startswith("(") or es_line.startswith("#") or len(es_line.split()) < 3:
            continue
        nah_lines: list[str] = []
        for ln in lines[1:]:
            if ln.startswith("(") or ln.endswith(")"):
                break
            if ln.startswith("#") or ln.startswith("|"):
                break
            nah_lines.append(ln)
        if not nah_lines:
            continue
        nah_sep = _americanist_to_sep(" ".join(nah_lines))
        if is_spanish_prose(nah_sep, min_words=3):
            continue
        if len(nah_sep.split()) < 2 or has_ocr_garble(nah_sep) or has_ocr_garble(es_line):
            continue
        if _stopword_ratio(_fold_ascii(es_line), _ES_EXTENDED) < 0.14 or is_nah_or_pipil(
            es_line, min_words=3
        ):
            continue
        key = f"{nah_sep.lower()}||{es_line.lower()}"
        if key in seen:
            continue
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group="colmex_1980_acaxochitlan_nhw",
                tier=Tier.PARALLEL_GOLD,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.ES,
                src_text=nah_sep,
                tgt_text=es_line,
                variant=NahuatlVariant.NHW,
                orthography=Orthography.SEP,
                domain=Domain.EDUCATIONAL,
                source="colmex_1980_acaxochitlan_nhw_es",
                license=SpdxLicense.UNKNOWN,
                attribution=attr,
            )
        )
    return records
