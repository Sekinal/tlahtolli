"""Deterministic parsers for Tlahtolli v2.0 Public-Domain colonial VLM OCR prints (1550–1642).

All sources parsed here are verified Public Domain (16th–17th century Mexican imprints
digitized on Archive.org and transcribed with frontier VLM OCR), so every emitted record
carries ``SpdxLicense.PUBLIC_DOMAIN`` and boosts all three release tiers
(``apache2``, ``open_share_alike``, and ``research_all``):

1. Dominicos (1550) *Doctrina christiana en lengua española y mexicana* (2-col ``ES | nci``).
2. Fray Juan de la Anunciación (1575) *Doctrina christiana muy cumplida* (2-col ``nci | ES``).
3. Fray Juan de la Anunciación (1577) *Sermonario en lengua mexicana* (``nci`` sermons + ES).
4. Don Bartolomé de Alva (1634) *Confessionario mayor y menor* (2-col table ``nci | ES``).
5. Francisco de Lorra Baquio (1634) *Manual mexicano* (interleaved ``nci`` + *italic ES*).
6. Fray Diego de Galdo Guzmán (1642) *Arte mexicano* (``nci`` grammar prose + lexical glosses).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from tlahtolli.ingest.v16_sources import (
    ES_STOPWORDS as _BASE_ES_STOPWORDS,
)
from tlahtolli.ingest.v16_sources import (
    stopword_ratio as _stopword_ratio,
)
from tlahtolli.ingest.v17_sources import (
    is_strict_nahuatl as _is_strict_nahuatl,
)
from tlahtolli.ingest.v17_sources import (
    nah_token_ratio as _nah_token_ratio,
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

# Early Modern (16th–17th c.) Spanish stopwords + abbreviations supplementing modern Spanish.
_COLONIAL_ES_STOPWORDS: frozenset[str] = _BASE_ES_STOPWORDS | frozenset(
    {
        "vn",
        "vna",
        "vnos",
        "vnas",
        "assi",
        "ansi",
        "aquel",
        "aquella",
        "aquellos",
        "aquellas",
        "aquesto",
        "aquesta",
        "aqueste",
        "empero",
        "quando",
        "quãdo",
        "quanto",
        "quãto",
        "dixo",
        "hazer",
        "hizo",
        "dezir",
        "auia",
        "auemos",
        "aueys",
        "estaua",
        "estauan",
        "tãbien",
        "tambien",
        "tambie",
        "alli",
        "dios",
        "nuestro",
        "nuestra",
        "nuestros",
        "nuestras",
        "señor",
        "senor",
        "sino",
        "porque",
        "porq",
        "dela",
        "delos",
        "delas",
        "desta",
        "deste",
        "destos",
        "enel",
        "cõ",
        "q̃",
        "q̄",
        "d̄",
        "p̄",
        "tã",
        "quã",
        "siẽpre",
        "biuir",
        "biuen",
        "biuimos",
        "christianos",
        "peccado",
        "peccados",
        "pecado",
        "pecados",
        "cielo",
        "tierra",
        "hombre",
        "muger",
        "padre",
        "hijo",
        "madre",
        "luego",
        "aunque",
        "entonces",
        "despues",
        "antes",
        "siempre",
        "jamas",
        "ninguno",
        "ninguna",
        "alguna",
        "alguno",
        "todas",
        "todos",
        "otras",
        "otros",
        "mismo",
        "mesmo",
        "misma",
        "mesma",
        "manera",
        "quiere",
        "confessor",
        "confession",
        "sacramento",
        "christo",
        "jesu",
        "iesu",
        "sancto",
        "sancta",
        "sanctos",
        "espiritu",
        "spiritu",
    }
)

_LATIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "est",
        "sunt",
        "et",
        "in",
        "ad",
        "per",
        "cum",
        "non",
        "autem",
        "enim",
        "quia",
        "quod",
        "qui",
        "quae",
        "vel",
        "sed",
        "hoc",
        "ego",
        "tu",
        "vos",
        "nos",
        "dominus",
        "domini",
        "domino",
        "deus",
        "dei",
        "deo",
        "spiritus",
        "sanctus",
        "amen",
        "patris",
        "filii",
        "nomen",
        "nomine",
        "ecclesia",
        "baptizo",
        "absolvo",
    }
)

_WS_RE = re.compile(r"\s+")
_COLONIAL_HYPHEN_RE = re.compile(r"(?<=\w)[-=\u00ad]\s*\n\s*(?=\w)")
_MD_HEADING_COL_RE = re.compile(
    r"^(?:#{1,4}\s*|\*{2})?(?:Columna\s+(?:izquierda|derecha|1|2)|"
    r"Left\s+column|Right\s+column|"
    r"Español|Espanol|Castellano|Spanish|Nahuatl|Náhuatl|Mexicana|Mexicano)"
    r"[\s*:.\-—]*$",
    re.I,
)
_RUNNING_HEADER_RE = re.compile(
    r"^(?:"
    r"\d{1,4}"
    r"|[A-Za-z]{1,2}\s+[ijvxlc]{1,4}\.?"  # Folio signature marks: 'D ij', 'f ij', 'A iij'
    r"|fo\.?\s*[ijvxlcdm\d]+\.?"
    r"|.*?\bfo\.?\s+[ijvxlcdmr\d]{1,6}\.?\s*$"
    r"|(?:Confessionario|Manual|Doctrina|Sermonario|Arte|Prologo|Prólogo)\b.{0,45}\d{0,4}\.?"
    r"|(?:en\s+lengua\s+Mexicana|Mexicano|Castellano)\.?\s*\d{0,4}\.?"
    r"|(?:\d{1,3}\s+)?(?:Primero|Segundo|Tercero|Quarto|Quinto|Sexto|Septimo|Octauo|Noueno|Decimo|"
    r"Prim\.|Seg\.|Terc\.|Quar\.|Quin\.|Sext\.|Sept\.)\s+(?:articulo|Man\.|mandamiento)\b.{0,60}"
    r"|(?:\d{1,3}\s+)?Declaracion\s+(?:del|de|que)\s+.{0,55}"
    r"|(?:\d{1,3}\s+)?Dialogo\s+de\s+la\s+.{0,55}"
    r"|(?:\d{1,3}\s+)?Platica\s+para\s+.{0,55}"
    r"|(?:\d{1,3}\s+)?Mandamiento\s+de\s+.{0,55}"
    r"|(?:\d{1,3}\s+)?Articulo\s+de\s*la\s+\w+.{0,50}"
    r"|¶?\s*Serm[oõó]\.?[a-z]*\s+[ijvxlc\w]+\.?\s+sobre\s+.{0,50}"
    r"|(?:DOMINICA|DOMINI|IN\s+EPIPHANIA|IN\s+FESTO|FERIA|SERMO|DE\s+SANCT)\b.{0,50}"
    r"|§\.?\s*\d+\.?"
    r")$",
    re.I,
)
_TABLE_HDR_WORDS = frozenset(
    {
        "nahuatl",
        "náhuatl",
        "mexicano",
        "mexicana",
        "español",
        "espanol",
        "castellano",
        "spanish",
        "latin",
        "latín",
        "columna izquierda",
        "columna derecha",
    }
)
_HTML_TAG_RE = re.compile(r"</?(?:u|i|b|em|strong|sup|sub|br)\b[^>]*>", re.I)
_MD_DECOR_RE = re.compile(r"[*_`#]+")
_INLINE_ITALIC_GLOSS_RE = re.compile(
    r"\*([A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō'\-]{3,45}(?:\s+[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō'\-]{2,35}){0,4})\*"
    r"\s*[,;:\-—–=]+\s*"
    r"(?:quiere\s+dezir|significa|es|vale)?\s*"
    r"([A-Za-zÀ-ÖØ-öø-ÿñÑ\s'\-]{3,80}?)(?=[.,\n;]|$)",
    re.I,
)
_GRAMMAR_GLOSS_RE = re.compile(
    r"(?:(?:assi|ansi)\s+como|[.,;:]\s*)"
    r"([A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōũãẽĩõ'\-]{3,35}(?:\s+[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōũãẽĩõ'\-]{2,30}){0,3})"
    r"\s*[.,;:]\s*"
    r"(?:significa|qu[eèé]\s+quiere\s+dezir|quiere\s+dezir|que\s+dize|por\s+(?=[a-záéíóú]))\s*"
    r"([A-Za-zÀ-ÖØ-öø-ÿñÑ\s'\-]{3,70}?)(?=[.,;\n]|$)",
    re.I,
)


def _load_sorted_traces(traces_path: Path) -> list[OcrTraceRecord]:
    """Load and deduplicate OCR traces by ``page_number`` (keeping latest entry per page)."""
    if not traces_path.exists():
        return []
    by_page: dict[int, OcrTraceRecord] = {}
    for line in traces_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            tr = OcrTraceRecord.model_validate_json(line)
        except ValueError:
            continue
        by_page[tr.page_number] = tr
    return [by_page[k] for k in sorted(by_page)]


def _clean_colonial_text(raw: str) -> str:
    """Rejoin colonial line-wrap hyphens (``-`` / ``=``), drop markdown decor, normalize."""
    txt = _HTML_TAG_RE.sub(" ", raw)
    txt = _COLONIAL_HYPHEN_RE.sub("", txt)
    txt = _MD_DECOR_RE.sub("", txt)
    txt = txt.replace("¶", " ").replace("⁊", "y")
    return normalize_text(_WS_RE.sub(" ", txt).strip())


def _is_italic_paragraph(raw_para: str) -> bool:
    """Return True if a raw markdown paragraph is predominantly wrapped in ``*...*``."""
    s = raw_para.strip()
    if len(s) < 12:
        return False
    if s.startswith("*") and not s.startswith("**") and s.endswith("*"):
        return True
    italic_chars = sum(len(m.group(1)) for m in re.finditer(r"(?<!\*)\*([^*\n]+)\*(?!\*)", s))
    plain_len = max(1, len(re.sub(r"\s+", "", s)))
    return (italic_chars / plain_len) >= 0.72


def _classify_colonial_paragraph(text: str) -> Literal["nah", "es", "other"]:
    """Classify a cleaned colonial paragraph as Classical Nahuatl (``nah``), Spanish (``es``),
    or ``other`` (Latin, headers, mixed noise).
    """
    words = text.split()
    if len(words) < 4:
        return "other"
    if has_ocr_garble(text):
        return "other"

    es_ratio = _stopword_ratio(text, _COLONIAL_ES_STOPWORDS)
    la_ratio = _stopword_ratio(text, _LATIN_STOPWORDS)
    nah_ratio = _nah_token_ratio(text)

    if la_ratio >= 0.30 and nah_ratio < 0.20:
        return "other"

    # Strong Spanish signal
    if es_ratio >= 0.24 and es_ratio > nah_ratio + 0.06:
        return "es"

    # Strong Classical Nahuatl signal
    if (
        nah_ratio >= 0.24
        and es_ratio <= 0.16
        and _is_strict_nahuatl(text, min_words=4, min_nah_density=0.22)
    ):
        return "nah"

    # Secondary tie-breaker for shorter or mixed-loanword passages (e.g. 'Dios Spiritu sancto')
    if nah_ratio >= 0.28 and es_ratio <= 0.20:
        return "nah"
    if es_ratio >= 0.18 and nah_ratio < 0.14:
        return "es"
    return "other"


def _sane_parallel_ratio(nah: str, es: str, *, lo: float = 0.32, hi: float = 3.2) -> bool:
    """Check that Nahuatl and Spanish text lengths are plausibly parallel."""
    n_len = max(1, len(nah))
    e_len = max(1, len(es))
    ratio = n_len / e_len
    return lo <= ratio <= hi


def _is_boilerplate_or_header(raw_para: str) -> bool:
    """Return True if a raw paragraph is a column marker, running folio header, or signature."""
    lines = [ln.strip() for ln in raw_para.splitlines() if ln.strip()]
    if not lines:
        return True
    joined = _WS_RE.sub(" ", " ".join(lines)).strip()
    if joined in {"---", "***", "[blank]", "[ilustración]", "[grabado]"}:
        return True
    if _MD_HEADING_COL_RE.match(joined):
        return True
    return bool(len(lines) == 1 and len(joined) <= 75 and _RUNNING_HEADER_RE.match(joined))


def _split_page_paragraphs(raw_md: str) -> list[tuple[str, str, bool]]:
    """Split a page's markdown into ``(raw_para, clean_para, is_italic)`` tuples,
    stripping standalone running headers, horizontal rules, and column markers.
    """
    out: list[tuple[str, str, bool]] = []
    # Normalize horizontal rules into paragraph breaks
    norm_md = re.sub(r"\n\s*---+\s*\n", "\n\n", raw_md)
    for chunk in re.split(r"\n\s*\n", norm_md):
        if not chunk.strip():
            continue
        # Strip leading/trailing running-header or column-label lines inside a chunk
        kept_lines: list[str] = []
        for ln in chunk.splitlines():
            s = ln.strip()
            if not s or s in {"---", "***"}:
                continue
            if _MD_HEADING_COL_RE.match(s):
                continue
            if not kept_lines and len(s) <= 70 and _RUNNING_HEADER_RE.match(s):
                continue
            kept_lines.append(ln)
        if not kept_lines:
            continue
        raw_p = "\n".join(kept_lines).strip()
        if _is_boilerplate_or_header(raw_p):
            continue
        clean_p = _clean_colonial_text(raw_p)
        if not clean_p:
            continue
        out.append((raw_p, clean_p, _is_italic_paragraph(raw_p)))
    return out


def parse_colonial_pd_traces(
    traces_path: Path,
    *,
    source: str,
    attribution: str,
    layout: Literal["columns", "interleaved", "table", "sermon_or_grammar"] = "columns",
    domain: Domain = Domain.RELIGIOUS,
    variant: NahuatlVariant = NahuatlVariant.NCI,
    orthography: Orthography = Orthography.TRADITIONAL,
    license_spdx: SpdxLicense = SpdxLicense.PUBLIC_DOMAIN,
    min_mono_words: int = 8,
) -> list[DatasetRecord]:
    """Parse VLM OCR traces of a 16th–17th c. Public-Domain colonial Nahuatl imprint.

    Supports all four print layouts encountered in early Mexican imprints:
    - ``"columns"``: 2-column parallel pages (Dominicos 1550, Anunciación 1575).
    - ``"table"``: Markdown ``| Nahuatl | Español |`` tables (Alva 1634).
    - ``"interleaved"``: Alternating roman ``nci`` and *italic Spanish* paragraphs
      (Lorra Baquio 1634).
    - ``"sermon_or_grammar"``: Primarily monolingual ``nci`` sermons or Spanish-framed
      grammars with inline Nahuatl glosses (Anunciación 1577, Galdo Guzmán 1642).
    """
    traces = _load_sorted_traces(traces_path)
    if not traces:
        return []

    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    def _emit_parallel(nah: str, es: str, page_num: int, *, allow_lexical: bool = True) -> None:
        if has_ocr_garble(nah) or has_ocr_garble(es):
            return
        n_words = len(nah.split())
        e_words = len(es.split())
        if n_words < 2 or e_words < 2:
            return
        if not _sane_parallel_ratio(nah, es):
            return
        key = (nah.lower(), es.lower())
        if key in seen_par:
            return
        seen_par.add(key)
        tier = (
            Tier.PARALLEL_GOLD
            if (n_words >= 5 and e_words >= 5) or not allow_lexical
            else Tier.LEXICAL_MORPH
        )
        records.append(
            DatasetRecord(
                doc_group=f"{source}_p{page_num // 10}",
                tier=tier,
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

    def _emit_mono(nah: str, page_num: int) -> None:
        if len(nah.split()) < min_mono_words or has_ocr_garble(nah):
            return
        if not _is_strict_nahuatl(nah, min_words=min_mono_words, min_nah_density=0.25):
            return
        if _stopword_ratio(nah, _COLONIAL_ES_STOPWORDS) > 0.16:
            return
        key = nah.lower()
        if key in seen_mono:
            return
        seen_mono.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"{source}_mono_p{page_num // 10}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                tgt_lang=None,
                src_text=nah,
                tgt_text=None,
                variant=variant,
                orthography=orthography,
                domain=domain,
                source=source,
                license=license_spdx,
                attribution=attribution,
            )
        )

    for tr in traces:
        raw = (tr.corrected_markdown or tr.raw_markdown or "").strip()
        if not raw or raw == "[blank]":
            continue

        # Pass 1: Markdown 2-column parallel tables (Alva 1634 + occasional pages in others)
        table_lines: list[str] = []
        non_table_lines: list[str] = []
        for ln in raw.splitlines():
            st = ln.strip()
            if st.startswith("|") and st.endswith("|") and st.count("|") >= 3:
                table_lines.append(st)
            else:
                non_table_lines.append(ln)

        for st in table_lines:
            cells = [_clean_colonial_text(c) for c in st.strip("|").split("|")]
            if len(cells) < 2 or all(set(c) <= set("-: ") for c in cells):
                continue
            c0, c1 = cells[0], cells[1]
            if not c0 or not c1:
                continue
            if c0.lower() in _TABLE_HDR_WORDS or c1.lower() in _TABLE_HDR_WORDS:
                continue
            r0 = _nah_token_ratio(c0)
            r1 = _nah_token_ratio(c1)
            e0 = _stopword_ratio(c0, _COLONIAL_ES_STOPWORDS)
            e1 = _stopword_ratio(c1, _COLONIAL_ES_STOPWORDS)
            if max(r0, r1) < 0.18:
                continue
            if (r0 - e0) >= (r1 - e1):
                nah, es = c0, c1
                nah_es_ratio = e0
                es_nah_ratio = r1
            else:
                nah, es = c1, c0
                nah_es_ratio = e1
                es_nah_ratio = r0
            if nah_es_ratio > 0.22 or es_nah_ratio > 0.35:
                continue
            # Reject shifted table rows where numbered questions disagree across columns
            # (e.g., Alva 1634 Q12 paired with Q10 due to column drift), preserving NAH as CPT_MONO.
            m_n = re.match(r"^(\d{1,2})\b", nah)
            m_e = re.match(r"^(\d{1,2})\b", es)
            if (m_n is None) != (m_e is None) or (
                m_n is not None and m_e is not None and m_n.group(1) != m_e.group(1)
            ):
                _emit_mono(re.sub(r"^\d{1,2}\s+", "", nah), tr.page_number)
                continue
            _emit_parallel(nah, es, tr.page_number, allow_lexical=True)

        remainder = "\n".join(non_table_lines).strip()
        if not remainder:
            continue

        paras = _split_page_paragraphs(remainder)
        if not paras:
            continue

        classified: list[tuple[Literal["nah", "es", "other"], str, bool]] = [
            (_classify_colonial_paragraph(clean_p), clean_p, is_it) for _, clean_p, is_it in paras
        ]

        if layout == "columns":
            nah_paras = [txt for lang, txt, _ in classified if lang == "nah"]
            es_paras = [txt for lang, txt, _ in classified if lang == "es"]
            if nah_paras and es_paras:
                if len(nah_paras) == len(es_paras) and all(
                    _sane_parallel_ratio(n, e) for n, e in zip(nah_paras, es_paras, strict=True)
                ):
                    for n_txt, e_txt in zip(nah_paras, es_paras, strict=True):
                        _emit_parallel(n_txt, e_txt, tr.page_number, allow_lexical=False)
                else:
                    nah_all = " ".join(nah_paras)
                    es_all = " ".join(es_paras)
                    if _sane_parallel_ratio(nah_all, es_all, lo=0.35, hi=2.8):
                        _emit_parallel(nah_all, es_all, tr.page_number, allow_lexical=False)
                    else:
                        for n_txt in nah_paras:
                            _emit_mono(n_txt, tr.page_number)
            else:
                for n_txt in nah_paras:
                    _emit_mono(n_txt, tr.page_number)

        elif layout == "interleaved":
            # Group consecutive NAH paragraphs and consecutive ES paragraphs, then pair NAH -> ES.
            runs: list[tuple[Literal["nah", "es", "other"], str]] = []
            for lang, txt, is_it in classified:
                # Italic paragraphs in Lorra Baquio are Spanish translations even when short
                eff_lang: Literal["nah", "es", "other"] = lang
                if (
                    is_it
                    and lang == "other"
                    and _stopword_ratio(txt, _COLONIAL_ES_STOPWORDS) >= 0.14
                ):
                    eff_lang = "es"
                if runs and runs[-1][0] == eff_lang and eff_lang in {"nah", "es"}:
                    runs[-1] = (eff_lang, f"{runs[-1][1]} {txt}")
                else:
                    runs.append((eff_lang, txt))

            idx = 0
            while idx < len(runs):
                lang, txt = runs[idx]
                if lang == "nah":
                    if (
                        idx + 1 < len(runs)
                        and runs[idx + 1][0] == "es"
                        and _sane_parallel_ratio(txt, runs[idx + 1][1], lo=0.28, hi=3.4)
                    ):
                        _emit_parallel(txt, runs[idx + 1][1], tr.page_number, allow_lexical=False)
                        idx += 2
                        continue
                    _emit_mono(txt, tr.page_number)
                idx += 1

        elif layout == "table":
            # Fallback for non-table pages in Alva 1634 (e.g., bilingual prologue/interleaved)
            nah_paras = [txt for lang, txt, _ in classified if lang == "nah"]
            es_paras = [txt for lang, txt, _ in classified if lang == "es"]
            if nah_paras and es_paras and len(nah_paras) == len(es_paras):
                for n_txt, e_txt in zip(nah_paras, es_paras, strict=True):
                    if _sane_parallel_ratio(n_txt, e_txt):
                        _emit_parallel(n_txt, e_txt, tr.page_number, allow_lexical=False)
                    else:
                        _emit_mono(n_txt, tr.page_number)
            else:
                for n_txt in nah_paras:
                    _emit_mono(n_txt, tr.page_number)

        else:  # "sermon_or_grammar"
            # Extract inline italic and colonial Spanish grammar glosses (Galdo 1642, Ávila 1717)
            for rx in (_INLINE_ITALIC_GLOSS_RE, _GRAMMAR_GLOSS_RE):
                for m in rx.finditer(remainder):
                    nah_g = _clean_colonial_text(m.group(1)).strip(" .,;:")
                    es_g = _clean_colonial_text(m.group(2)).strip(" .,;:")
                    if (
                        len(nah_g) >= 3
                        and len(es_g) >= 3
                        and len(nah_g.split()) <= 5
                        and len(es_g.split()) <= 10
                        and _nah_token_ratio(nah_g) >= 0.45
                        and _stopword_ratio(nah_g, _COLONIAL_ES_STOPWORDS) == 0.0
                        and _nah_token_ratio(es_g) < 0.20
                    ):
                        key = (nah_g.lower(), es_g.lower())
                        if (
                            key not in seen_par
                            and not has_ocr_garble(nah_g)
                            and not has_ocr_garble(es_g)
                        ):
                            seen_par.add(key)
                            records.append(
                                DatasetRecord(
                                    doc_group=f"{source}_lex_p{tr.page_number // 10}",
                                    tier=Tier.LEXICAL_MORPH,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.ES,
                                    src_text=nah_g,
                                    tgt_text=es_g,
                                    variant=variant,
                                    orthography=orthography,
                                    domain=domain,
                                    source=source,
                                    license=license_spdx,
                                    attribution=attribution,
                                )
                            )

            # Emit pure Classical Nahuatl sermon/grammar prose as CPT_MONO (never pair
            # unrelated Spanish commentary with a Nahuatl sermon paragraph).
            for lang, txt, _ in classified:
                if lang == "nah":
                    _emit_mono(txt, tr.page_number)

    return records


def parse_biondelli_1858_evangeliarium_traces(
    traces_path: Path,
    *,
    source: str = "biondelli_1858_evangeliarium_nci_pd",
    attribution: str = (
        "Bernardino de Sahagún / Bernardino Biondelli (1858), Evangeliarium, epistolarium "
        "et lectionarium Aztecum sive Mexicanum, Public Domain."
    ),
) -> list[DatasetRecord]:
    """Parse Sahagún/Biondelli (1858) *Evangeliarium Aztecum* VLM OCR traces (``nci <-> LA``).

    Extracts verse-aligned ``| Nahuatl | Latin |`` Markdown table rows as ``PARALLEL_GOLD``
    (``src_lang=NAH``, ``tgt_lang=LA``, ``SpdxLicense.PUBLIC_DOMAIN``) and any standalone
    Classical Nahuatl passages as ``CPT_MONO``.
    """
    traces = _load_sorted_traces(traces_path)
    if not traces:
        return []

    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    for tr in traces:
        raw = (tr.corrected_markdown or tr.raw_markdown or "").strip()
        if not raw or raw == "[blank]":
            continue

        non_table: list[str] = []
        for ln in raw.splitlines():
            st = ln.strip()
            if st.startswith("|") and st.endswith("|") and st.count("|") >= 3:
                cells = [_clean_colonial_text(c) for c in st.strip("|").split("|")]
                if len(cells) < 2 or all(set(c) <= set("-: ") for c in cells):
                    continue
                c0, c1 = cells[0], cells[1]
                if not c0 or not c1:
                    continue
                if c0.lower() in _TABLE_HDR_WORDS or c1.lower() in _TABLE_HDR_WORDS:
                    continue
                if has_ocr_garble(c0) or has_ocr_garble(c1):
                    continue
                r0 = _nah_token_ratio(c0)
                r1 = _nah_token_ratio(c1)
                la0 = _stopword_ratio(c0, _LATIN_STOPWORDS)
                la1 = _stopword_ratio(c1, _LATIN_STOPWORDS)
                if max(r0, r1) < 0.22:
                    continue
                if (r0 - la0) >= (r1 - la1):
                    nah, lat = c0, c1
                    nah_la = la0
                else:
                    nah, lat = c1, c0
                    nah_la = la1
                if nah_la > 0.22 or len(nah.split()) < 3 or len(lat.split()) < 3:
                    continue
                if not _sane_parallel_ratio(nah, lat, lo=0.25, hi=3.8):
                    continue
                key = (nah.lower(), lat.lower())
                if key in seen_par:
                    continue
                seen_par.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"{source}_p{tr.page_number // 10}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.LA,
                        src_text=nah,
                        tgt_text=lat,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.RELIGIOUS,
                        source=source,
                        license=SpdxLicense.PUBLIC_DOMAIN,
                        attribution=attribution,
                    )
                )
            else:
                non_table.append(ln)

        rem = "\n".join(non_table).strip()
        if not rem:
            continue
        for _, clean_p, _ in _split_page_paragraphs(rem):
            if (
                len(clean_p.split()) >= 8
                and not has_ocr_garble(clean_p)
                and _stopword_ratio(clean_p, _LATIN_STOPWORDS) < 0.20
                and _stopword_ratio(clean_p, _COLONIAL_ES_STOPWORDS) < 0.16
                and _is_strict_nahuatl(clean_p, min_words=8, min_nah_density=0.25)
            ):
                mkey = clean_p.lower()
                if mkey not in seen_mono:
                    seen_mono.add(mkey)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_mono_p{tr.page_number // 10}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=clean_p,
                            tgt_text=None,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.RELIGIOUS,
                            source=source,
                            license=SpdxLicense.PUBLIC_DOMAIN,
                            attribution=attribution,
                        )
                    )

    return records


_BOAS_INFORMANT_TAIL_RE = re.compile(r"(?:\s+(?:A|Ep|F|Fr|Jo|M|Mr|P|S|I|II))+\s*$")
_BOAS_LINE_RE = re.compile(
    r"^\s*\*([^*\n]{2,140})\*\s+(?:\([^)\n]{2,60}\)\s+)?([A-Za-zÀ-ÖØ-öø-ÿ¡¿\"'][^*\n]{2,160})$"
)


def parse_avila_1717_platicas_traces(
    traces_path: Path,
    *,
    source: str = "avila_1717_arte_platicas_nci_pd",
    attribution: str = (
        "Fray Francisco de Ávila (1717), Arte de la lengua mexicana y breves pláticas, "
        "Public Domain."
    ),
) -> list[DatasetRecord]:
    """Parse Ávila (1717) *Arte y breves pláticas* traces.

    Joins line-by-line ``| Español | Nahuatl |`` Plática pages into coherent page-level
    ``PARALLEL_GOLD`` ``nci <-> ES`` pairs, and delegates grammar pages to
    ``parse_colonial_pd_traces(..., layout="sermon_or_grammar")``.
    """
    traces = _load_sorted_traces(traces_path)
    if not traces:
        return []

    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    grammar_pages: set[int] = set()

    for tr in traces:
        raw = (tr.corrected_markdown or tr.raw_markdown or "").strip()
        if not raw or raw == "[blank]":
            continue
        es_rows: list[str] = []
        nah_rows: list[str] = []
        is_platica_table = False
        for ln in raw.splitlines():
            st = ln.strip()
            if not (st.startswith("|") and st.endswith("|") and st.count("|") >= 3):
                continue
            cells = [_clean_colonial_text(c) for c in st.strip("|").split("|")]
            if len(cells) < 2 or all(set(c) <= set("-: ") for c in cells):
                continue
            c0, c1 = cells[0], cells[1]
            if c0.lower() in {"español", "espanol", "castellano"} and c1.lower() in {
                "nahuatl",
                "náhuatl",
                "mexicano",
            }:
                is_platica_table = True
                continue
            if c0.lower() in {"nahuatl", "náhuatl", "mexicano"} and c1.lower() in {
                "español",
                "espanol",
                "castellano",
            }:
                is_platica_table = True
                continue
            if not c0 or not c1:
                continue
            if len(cells) == 2:
                es_rows.append(c0)
                nah_rows.append(c1)

        if is_platica_table and len(es_rows) >= 5 and len(nah_rows) >= 5:
            j0 = _WS_RE.sub(" ", " ".join(es_rows)).strip()
            j1 = _WS_RE.sub(" ", " ".join(nah_rows)).strip()
            # Ensure Nahuatl is src and Spanish is tgt regardless of column order
            if _nah_token_ratio(j0) > _nah_token_ratio(j1):
                nah_txt, es_txt = j0, j1
            else:
                nah_txt, es_txt = j1, j0
            if (
                not has_ocr_garble(nah_txt)
                and not has_ocr_garble(es_txt)
                and _nah_token_ratio(nah_txt) >= 0.22
                and _stopword_ratio(nah_txt, _COLONIAL_ES_STOPWORDS) <= 0.18
                and _sane_parallel_ratio(nah_txt, es_txt)
            ):
                key = (nah_txt.lower(), es_txt.lower())
                if key not in seen:
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_platica_p{tr.page_number // 5}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah_txt,
                            tgt_text=es_txt,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.RELIGIOUS,
                            source=source,
                            license=SpdxLicense.PUBLIC_DOMAIN,
                            attribution=attribution,
                        )
                    )
                continue
        grammar_pages.add(tr.page_number)

    # Also extract inline grammar glosses and prose from non-plática pages
    for rec in parse_colonial_pd_traces(
        traces_path,
        source=source,
        attribution=attribution,
        layout="sermon_or_grammar",
        domain=Domain.DICTIONARY,
    ):
        if rec.tier == Tier.LEXICAL_MORPH or rec.tier == Tier.CPT_MONO:
            k = (rec.src_text.lower(), (rec.tgt_text or "").lower())
            if k not in seen and len(rec.src_text.split()) >= 1:
                seen.add(k)
                records.append(rec)
    return records


def parse_boas_1917_pochutla_traces(
    traces_path: Path,
    *,
    source: str = "boas_1917_pochutla_nah_pd",
    attribution: str = (
        "Franz Boas (1917), El Dialecto Mexicano de Pochutla, Oaxaca (IJAL Vol. 1, No. 1), "
        "Public Domain."
    ),
) -> list[DatasetRecord]:
    """Parse Franz Boas (1917) *El Dialecto Mexicano de Pochutla, Oaxaca* VLM OCR traces.

    Extracts Pochutec Nahuan ↔ Spanish lexical items, verb paradigms (2-col and 4-col tables),
    and full parallel example sentences with field informant abbreviations stripped.
    """
    traces = _load_sorted_traces(traces_path)
    if not traces:
        return []

    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()

    def _add_pair(poch_raw: str, es_raw: str, page_num: int) -> None:
        poch = _clean_colonial_text(poch_raw).strip(" .,;:()")
        es = _BOAS_INFORMANT_TAIL_RE.sub("", _clean_colonial_text(es_raw)).strip(" .,;:")
        # Strip inline parenthetical comparative Mexicano citations like '(mex. tzapotl)'
        es = re.sub(r"^\(mex\.[^)]+\)\s*", "", es, flags=re.I).strip(" .,;:")
        if len(poch) < 2 or len(es) < 2:
            return
        if has_ocr_garble(poch) or has_ocr_garble(es):
            return
        if poch.lower() in {"mexicano", "pochutla", "español", "espanol", "verbo", "nombre"}:
            return
        if es.lower() in {"mexicano", "pochutla", "imp.", "p.", "f.", "pret.", "fut."}:
            return
        if re.match(r"^(?:imp\.|p\.|f\.|pret\.|fut\.|pres\.|sing\.|pl\.)", es, re.I):
            return
        if _stopword_ratio(poch, _COLONIAL_ES_STOPWORDS) > 0.20:
            return
        key = (poch.lower(), es.lower())
        if key in seen:
            return
        seen.add(key)
        tier = (
            Tier.PARALLEL_GOLD
            if len(poch.split()) >= 3 and len(es.split()) >= 3
            else Tier.LEXICAL_MORPH
        )
        records.append(
            DatasetRecord(
                doc_group=f"{source}_p{page_num // 5}",
                tier=tier,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.ES,
                src_text=poch,
                tgt_text=es,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.DICTIONARY if tier == Tier.LEXICAL_MORPH else Domain.CONVERSATIONAL,
                source=source,
                license=SpdxLicense.PUBLIC_DOMAIN,
                attribution=attribution,
            )
        )

    for tr in traces:
        raw = (tr.corrected_markdown or tr.raw_markdown or "").strip()
        if not raw or raw == "[blank]":
            continue
        for ln in raw.splitlines():
            st = ln.strip()
            if not st or st.startswith("<!--") or "INTERNATIONAL JOURNAL" in st.upper():
                continue
            # 2-column or 4-column verb paradigm tables: | *poch* | es | *poch2* | es2 |
            if st.startswith("|") and st.endswith("|") and st.count("|") >= 3:
                raw_cells = [c.strip() for c in st.strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in raw_cells):
                    continue
                for i in range(0, len(raw_cells) - 1, 2):
                    c_left, c_right = raw_cells[i], raw_cells[i + 1]
                    if "*" in c_left and "*" not in c_right:
                        _add_pair(c_left, c_right, tr.page_number)
                continue
            # Dictionary / example sentence lines: *pochutec* spanish S
            m = _BOAS_LINE_RE.match(st)
            if m:
                _add_pair(m.group(1), m.group(2), tr.page_number)

    return records
