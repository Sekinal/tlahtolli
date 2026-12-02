"""Deterministic parsers for Tlahtolli v1.7 open-web, academic journal, and Wave 10 PD sources.

Covers:
1. HuggingFaceFW/fineweb-2 Nahuan web corpus parquets (strictly non-religious filter +
   per-paragraph Nahuatl token density guard; ODC-By -> research_all).
2. OPUS Moses parallel zips (``translatewiki``, ``wikimedia``; CC-BY-SA-4.0 / MIT).
3. Wikimedia Incubator living-variant Nahuatl wikis (``Wp/nch``, ``Wp/nhn``, ``Wp/nhe``, etc.;
   CC-BY-SA-4.0 -> open_share_alike).
4. UNAM *Tlalocan* & *Estudios de Cultura Náhuatl* OJS born-digital PDF collections
   (variant-aware living & classical extraction with strict Nahuatl density filtering).
5. Wave 10 Public-Domain pre-1929 Archive.org colonial prose & bilingual parallel OCR traces
   (``Public-Domain`` -> apache2).
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.parse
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
    NAH_MARKERS as _NAH_MARKERS,
)
from tlahtolli.ingest.v16_sources import (
    stopword_ratio as _stopword_ratio,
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
_RELIGIOUS_URL_HINTS = (
    "bible",
    "ebible",
    "biblia",
    "jw.org",
    "wol.jw",
    "scripture",
    "watchtower",
    "churchofjesuschrist",
    "lds.org",
    "youversion",
    "faithcomesbyhearing",
    "globalrecordings",
    "godrules",
    "gospel",
    "iglesia",
    "cristo",
    "dios",
)
_BOILERPLATE_HINTS = (
    "estimado usuario",
    "reproduccion digital",
    "todos los derechos reservados",
    "política de privacidad",
    "cookie",
    "skip to content",
    "iniciar sesión",
    "javascript",
    "creativecommons.org",
)
_VARIANT_CODE_MAP: dict[str, NahuatlVariant] = {
    v.value: v for v in NahuatlVariant if v != NahuatlVariant.UNKNOWN
}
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
    }
)
_FR_STOPWORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "des",
        "du",
        "de",
        "et",
        "est",
        "sont",
        "dans",
        "pour",
        "avec",
        "sur",
        "par",
        "qui",
        "que",
        "une",
        "un",
        "au",
        "aux",
        "ce",
        "cette",
        "ces",
        "mais",
        "ou",
        "où",
        "son",
        "sa",
        "ses",
        "leur",
        "leurs",
        "ils",
        "elles",
        "nous",
        "vous",
        "fut",
        "furent",
        "avait",
        "ont",
    }
)


def _nah_token_ratio(text: str) -> float:
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñĀĒĪŌāēīōÎîÊêÔôÂâŠš'’]+", text)
    if not toks:
        return 0.0
    return sum(1 for t in toks if _NAH_MARKERS.search(t)) / len(toks)


def _is_strict_nahuatl(
    text: str,
    *,
    min_words: int = 8,
    min_nah_density: float = 0.28,
    max_es_ratio: float = 0.12,
    max_en_ratio: float = 0.12,
) -> bool:
    words = text.split()
    if len(words) < min_words:
        return False
    if has_ocr_garble(text):
        return False
    if _stopword_ratio(text, _ES_STOPWORDS) > max_es_ratio:
        return False
    if _stopword_ratio(text, _EN_STOPWORDS) > max_en_ratio:
        return False
    if _stopword_ratio(text, _LATIN_STOPWORDS) > 0.10:
        return False
    if _stopword_ratio(text, _FR_STOPWORDS) > 0.14:
        return False
    return _nah_token_ratio(text) >= min_nah_density


def _domain_for_url(url: str) -> Domain:
    low = url.lower()
    if any(k in low for k in _RELIGIOUS_URL_HINTS):
        return Domain.RELIGIOUS
    if "wikipedia.org" in low or "wiktionary.org" in low or "medicinatradicional" in low:
        return Domain.ENCYCLOPEDIC
    if "gob.mx" in low or "ohchr.org" in low or "constitucion" in low or "inali" in low:
        return Domain.CIVIC
    if "noticias" in low or "opinion" in low or "periodico" in low:
        return Domain.NEWS
    if "temoa.iib.unam.mx" in low or "amoxcalli" in low or "elem.mx" in low:
        return Domain.LITERARY
    return Domain.UNKNOWN


# ---------------------------------------------------------------------------
# 1. HuggingFaceFW/fineweb-2 Nahuan Web Corpus Parquets
# ---------------------------------------------------------------------------


def parse_fineweb2_dir(
    fw2_dir: Path,
    *,
    include_religious: bool = False,
    skip_wikipedia: bool = True,
) -> list[DatasetRecord]:
    """Parse FineWeb-2 Nahuan parquets into clean, non-religious monolingual paragraphs."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "HuggingFaceFW/fineweb-2 Nahuan subsets (ODC-By-1.0; "
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2; research pool)."
    )

    for pq_path in sorted(fw2_dir.rglob("*.parquet")):
        if "_removed" in str(pq_path):
            continue
        # Extract ISO code from parent dir like data/nch_Latn/train/000_00000.parquet
        var_code = ""
        for part in pq_path.parts:
            if part.endswith("_Latn"):
                var_code = part.split("_")[0].lower()
                break
        variant = _VARIANT_CODE_MAP.get(var_code, NahuatlVariant.UNKNOWN)

        tbl = pq.read_table(pq_path)
        texts = tbl.column("text").to_pylist()
        urls = tbl.column("url").to_pylist() if "url" in tbl.column_names else [""] * len(texts)

        for doc_idx, (doc_text, raw_url) in enumerate(zip(texts, urls, strict=False)):
            if not doc_text:
                continue
            url = str(raw_url or "")
            low_url = url.lower()
            if skip_wikipedia and ("wikipedia.org" in low_url or "wiktionary.org" in low_url):
                continue
            dom = _domain_for_url(url)
            if dom == Domain.RELIGIOUS and not include_religious:
                continue
            host = urllib.parse.urlparse(url).netloc.lower() or "web"
            host_slug = re.sub(r"[^a-z0-9]+", "_", host).strip("_")[:32] or "web"

            for raw_para in re.split(r"\n+", str(doc_text)):
                para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
                if not para or len(para) < 25:
                    continue
                low_p = para.lower()
                if any(b in low_p for b in _BOILERPLATE_HINTS):
                    continue
                if "http://" in low_p or "https://" in low_p or "|" in para:
                    continue
                if not _is_strict_nahuatl(para, min_words=8, min_nah_density=0.26):
                    continue
                key = para.lower()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"fineweb2_{var_code or 'nah'}_{host_slug}_{doc_idx // 5}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=para,
                        tgt_text=None,
                        variant=variant,
                        orthography=Orthography.UNKNOWN,
                        domain=dom,
                        source=f"fineweb2_{var_code or 'nah'}",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
    return records


# ---------------------------------------------------------------------------
# 2. OPUS Moses Parallel Zips (translatewiki, wikimedia)
# ---------------------------------------------------------------------------


def parse_opus_moses_zip(
    zip_path: Path,
    *,
    other_lang: LanguageCode,
    source: str,
    license_spdx: SpdxLicense,
    attribution: str,
    domain: Domain = Domain.CIVIC,
) -> list[DatasetRecord]:
    """Parse an OPUS Moses ``.txt.zip`` archive with aligned Nahuatl and EN/ES files."""
    if not zip_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        nah_name = next((n for n in names if n.endswith(".nah")), None)
        oth_name = next((n for n in names if n.endswith(f".{other_lang.value}")), None)
        if not (nah_name and oth_name):
            return []
        nah_lines = zf.read(nah_name).decode("utf-8", errors="replace").splitlines()
        oth_lines = zf.read(oth_name).decode("utf-8", errors="replace").splitlines()

    for idx, (n_raw, o_raw) in enumerate(zip(nah_lines, oth_lines, strict=False)):
        nah = normalize_text(_WS_RE.sub(" ", n_raw).strip())
        oth = normalize_text(_WS_RE.sub(" ", o_raw).strip())
        if len(nah) < 2 or len(oth) < 2 or nah.lower() == oth.lower():
            continue
        if has_ocr_garble(nah) or has_ocr_garble(oth):
            continue
        # Skip pure placeholder/code UI strings like "$1" or "{{SITENAME}}"
        if "{{" in nah or "$1" in nah or "%s" in nah:
            continue
        key = (nah.lower(), oth.lower())
        if key in seen:
            continue
        seen.add(key)
        tier = Tier.PARALLEL_GOLD if len(nah.split()) >= 3 else Tier.LEXICAL_MORPH
        records.append(
            DatasetRecord(
                doc_group=f"{source}_{idx // 100}",
                tier=tier,
                src_lang=LanguageCode.NAH,
                tgt_lang=other_lang,
                src_text=nah,
                tgt_text=oth,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.UNKNOWN,
                domain=domain,
                source=source,
                license=license_spdx,
                attribution=attribution,
            )
        )
    return records


# ---------------------------------------------------------------------------
# 3. Wikimedia Incubator Living-Variant Wikis (CC-BY-SA-4.0)
# ---------------------------------------------------------------------------


def parse_wikimedia_incubator_json(json_path: Path) -> list[DatasetRecord]:
    """Parse Wikimedia Incubator living-variant Nahuatl articles (CC-BY-SA-4.0)."""
    if not json_path.exists():
        return []
    items = json.loads(json_path.read_text(encoding="utf-8"))
    attribution = (
        "Wikimedia Incubator contributors (https://incubator.wikimedia.org, CC-BY-SA-4.0)."
    )
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    for item in items:
        code = str(item.get("variant", "")).lower()
        variant = _VARIANT_CODE_MAP.get(code, NahuatlVariant.UNKNOWN)
        title = str(item.get("title", "")).strip()
        raw_text = str(item.get("text") or item.get("wikitext") or "")
        # Strip basic MediaWiki markup if raw wikitext was supplied
        if "wikitext" in item and not item.get("text"):
            raw_text = re.sub(
                r"\[\[(?:File|Image|Archivo|Ixiptli|Category|Categoría):[^\]]+\]\]",
                "",
                raw_text,
                flags=re.IGNORECASE,
            )
            raw_text = re.sub(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]", r"\1", raw_text)
            for _ in range(3):
                raw_text = re.sub(r"\{\{[^{}]*\}\}", "", raw_text)
            raw_text = re.sub(r"'{2,3}", "", raw_text)
            raw_text = re.sub(r"<[^>]+>", " ", raw_text)
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "page"

        for raw_para in re.split(r"\n+", raw_text):
            para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
            if para.startswith("==") or not _is_strict_nahuatl(
                para, min_words=6, min_nah_density=0.25
            ):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"wm_incubator_{code}_{slug}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.ENCYCLOPEDIC,
                    source=f"wikimedia_incubator_{code}",
                    license=SpdxLicense.CC_BY_SA_4_0,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 4. UNAM Tlalocan & Estudios de Cultura Náhuatl OJS PDF Collections
# ---------------------------------------------------------------------------

_VARIANT_TEXT_HINTS: tuple[tuple[tuple[str, ...], NahuatlVariant], ...] = (
    (
        ("xalitla", "petlacala", "olinalá", "iguala", "guerrero", "acatlán", "atliaca"),
        NahuatlVariant.NGU,
    ),
    (("zongolica", "zongólica", "rafael delgado", "orizaba", "tequila"), NahuatlVariant.NLV),
    (
        ("huasteca", "huauhtla", "huazalinguillo", "chicontepec", "ixhuatlán", "hidalgo"),
        NahuatlVariant.NHE,
    ),
    (("tlaxcalancingo", "cholula", "san miguel canoa"), NahuatlVariant.NCX),
    (("zacapoaxtla", "cuetzalan", "sierra de puebla"), NahuatlVariant.AZZ),
    (("tetelcingo",), NahuatlVariant.NHG),
    (("tepoztlán", "tepozteco", "cuentepec", "morelos"), NahuatlVariant.NHM),
    (("mecayapan", "pajapan", "tatahuicapan", "istmo"), NahuatlVariant.NHX),
    (("milpa alta", "santa ana tlacotenco", "tlaxcala", "malintzin"), NahuatlVariant.NHN),
    (("pómaro", "michoacán", "coire"), NahuatlVariant.NCL),
)


def _infer_variant_from_text(sample: str, default: NahuatlVariant) -> NahuatlVariant:
    low = sample.lower()
    for cues, var in _VARIANT_TEXT_HINTS:
        if any(c in low for c in cues):
            return var
    return default


def parse_unam_ojs_pdf_dir(
    pdf_dir: Path,
    *,
    source_prefix: str,
    attribution_prefix: str,
    default_variant: NahuatlVariant = NahuatlVariant.NCI,
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_NC_SA_4_0,
    domain: Domain = Domain.LITERARY,
    min_words: int = 8,
    min_nah_density: float = 0.30,
) -> list[DatasetRecord]:
    """Extract strictly verified Nahuatl paragraphs from a directory of UNAM OJS PDFs."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        res = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            continue
        full_text = res.stdout
        variant = _infer_variant_from_text(full_text[:4000], default_variant)
        stem = pdf_path.stem

        for raw_para in re.split(r"\n\s*\n", full_text):
            lines = [ln.strip() for ln in raw_para.splitlines() if ln.strip()]
            lines = [
                ln
                for ln in lines
                if not re.fullmatch(r"\d{1,4}", ln)
                and "http://" not in ln.lower()
                and "https://" not in ln.lower()
                and "issn" not in ln.lower()
                and "tlalocan" not in ln.lower()
                and "estudios de cultura náhuatl" not in ln.lower()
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
            if not _is_strict_nahuatl(
                para,
                min_words=min_words,
                min_nah_density=min_nah_density,
                max_es_ratio=0.10,
                max_en_ratio=0.10,
            ):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source_prefix}_{stem}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=domain,
                    source=f"{source_prefix}_{stem}",
                    license=license_spdx,
                    attribution=f"{attribution_prefix} ({stem}).",
                )
            )
    return records


# ---------------------------------------------------------------------------
# 5. Wave 10 Public-Domain Pre-1929 Colonial Prose & Bilingual Parallel OCR
# ---------------------------------------------------------------------------


def parse_colonial_prose_pd_ocr_traces(
    traces_jsonl: Path,
    *,
    source: str,
    attribution: str,
    tgt_lang: LanguageCode = LanguageCode.ES,
    variant: NahuatlVariant = NahuatlVariant.NCI,
    domain: Domain = Domain.HISTORICAL,
    license_spdx: SpdxLicense = SpdxLicense.PUBLIC_DOMAIN,
) -> list[DatasetRecord]:
    """Parse Public-Domain colonial prose & bilingual parallel OCR traces (apache2!).

    Extracts:
    - Markdown table bilingual rows (``| NAH | ES/FR |``) -> ``PARALLEL_GOLD`` / ``LEXICAL_MORPH``
    - Pure Classical Nahuatl prose paragraphs -> ``CPT_MONO``
    """
    if not traces_jsonl.exists():
        return []
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()

    for raw_line in traces_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        try:
            trace = OcrTraceRecord.model_validate_json(raw_line)
        except ValueError:
            continue
        text = trace.corrected_markdown or trace.raw_markdown or ""
        if not text.strip():
            continue

        # Pass 1: Markdown parallel table rows (two-column colonial prints!)
        for ln in text.splitlines():
            st = ln.strip()
            if not (st.startswith("|") and st.endswith("|")):
                continue
            cells = [
                normalize_text(re.sub(r"[*_`]", "", c).strip()) for c in st.strip("|").split("|")
            ]
            if len(cells) < 2 or all(set(c) <= set("-: ") for c in cells):
                continue
            c0, c1 = cells[0], cells[1]
            hdr_words = {
                "nahuatl",
                "náhuatl",
                "mexicano",
                "español",
                "espanol",
                "castellano",
                "français",
                "francais",
                "english",
                "latin",
            }
            if c0.lower() in hdr_words or c1.lower() in hdr_words:
                continue
            if len(c0) < 3 or len(c1) < 3 or has_ocr_garble(c0) or has_ocr_garble(c1):
                continue
            r0 = _nah_token_ratio(c0)
            r1 = _nah_token_ratio(c1)
            if max(r0, r1) < 0.22:
                continue
            if r0 >= r1:
                nah, oth = c0, c1
            else:
                nah, oth = c1, c0
            if (
                _stopword_ratio(nah, _ES_STOPWORDS) > 0.16
                or _stopword_ratio(nah, _FR_STOPWORDS) > 0.16
            ):
                continue
            key = (nah.lower(), oth.lower())
            if key in seen_par:
                continue
            seen_par.add(key)
            tier = (
                Tier.PARALLEL_GOLD
                if len(nah.split()) >= 4 and len(oth.split()) >= 4
                else Tier.LEXICAL_MORPH
            )
            records.append(
                DatasetRecord(
                    doc_group=f"{source}_p{trace.page_number // 10}",
                    tier=tier,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=tgt_lang,
                    src_text=nah,
                    tgt_text=oth,
                    variant=variant,
                    orthography=Orthography.TRADITIONAL,
                    domain=domain,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )

        # Pass 2: Pure Classical Nahuatl prose paragraphs
        for raw_para in re.split(r"\n\s*\n", text):
            if "|" in raw_para:
                continue
            para = normalize_text(_WS_RE.sub(" ", re.sub(r"[*_`#]", "", raw_para)).strip())
            if not _is_strict_nahuatl(para, min_words=8, min_nah_density=0.28):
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
                    orthography=Orthography.TRADITIONAL,
                    domain=domain,
                    source=source,
                    license=license_spdx,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 6. Alexis Wimmer Complete Dictionary & Marc Thouvenot sup-infor.com Archives
# ---------------------------------------------------------------------------

_WIMMER_CIRCUMFLEX_MAP = str.maketrans(
    {"â": "ā", "ê": "ē", "î": "ī", "ô": "ō", "Â": "Ā", "Ê": "Ē", "Î": "Ī", "Ô": "Ō"}
)
_WIMMER_CITATION_RE = re.compile(r"«\s*([^»]{4,360}?)\s*»\s*[,;:\s—–-]+\s*([^.\n]{4,360}\.?)")
_WIMMER_REF_TAIL_RE = re.compile(
    r"\s*(?:Launey|Sah\d|Olm\.|Car\.|Mol\.|Sim\.|SIS|Chimal|Anales|Cantares|Cf\.|\([A-Z][^)]{0,30}\)).*$"
)


def _rtf_bytes_to_text(data: bytes) -> str:
    """Convert RTF bytes to UTF-8 text via macOS ``textutil`` (with pure-Python fallback)."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".rtf") as tf:
        tf.write(data)
        tf.flush()
        res = subprocess.run(
            ["textutil", "-convert", "txt", "-stdout", tf.name],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            return res.stdout
    return data.decode("latin-1", errors="replace")


def parse_wimmer_rtf_zip(zip_path: Path) -> list[DatasetRecord]:
    """Parse Alexis Wimmer's complete 56-file RTF dictionary (``wimmer_total.zip``).

    Extracts:
    - ACK macron headword -> French glosses (``LEXICAL_MORPH``, ``nci <-> FR``)
    - ACK macron headword -> Spanish glosses (``Esp., ...``, ``nci <-> ES``)
    - Guillemet classical citations ``«NAHUATL», FRENCH_TRANSLATION`` (``PARALLEL_GOLD``)
    """
    if not zip_path.exists():
        return []
    attribution = (
        "Alexis Wimmer — Dictionnaire de la langue nahuatl classique "
        "(sup-infor.com / UNAM GDN; research only)."
    )
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str, str]] = set()
    seen_par: set[tuple[str, str]] = set()

    with zipfile.ZipFile(zip_path) as zf:
        rtfs = sorted(
            n for n in zf.namelist() if n.lower().endswith(".rtf") and "__MACOSX" not in n
        )
        for member in rtfs:
            txt = _rtf_bytes_to_text(zf.read(member))
            current_hw = ""
            bucket = Path(member).stem.lower().replace(" ", "_")[-12:]
            for raw_ln in txt.splitlines():
                ln = raw_ln.replace("\xa0", " ").strip()
                if not ln:
                    continue
                # Entry delimiter line like ".AACCAYOTL :" or ".AACHCUI:"
                if ln.startswith(".") and len(ln) <= 45 and ln.rstrip(" :").isupper():
                    current_hw = ""
                    continue
                # Headword line immediately after delimiter (e.g. "aaccâyôtl :")
                if not current_hw and not ln.startswith(
                    ("*~", "«", "Cf.", "Form", "Esp.", "Angl.", "Allem.")
                ):
                    hw_cand = re.split(r"\s*(?::|>|,)", ln, maxsplit=1)[0].strip(" .")
                    if 2 <= len(hw_cand) <= 35 and " " not in hw_cand:
                        current_hw = normalize_text(hw_cand.translate(_WIMMER_CIRCUMFLEX_MAP))
                        continue

                # 1. French gloss line starting with "*~"
                if current_hw and ln.startswith("*~"):
                    gloss = re.sub(
                        r"^\*~\s*(?:(?:v\.[ti]\.|s\.|adj\.|adv\.|interj\.|pr\.|conj\.|postp\.|part\.)[^,]*,\s*)?",
                        "",
                        ln,
                    )
                    gloss = _WIMMER_REF_TAIL_RE.sub("", gloss).strip(" .;,")
                    gloss = normalize_text(_WS_RE.sub(" ", gloss))
                    if (
                        len(gloss) >= 2
                        and gloss.lower()
                        not in {"toponyme", "anthroponyme", "ethnonyme", "s.", "v.t.", "v.i."}
                        and not has_ocr_garble(current_hw)
                        and not has_ocr_garble(gloss)
                    ):
                        key = (current_hw.lower(), gloss.lower(), "fr")
                        if key not in seen_lex:
                            seen_lex.add(key)
                            ortho = (
                                Orthography.ACK
                                if any(c in current_hw for c in "āēīōĀĒĪŌ")
                                else Orthography.TRADITIONAL
                            )
                            records.append(
                                DatasetRecord(
                                    doc_group=f"wimmer_lex_{bucket}",
                                    tier=Tier.LEXICAL_MORPH,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.FR,
                                    src_text=current_hw,
                                    tgt_text=gloss,
                                    variant=NahuatlVariant.NCI,
                                    orthography=ortho,
                                    domain=Domain.DICTIONARY,
                                    source="wimmer_classical_dictionary",
                                    license=SpdxLicense.UNKNOWN,
                                    attribution=attribution,
                                )
                            )
                    continue

                # 2. Spanish gloss line starting with "Esp.,"
                if current_hw and ln.startswith(("Esp.,", "Esp.:", "Esp.")):
                    es_gloss = re.sub(r"^Esp\.?,?\s*:?\s*", "", ln)
                    es_gloss = _WIMMER_REF_TAIL_RE.sub("", es_gloss).strip(" .;,")
                    es_gloss = normalize_text(_WS_RE.sub(" ", es_gloss))
                    if len(es_gloss) >= 2 and not has_ocr_garble(es_gloss):
                        key = (current_hw.lower(), es_gloss.lower(), "es")
                        if key not in seen_lex:
                            seen_lex.add(key)
                            ortho = (
                                Orthography.ACK
                                if any(c in current_hw for c in "āēīōĀĒĪŌ")
                                else Orthography.TRADITIONAL
                            )
                            records.append(
                                DatasetRecord(
                                    doc_group=f"wimmer_lex_{bucket}",
                                    tier=Tier.LEXICAL_MORPH,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=LanguageCode.ES,
                                    src_text=current_hw,
                                    tgt_text=es_gloss,
                                    variant=NahuatlVariant.NCI,
                                    orthography=ortho,
                                    domain=Domain.DICTIONARY,
                                    source="wimmer_classical_dictionary",
                                    license=SpdxLicense.UNKNOWN,
                                    attribution=attribution,
                                )
                            )
                    continue

                # 3. Classical parallel citations «NAHUATL», FRENCH_TRANSLATION
                for cm in _WIMMER_CITATION_RE.finditer(ln):
                    nah_raw = cm.group(1).translate(_WIMMER_CIRCUMFLEX_MAP)
                    fr_raw = _WIMMER_REF_TAIL_RE.sub("", cm.group(2))
                    nah = normalize_text(_WS_RE.sub(" ", nah_raw).strip(" .,;"))
                    fr = normalize_text(_WS_RE.sub(" ", fr_raw).strip(" .,;"))
                    if len(nah.split()) < 3 or len(fr.split()) < 3:
                        continue
                    if has_ocr_garble(nah) or has_ocr_garble(fr):
                        continue
                    if _nah_token_ratio(nah) < 0.25 or _stopword_ratio(nah, _FR_STOPWORDS) > 0.16:
                        continue
                    pkey = (nah.lower(), fr.lower())
                    if pkey in seen_par:
                        continue
                    seen_par.add(pkey)
                    ortho = (
                        Orthography.ACK
                        if any(c in nah for c in "āēīōĀĒĪŌ")
                        else Orthography.TRADITIONAL
                    )
                    records.append(
                        DatasetRecord(
                            doc_group=f"wimmer_cit_{bucket}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.FR,
                            src_text=nah,
                            tgt_text=fr,
                            variant=NahuatlVariant.NCI,
                            orthography=ortho,
                            domain=Domain.HISTORICAL,
                            source="wimmer_classical_citations",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
    return records


def parse_olmos_v_rtf_zip(zip_path: Path) -> list[DatasetRecord]:
    """Parse Marc Thouvenot's 5-line tabular Olmos 1547 Vocabulary RTF zip."""
    if not zip_path.exists():
        return []
    attribution = (
        "Fray Andrés de Olmos (1547) / Marc Thouvenot — Vocabulario náhuatl-español "
        "(sup-infor.com; research only)."
    )
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    with zipfile.ZipFile(zip_path) as zf:
        member = next((n for n in zf.namelist() if n.lower().endswith("olmos_v.rtf")), None)
        if not member:
            return []
        txt = _rtf_bytes_to_text(zf.read(member))

    lines = [ln.strip() for ln in txt.splitlines()]
    # 5-line records: headword, prefix, Spanish gloss, attested form, folio (e.g. 279r)
    folio_re = re.compile(r"^\d{1,3}[rv]$")
    i = 0
    while i + 4 < len(lines):
        if folio_re.match(lines[i + 4]):
            nah = normalize_text(lines[i])
            es = normalize_text(lines[i + 2])
            if (
                len(nah) >= 2
                and len(es) >= 2
                and not has_ocr_garble(nah)
                and not has_ocr_garble(es)
            ):
                key = (nah.lower(), es.lower())
                if key not in seen:
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"olmos_1547_v_{nah[0].lower() if nah[0].isalpha() else 'x'}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah,
                            tgt_text=es,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.DICTIONARY,
                            source="olmos_1547_vocabulario_thouvenot",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
            i += 5
        else:
            i += 1
    return records


def parse_thouvenot_htm_dir(htm_dir: Path) -> list[DatasetRecord]:
    """Extract strictly verified Classical Nahuatl prose from Thouvenot ``-txt.htm`` pages."""
    import html as html_lib

    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "Marc Thouvenot — CNRS/CELIA Compendio Digital de Textos Nahuas "
        "(sup-infor.com; research only)."
    )
    tag_re = re.compile(r"<[^>]+>")
    xe_re = re.compile(r'\bxe\s+"[^"]*"')

    for hp in sorted(htm_dir.glob("*-txt.htm")):
        raw_bytes = hp.read_bytes()
        try:
            raw = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw = raw_bytes.decode("cp1252", errors="replace")
        # Strip Word index markers like `xe "Calpan"`
        body = raw[raw.lower().find("<body") :] if "<body" in raw.lower() else raw
        body = re.sub(
            r"<(?:script|style)[^>]*>.*?</(?:script|style)>", " ", body, flags=re.S | re.I
        )
        # Split on block HTML tags
        chunks = re.split(r"</(?:p|div|tr|li|br|h[1-6])>", body, flags=re.I)
        stem = hp.stem
        for ch in chunks:
            txt = html_lib.unescape(tag_re.sub(" ", ch))
            txt = xe_re.sub("", txt)
            txt = normalize_text(_WS_RE.sub(" ", txt).strip())
            if not _is_strict_nahuatl(
                txt,
                min_words=8,
                min_nah_density=0.30,
                max_es_ratio=0.10,
                max_en_ratio=0.10,
            ):
                continue
            key = txt.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"thouvenot_{stem}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=txt,
                    tgt_text=None,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source=f"thouvenot_{stem}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 7. UNAM IIB Gran Diccionario Náhuatl (GDN) & TEMOA Paleographed Texts
# ---------------------------------------------------------------------------

_GDN_VARIANT_MAP: dict[str, NahuatlVariant] = {
    "Tzinacapan": NahuatlVariant.AZZ,
    "Mecayapan": NahuatlVariant.NHX,
}
_TEMOA_SPAN_RE = re.compile(r"<span>([^<]+)<span class=['\"]d['\"]></span></span>")
_TEMOA_REL_SLUGS = ("catecismo", "jesucristo", "testeriano")


def parse_unam_gdn_dir(gdn_dir: Path) -> list[DatasetRecord]:
    """Parse UNAM IIB *Gran Diccionario Náhuatl* JSONL files (20 dictionaries)."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    attribution = (
        "UNAM IIB / Marc Thouvenot — Gran Diccionario Náhuatl "
        "(https://gdn.iib.unam.mx; research only)."
    )
    for jp in sorted(gdn_dir.glob("*.jsonl")):
        for line in jp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            dname = str(obj.get("dict", "")).strip()
            variant = _GDN_VARIANT_MAP.get(dname, NahuatlVariant.NCI)
            paleo = normalize_text(str(obj.get("paleografia", "")).strip())
            norm = normalize_text(str(obj.get("grafiaNormalizada", "")).strip().rstrip("+ "))
            gloss = normalize_text(str(obj.get("traduccion", "")).strip())
            if not gloss or len(gloss) < 2 or has_ocr_garble(gloss):
                continue
            # Prefer original dialectal paleografia for living dialects, normalized for classical
            hw = paleo if (variant != NahuatlVariant.NCI and paleo) else (paleo or norm)
            if not hw or len(hw) < 2 or has_ocr_garble(hw):
                continue
            tgt_lang = (
                LanguageCode.FR if _stopword_ratio(gloss, _FR_STOPWORDS) > 0.25 else LanguageCode.ES
            )
            key = (variant.value, hw.lower(), gloss.lower())
            if key in seen:
                continue
            seen.add(key)
            dslug = re.sub(r"[^a-z0-9]+", "_", dname.lower()).strip("_") or "gdn"
            bucket = hw[0].lower() if hw[0].isalpha() else "x"
            records.append(
                DatasetRecord(
                    doc_group=f"unam_gdn_{dslug}_{bucket}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=tgt_lang,
                    src_text=hw,
                    tgt_text=gloss,
                    variant=variant,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.DICTIONARY,
                    source=f"unam_gdn_{dslug}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


def parse_unam_temoa_dir(temoa_dir: Path) -> list[DatasetRecord]:
    """Parse UNAM IIB *TEMOA* classical Nahuatl HTML works into clean paragraph chunks."""
    import html as html_lib

    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "UNAM IIB / Marc Thouvenot — TEMOA Compendio de Textos Nahuas "
        "(https://temoa.iib.unam.mx; research only)."
    )
    for hp in sorted(temoa_dir.glob("*.html")):
        slug = hp.stem
        if "traduccion" in slug.lower():
            continue
        raw = hp.read_text(encoding="utf-8", errors="replace")
        words = [html_lib.unescape(w).strip() for w in _TEMOA_SPAN_RE.findall(raw)]
        words = [w for w in words if w and not re.fullmatch(r"[¾=ø_]+", w)]
        if len(words) < 12:
            continue
        dom = (
            Domain.RELIGIOUS
            if any(k in slug.lower() for k in _TEMOA_REL_SLUGS)
            else Domain.HISTORICAL
        )
        # Group into ~80-word coherent chunks
        chunk_size = 80
        for idx in range(0, len(words), chunk_size):
            chunk_words = words[idx : idx + chunk_size]
            para = normalize_text(_WS_RE.sub(" ", " ".join(chunk_words)).strip())
            if not _is_strict_nahuatl(
                para,
                min_words=10,
                min_nah_density=0.28,
                max_es_ratio=0.12,
                max_en_ratio=0.12,
            ):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"unam_temoa_{slug}_{idx // 400}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=dom,
                    source=f"unam_temoa_{slug}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# Public aliases for downstream v1.7/v1.8 modules
is_strict_nahuatl = _is_strict_nahuatl
nah_token_ratio = _nah_token_ratio


def parse_trilingual_table_pd_ocr_traces(
    traces_jsonl: Path,
    *,
    source: str,
    attribution: str,
    domain: Domain = Domain.DICTIONARY,
    license_spdx: SpdxLicense = SpdxLicense.PUBLIC_DOMAIN,
) -> list[DatasetRecord]:
    """Parse 3-column trilingual ``| FR | ES | NAH |`` PD OCR traces (e.g., Arenas 1862).

    Emits both ``NAH -> ES`` and ``NAH -> FR`` lexical/parallel records.
    """
    if not traces_jsonl.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    hdr_words = {
        "nahuatl",
        "náhuatl",
        "mexicano",
        "mexicain",
        "español",
        "espanol",
        "castellano",
        "français",
        "francais",
    }

    for raw_line in traces_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        try:
            trace = OcrTraceRecord.model_validate_json(raw_line)
        except ValueError:
            continue
        text = trace.corrected_markdown or trace.raw_markdown or ""
        for ln in text.splitlines():
            st = ln.strip()
            if not (st.startswith("|") and st.endswith("|")):
                continue
            cells = [
                normalize_text(re.sub(r"[*_`]", "", c).strip()) for c in st.strip("|").split("|")
            ]
            if len(cells) < 3 or all(set(c) <= set("-: ") for c in cells):
                continue
            fr, es, nah = cells[0], cells[1], cells[2]
            if (
                not nah
                or len(nah) < 2
                or nah.lower() in hdr_words
                or has_ocr_garble(nah)
                or _stopword_ratio(nah, _ES_STOPWORDS) > 0.20
                or _stopword_ratio(nah, _FR_STOPWORDS) > 0.20
            ):
                continue
            for tgt, tlang in ((es, LanguageCode.ES), (fr, LanguageCode.FR)):
                if (
                    not tgt
                    or len(tgt) < 2
                    or tgt.lower() in hdr_words
                    or has_ocr_garble(tgt)
                    or tgt.lower() == nah.lower()
                ):
                    continue
                key = (nah.lower(), tgt.lower(), tlang.value)
                if key in seen:
                    continue
                seen.add(key)
                tier = (
                    Tier.PARALLEL_GOLD
                    if len(nah.split()) >= 4 and len(tgt.split()) >= 4
                    else Tier.LEXICAL_MORPH
                )
                records.append(
                    DatasetRecord(
                        doc_group=f"{source}_p{trace.page_number // 10}",
                        tier=tier,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=tlang,
                        src_text=nah,
                        tgt_text=tgt,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=domain,
                        source=source,
                        license=license_spdx,
                        attribution=attribution,
                    )
                )
    return records
