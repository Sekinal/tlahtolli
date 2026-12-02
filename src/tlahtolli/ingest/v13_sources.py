"""Ingestors for Tlahtolli v1.3 corpora across Apache-2.0, Share-Alike, and Research pools.

Covers:
- Apache-2.0 / Public-Domain / CC0 / CC-BY / MIT:
  - INALI Official Mexican Constitution (`nhw` <-> `es`, PD LFDA Art. 14 VIII)
  - Mozilla Common Voice 26.0 Orizaba Nahuatl (`nlv`, CC0-1.0)
  - Meta Omnilingual ASR Central Nahuatl (`nhn`, CC-BY-4.0)
  - ChiKhaPo PanLex Bilingual Dictionaries (`nci`/`nhe`/`azz`/`nhn` <-> `en`, MIT)
  - Lexibank ASJP v21 Nahuan Varieties (`CC-BY-4.0`)
  - MultiBLiMP Grammatical Sentences (`azz`/`nhi`, CC-BY-4.0)
  - GlobalNLI Huasteca Nahuatl (`nhe`, Apache-2.0)
  - GlotStoryBook Nahuan Stories (`CC-BY-4.0`)
- Open Share-Alike (`MPL-2.0` / `CC-BY-SA-4.0`):
  - Mozilla Pontoon (`en-nhe`, `en-nhi`, `en-azz`, MPL-2.0)
  - AmericasNLI (`nah`, CC-BY-SA-4.0)
  - Kaikki French Wiktionary (`fr` <-> `nci`, CC-BY-SA-4.0)
- Research-Only (`CC-BY-NC-*` / Unspecified academic):
  - Maunus/CONDIP Una Canger Copenhagen Nahuatl Dictionary & 16th-c. Texts (`nci` <-> `en`/`es`)
  - Lance Raleigh IDIEZ JSON Dictionary (`nhe` <-> `es`/`en`)
  - AmericasNLP 2025 ST2 Educational Materials (`nahuatl_omitlan`, `nhm`)
  - Lexibank `wheelerutoaztecan` Nahuan forms (`CC-BY-NC-4.0`)
  - Strictly positive-Nahuatl non-religious `FinePDFs` civic documents
"""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

import orjson
import polars as pl

from tlahtolli.ingest.civic import extract_mx_constitution_es_articles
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

_VARIANT_MAP: dict[str, NahuatlVariant] = {v.value: v for v in NahuatlVariant}
_VALID_NAHUAN_ISO = frozenset(_VARIANT_MAP.keys() - {"unknown"}) | {"nah"}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INALI_UI_NOISE_RE = re.compile(
    r"(?:^menu minus plus|^Xipejpeni yolmelaualistli|"
    r"^-\s*(?:KENIJKATSA|TLAMACHTIL|TLAIJTOLI|TAmatlajkuiloli)|"
    r"^El náhuatl de la Huasteca Potosina es una variante|"
    r"^Generating PDF|^Xitejtemo kampa|^Xiixkopina kampa|^Xitemaka sekinoj)",
    re.IGNORECASE,
)
_PONTOON_TAG_RE = re.compile(r"<[^>]+>|\{\s*\$?[a-zA-Z0-9_.\-]+\s*\}|%(?:\d+\$)?[sd]")
_NAH_POSITIVE_TOKEN_RE = re.compile(
    r"^(?:ihuan|iuan|uan|huan|tlen|ipan|pan|pampa|nochi|kuali|cuali|tlakatl|tlacatl|"
    r"maseual\w*|macehual\w*|tlahtol\w*|tlajtol\w*|altepetl|xochitl|tonatiuh|tepetl|"
    r"amo|ahmo|axkan|axan|keman|queman|inintzin|yehuatl|yajuanti|tojuanti|"
    r"ni[a-z]{4,}|ti[a-z]{4,}|[a-z]{3,}(?:tli|tl|tzin|mej|tin|kan|pan|tlan|ko|co))$",
    re.IGNORECASE,
)
_RELIGIOUS_FILTER_RE = re.compile(
    r"\b(?:jesucristo|jesús|jesus|dios|cristo|totecuiyo|jehová|jehova|biblia|"
    r"evangelio|watchtower|jw\.org)\b",
    re.IGNORECASE,
)


def _map_variant(code: str | None) -> NahuatlVariant:
    if not code:
        return NahuatlVariant.UNKNOWN
    low = code.strip().lower().split("_")[0].split("-")[0]
    return _VARIANT_MAP.get(low, NahuatlVariant.UNKNOWN)


def extract_inali_article_paragraphs(html_text: str) -> list[str]:
    """Extract clean Huasteca Potosina Nahuatl statutory paragraphs from an INALI article HTML."""
    body_idx = html_text.find("<body")
    body = html_text[body_idx:] if body_idx != -1 else html_text
    raw_ps = re.findall(r"<p[^>]*>(.*?)</p>", body, flags=re.DOTALL | re.IGNORECASE)
    paragraphs: list[str] = []
    started = False
    for raw_p in raw_ps:
        txt = html.unescape(_HTML_TAG_RE.sub(" ", raw_p))
        txt = normalize_text(re.sub(r"\s+", " ", txt)).strip()
        if len(txt) < 25:
            continue
        if "El náhuatl de la Huasteca Potosina es una variante" in txt:
            started = True
            continue
        if _INALI_UI_NOISE_RE.match(txt):
            continue
        if started or "tlaijtoli" in txt.lower() or "tlanauatili" in txt.lower():
            started = True
            paragraphs.append(txt)
    return paragraphs


def ingest_inali_constitucion_nhw_pd(
    inali_nhw_dir: Path,
    es_constitucion_pdf: Path,
) -> list[DatasetRecord]:
    """Align INALI Huasteca Potosina (`nhw`) Mexican Constitution articles 1..136 with Spanish."""
    es_articles = extract_mx_constitution_es_articles(es_constitucion_pdf)
    attribution = (
        "Constitución Política de los Estados Unidos Mexicanos — INALI official translation "
        "in Huasteca Potosina Nahuatl (nhw, Public Domain under LFDA Art. 14 VIII)."
    )
    records: list[DatasetRecord] = []
    for html_path in sorted(inali_nhw_dir.glob("art_*.html")):
        m = re.search(r"art_(\d+)", html_path.stem)
        if not m:
            continue
        art_num = int(m.group(1))
        nhw_paras = extract_inali_article_paragraphs(
            html_path.read_text(encoding="utf-8", errors="replace")
        )
        if not nhw_paras:
            continue
        nhw_full = "\n\n".join(nhw_paras)
        es_full = es_articles.get(art_num, "")
        if not es_full:
            continue
        # Align paragraph-by-paragraph when counts match closely, else emit article-level chunks
        es_paras = [p.strip() for p in re.split(r"\n{2,}", es_full) if len(p.strip()) >= 25]
        if len(nhw_paras) == len(es_paras) and len(nhw_paras) <= 25:
            pairs = list(zip(es_paras, nhw_paras, strict=True))
        else:
            pairs = [(es_full[:8_000], nhw_full[:8_000])]

        for es_txt, nhw_txt in pairs:
            if has_ocr_garble(es_txt) or has_ocr_garble(nhw_txt):
                continue
            records.append(
                DatasetRecord(
                    doc_group=f"inali_constitucion_nhw:art_{art_num:03d}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_txt,
                    tgt_text=nhw_txt,
                    variant=NahuatlVariant.NHW,
                    orthography=Orthography.SEP,
                    domain=Domain.CIVIC,
                    source="inali_constitucion_nhw_pd",
                    attribution=attribution,
                    license=SpdxLicense.PUBLIC_DOMAIN,
                )
            )
    return records


def ingest_common_voice_nlv_jsonl(jsonl_path: Path, *, group_size: int = 40) -> list[DatasetRecord]:
    """Ingest validated Mozilla Common Voice 26.0 Orizaba Nahuatl (`nlv`, CC0-1.0) transcripts."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "Mozilla Common Voice Scripted Speech 26.0 — Orizaba Nahuatl (nlv, CC0-1.0)."
    for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        row = orjson.loads(raw_line)
        sent = normalize_text(str(row.get("sentence") or "")).strip()
        if len(sent) < 6 or has_ocr_garble(sent):
            continue
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        client = str(row.get("client_id") or "")[:12] or f"blk_{len(records) // group_size:04d}"
        records.append(
            DatasetRecord(
                doc_group=f"common_voice26_nlv:{client}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=sent,
                variant=NahuatlVariant.NLV,
                orthography=Orthography.UNKNOWN,
                domain=Domain.CONVERSATIONAL,
                source="common_voice_26_nlv",
                attribution=attribution,
                license=SpdxLicense.CC0_1_0,
            )
        )
    return records


def ingest_omnilingual_asr_nhn_jsonl(
    jsonl_path: Path, *, group_size: int = 30
) -> list[DatasetRecord]:
    """Ingest Meta Omnilingual ASR Central Nahuatl (`nhn`, CC-BY-4.0) transcripts."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "Meta Omnilingual ASR Corpus — Central Nahuatl (nhn, CC-BY-4.0)."
    for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        row = orjson.loads(raw_line)
        sent = normalize_text(str(row.get("raw_text") or row.get("text") or "")).strip()
        if len(sent) < 6 or has_ocr_garble(sent):
            continue
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        spk = str(row.get("speaker_id") or "")[:16] or f"blk_{len(records) // group_size:03d}"
        records.append(
            DatasetRecord(
                doc_group=f"omnilingual_asr_nhn:{spk}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=sent,
                variant=NahuatlVariant.NHN,
                orthography=Orthography.UNKNOWN,
                domain=Domain.CONVERSATIONAL,
                source="meta_omnilingual_asr_nhn",
                attribution=attribution,
                license=SpdxLicense.CC_BY_4_0,
            )
        )
    return records


def ingest_chikhapo_mit_dir(chikhapo_dir: Path, *, group_size: int = 100) -> list[DatasetRecord]:
    """Ingest ChiKhaPo PanLex bilingual JSONL files (`nci`/`nhe`/`azz`/`nhn` <-> `en`, MIT)."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    attribution = "ChiKhaPo PanLex Bilingual Dictionary (ec5ug/chikhapo, MIT License)."
    for jf in sorted(chikhapo_dir.glob("*-eng.jsonl")):
        var_code = jf.stem.split("-")[0].lower()
        variant = _map_variant(var_code)
        for raw_line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            row = orjson.loads(raw_line)
            nah = normalize_text(str(row.get("source_word") or "")).strip()
            tgts = row.get("target_translations") or []
            if not nah or not isinstance(tgts, list) or has_ocr_garble(nah):
                continue
            gloss_list = [
                normalize_text(str(t)).strip()
                for t in tgts
                if str(t).strip() and not has_ocr_garble(str(t))
            ]
            if not gloss_list:
                continue
            en_gloss = "; ".join(dict.fromkeys(gloss_list))[:260]
            if len(nah) < 2 or len(en_gloss) < 2 or nah.lower() == en_gloss.lower():
                continue
            key = (var_code, en_gloss.lower(), nah.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"chikhapo_mit_{var_code}:blk_{len(records) // group_size:04d}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=en_gloss,
                    tgt_text=nah,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source="chikhapo_panlex_mit",
                    attribution=attribution,
                    license=SpdxLicense.MIT,
                )
            )
    return records


def ingest_multiblimp_cc_by(multiblimp_dir: Path, *, group_size: int = 40) -> list[DatasetRecord]:
    """Ingest grammatical Nahuatl sentences (`sen` only, never `wrong_sen`) from MultiBLiMP."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "MultiBLiMP 1.0 — Grammatical Nahuatl Minimal-Pair Sentences (CC-BY-4.0)."
    for tsv in sorted(multiblimp_dir.glob("*.tsv")):
        variant = _map_variant(tsv.stem)
        with tsv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sen = normalize_text(str(row.get("sen") or "")).strip()
                if len(sen) < 12 or has_ocr_garble(sen):
                    continue
                key = sen.lower()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"multiblimp_{tsv.stem}:blk_{len(records) // group_size:03d}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=sen,
                        variant=variant,
                        orthography=Orthography.UNKNOWN,
                        domain=Domain.EDUCATIONAL,
                        source="multiblimp_cc_by",
                        attribution=attribution,
                        license=SpdxLicense.CC_BY_4_0,
                    )
                )
    return records


def ingest_globalnli_apache2(globalnli_dir: Path, *, group_size: int = 40) -> list[DatasetRecord]:
    """Ingest unique Huasteca Nahuatl sentences from McGill-NLP GlobalNLI (`Apache-2.0`)."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "McGill-NLP GlobalNLI — Nahuatl NLI Corpus (Apache-2.0)."
    for csv_path in sorted(globalnli_dir.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                for col in ("premise", "hypothesis"):
                    txt = normalize_text(str(row.get(col) or "")).strip()
                    if len(txt) < 10 or has_ocr_garble(txt):
                        continue
                    key = txt.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"globalnli_nah:blk_{len(records) // group_size:03d}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            src_text=txt,
                            variant=NahuatlVariant.NHE,
                            orthography=Orthography.UNKNOWN,
                            domain=Domain.CONVERSATIONAL,
                            source="globalnli_nah_apache2",
                            attribution=attribution,
                            license=SpdxLicense.APACHE_2_0,
                        )
                    )
    return records


def ingest_lexibank_nahuan_cldf(
    cldf_dir: Path,
    *,
    source: str,
    attribution: str,
    license_spdx: SpdxLicense,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Ingest strictly Nahuan (`ISO 639-3` Nahuan codes only) lexical forms from a CLDF folder."""
    langs_path = cldf_dir / "languages.csv"
    params_path = cldf_dir / "parameters.csv"
    forms_path = cldf_dir / "forms.csv"
    if not (langs_path.exists() and params_path.exists() and forms_path.exists()):
        return []

    nah_langs: dict[str, tuple[NahuatlVariant, str]] = {}
    with langs_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            iso = (row.get("ISO639P3code") or "").strip().lower()
            name = (row.get("Name") or "").strip()
            if iso in _VALID_NAHUAN_ISO:
                nah_langs[str(row.get("ID") or "")] = (_map_variant(iso), name)
    if not nah_langs:
        return []

    params: dict[str, str] = {}
    with params_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = str(row.get("ID") or "")
            gloss = normalize_text(
                str(row.get("Name") or row.get("Concepticon_Gloss") or "")
            ).strip()
            if pid and gloss:
                params[pid] = gloss.lower()

    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    with forms_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            lid = str(row.get("Language_ID") or "")
            if lid not in nah_langs:
                continue
            variant, lang_name = nah_langs[lid]
            gloss = params.get(str(row.get("Parameter_ID") or ""), "")
            form = normalize_text(str(row.get("Form") or row.get("Value") or "")).strip()
            if len(form) < 2 or len(gloss) < 2 or has_ocr_garble(form):
                continue
            key = (variant.value, gloss, form.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"{source}:{variant.value}_{len(records) // group_size:03d}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=gloss,
                    tgt_text=form,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=f"variety={lang_name}" if lang_name else None,
                )
            )
    return records


def ingest_glotstorybook_cc_by(csv_path: Path) -> list[DatasetRecord]:
    """Ingest Nahuan parallel story blocks from `cis-lmu/GlotStoryBook` (`CC-BY-4.0`)."""
    en_by_key: dict[tuple[str, str], str] = {}
    es_by_key: dict[tuple[str, str], str] = {}
    nah_rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            iso = (row.get("ISO639-3") or "").strip().lower()
            pid = (row.get("Parallel ID") or "").strip()
            tnum = (row.get("Text Number") or "").strip()
            txt = normalize_text(re.sub(r"\s+", " ", str(row.get("Text") or ""))).strip()
            if not txt:
                continue
            if iso == "eng" and pid:
                en_by_key.setdefault((pid, tnum), txt)
            elif iso == "spa" and pid:
                es_by_key.setdefault((pid, tnum), txt)
            elif iso in _VALID_NAHUAN_ISO:
                nah_rows.append(row)

    records: list[DatasetRecord] = []
    attribution = "GlotStoryBook (cis-lmu/GlotStoryBook, CC-BY-4.0; Global-ASP stories)."
    for row in nah_rows:
        iso = (row.get("ISO639-3") or "").strip().lower()
        pid = (row.get("Parallel ID") or "").strip() or "story"
        tnum = (row.get("Text Number") or "").strip()
        nah_txt = normalize_text(re.sub(r"\s+", " ", str(row.get("Text") or ""))).strip()
        if len(nah_txt) < 10 or has_ocr_garble(nah_txt):
            continue
        variant = _map_variant(iso)
        es_ref = es_by_key.get((pid, tnum))
        en_ref = en_by_key.get((pid, tnum))
        if es_ref and not has_ocr_garble(es_ref):
            records.append(
                DatasetRecord(
                    doc_group=f"glotstorybook_{iso}:{pid}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_ref,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.LITERARY,
                    source="glotstorybook_cc_by",
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_4_0,
                )
            )
        if en_ref and not has_ocr_garble(en_ref):
            records.append(
                DatasetRecord(
                    doc_group=f"glotstorybook_{iso}:{pid}",
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=en_ref,
                    tgt_text=nah_txt,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.LITERARY,
                    source="glotstorybook_cc_by",
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_4_0,
                )
            )
        if not es_ref and not en_ref:
            records.append(
                DatasetRecord(
                    doc_group=f"glotstorybook_{iso}:{pid}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=nah_txt,
                    variant=variant,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.LITERARY,
                    source="glotstorybook_cc_by",
                    attribution=attribution,
                    license=SpdxLicense.CC_BY_4_0,
                )
            )
    return records


def ingest_pontoon_mpl2_dir(pontoon_dir: Path, *, group_size: int = 80) -> list[DatasetRecord]:
    """Ingest Mozilla Pontoon UI localization pairs (`en-nhe`, `en-nhi`, `en-azz`, MPL-2.0)."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    attribution = (
        "Mozilla Pontoon Localization Translations (ayymen/Pontoon-Translations, MPL-2.0)."
    )
    for tsv in sorted(pontoon_dir.glob("en-*.tsv")):
        code = tsv.stem.replace("en-", "").lower()
        variant = _map_variant(code)
        with tsv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                src = _PONTOON_TAG_RE.sub(" ", str(row.get("source_string") or ""))
                tgt = _PONTOON_TAG_RE.sub(" ", str(row.get("target_string") or ""))
                src = normalize_text(re.sub(r"\s+", " ", src)).strip()
                tgt = normalize_text(re.sub(r"\s+", " ", tgt)).strip()
                if len(src) < 4 or len(tgt) < 4 or src.lower() == tgt.lower():
                    continue
                if has_ocr_garble(src) or has_ocr_garble(tgt):
                    continue
                key = (code, src.lower(), tgt.lower())
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"mozilla_pontoon_{code}:blk_{len(records) // group_size:03d}",
                        tier=Tier.PARALLEL_SILVER,
                        src_lang=LanguageCode.EN,
                        tgt_lang=LanguageCode.NAH,
                        src_text=src,
                        tgt_text=tgt,
                        variant=variant,
                        orthography=Orthography.UNKNOWN,
                        domain=Domain.CONVERSATIONAL,
                        source=f"mozilla_pontoon_{code}",
                        attribution=attribution,
                        license=SpdxLicense.MPL_2_0,
                    )
                )
    return records


def ingest_americas_nli_cc_by_sa(anli_dir: Path, *, group_size: int = 40) -> list[DatasetRecord]:
    """Ingest unique human-translated Nahuatl sentences from AmericasNLI (`CC-BY-SA-4.0`)."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "AmericasNLI (Ebrahimi et al., NAACL 2022; CC-BY-SA-4.0)."
    for pq in sorted(anli_dir.glob("*.parquet")):
        df = pl.read_parquet(pq)
        for row in df.iter_rows(named=True):
            for col in ("premise", "hypothesis"):
                txt = normalize_text(str(row.get(col) or "")).strip()
                if len(txt) < 10 or has_ocr_garble(txt):
                    continue
                key = txt.lower()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"americas_nli_nah:blk_{len(records) // group_size:03d}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=txt,
                        variant=NahuatlVariant.NHE,
                        orthography=Orthography.UNKNOWN,
                        domain=Domain.CONVERSATIONAL,
                        source="americas_nli_cc_by_sa",
                        attribution=attribution,
                        license=SpdxLicense.CC_BY_SA_4_0,
                    )
                )
    return records


def ingest_kaikki_multilang_jsonl(
    jsonl_path: Path,
    *,
    gloss_lang: LanguageCode,
    variant: NahuatlVariant,
    source: str,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Parse a Kaikki Wiktionary JSONL extract into `gloss_lang -> NAH` `LEXICAL_MORPH` entries."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = f"Wiktionary via Kaikki.org ({source}, CC-BY-SA-4.0)."
    for raw_line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        obj: dict[str, Any] = orjson.loads(raw_line)
        word = normalize_text(str(obj.get("word") or "")).strip()
        if len(word) < 2 or has_ocr_garble(word):
            continue
        pos = str(obj.get("pos") or "").strip()
        glosses: list[str] = []
        for sense in obj.get("senses") or []:
            if not isinstance(sense, dict):
                continue
            for g in sense.get("glosses") or []:
                gs = normalize_text(str(g)).strip()
                if len(gs) >= 2 and not has_ocr_garble(gs):
                    glosses.append(gs)
        if not glosses:
            continue
        gloss_str = "; ".join(dict.fromkeys(glosses))[:300]
        if gloss_str.lower() == word.lower():
            continue
        key = (gloss_str.lower(), word.lower())
        if key in seen:
            continue
        seen.add(key)
        records.append(
            DatasetRecord(
                doc_group=f"{source}:blk_{len(records) // group_size:04d}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=gloss_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=gloss_str,
                tgt_text=word,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.DICTIONARY,
                source=source,
                attribution=attribution,
                license=SpdxLicense.CC_BY_SA_4_0,
                morph_gloss=f"pos={pos}" if pos else None,
            )
        )
    return records


def ingest_condip_json(condip_dir: Path, *, group_size: int = 80) -> list[DatasetRecord]:
    """Ingest Una Canger's Copenhagen Nahuatl Dictionary (`dictionary.json`) & `texts.json`."""
    records: list[DatasetRecord] = []
    attribution = (
        "Una Canger / Copenhagen Nahuatl Dictionary Project (Maunus/CONDIP; research only)."
    )
    dict_path = condip_dir / "dictionary.json"
    if dict_path.exists():
        data = json.loads(dict_path.read_text(encoding="utf-8", errors="replace"))
        for table_name, field_key in (("words", "wordFields"), ("roots", "rootFields")):
            fields: list[str] = data.get(field_key) or []
            rows: list[list[Any]] = data.get(table_name) or []
            idx_map = {name: i for i, name in enumerate(fields)}
            for r_idx, row in enumerate(rows):
                if len(row) < len(fields):
                    continue
                nah = normalize_text(
                    str(row[idx_map["ort"]] or row[idx_map["nor"]] or row[idx_map["tra"]] or "")
                ).strip(" -")
                tra = normalize_text(str(row[idx_map["tra"]] or "")).strip()
                eng = normalize_text(str(row[idx_map["eng"]] or "")).strip()
                spa = normalize_text(str(row[idx_map["spa"]] or "")).strip()
                if len(nah) < 2 or has_ocr_garble(nah):
                    continue
                morph_parts = [f"type={table_name[:-1]}"]
                if tra and tra != nah:
                    morph_parts.append(f"phon={tra}")
                if "gra" in idx_map and row[idx_map["gra"]]:
                    morph_parts.append(f"pos={row[idx_map['gra']]}")
                morph_gloss = " | ".join(morph_parts)
                doc_group = f"condip_{table_name}:blk_{r_idx // group_size:04d}"
                for lang, gloss in ((LanguageCode.ES, spa), (LanguageCode.EN, eng)):
                    if (
                        len(gloss) >= 2
                        and not has_ocr_garble(gloss)
                        and gloss.lower() != nah.lower()
                    ):
                        records.append(
                            DatasetRecord(
                                doc_group=doc_group,
                                tier=Tier.LEXICAL_MORPH,
                                src_lang=lang,
                                tgt_lang=LanguageCode.NAH,
                                src_text=gloss[:320],
                                tgt_text=nah,
                                variant=NahuatlVariant.NCI,
                                orthography=Orthography.ACK,
                                domain=Domain.DICTIONARY,
                                source="condip_canger_nci",
                                attribution=attribution,
                                license=SpdxLicense.UNKNOWN,
                                morph_gloss=morph_gloss,
                            )
                        )

    texts_path = condip_dir / "texts.json"
    if texts_path.exists():
        tdata = json.loads(texts_path.read_text(encoding="utf-8", errors="replace"))
        sfields: list[str] = tdata.get("sentenceFields") or []
        srows: list[list[Any]] = tdata.get("sentences") or []
        smap = {name: i for i, name in enumerate(sfields)}
        for row in srows:
            if len(row) < len(sfields):
                continue
            bid = row[smap["bid"]]
            pal = normalize_text(str(row[smap["pal"]] or "")).strip()
            tra = normalize_text(str(row[smap["tra"]] or "")).strip()
            eng = normalize_text(str(row[smap["eng"]] or "")).strip()
            nah = pal or tra
            if not nah or nah.startswith("$") or len(nah) < 10 or has_ocr_garble(nah):
                continue
            if eng and not eng.startswith("$") and len(eng) >= 10 and not has_ocr_garble(eng):
                records.append(
                    DatasetRecord(
                        doc_group=f"condip_texts:src_{bid}",
                        tier=Tier.PARALLEL_SILVER,
                        src_lang=LanguageCode.EN,
                        tgt_lang=LanguageCode.NAH,
                        src_text=eng,
                        tgt_text=nah,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source="condip_canger_nci",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                        morph_gloss=f"phon={tra}" if tra and tra != nah else None,
                    )
                )
            else:
                records.append(
                    DatasetRecord(
                        doc_group=f"condip_texts:src_{bid}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=nah,
                        variant=NahuatlVariant.NCI,
                        orthography=Orthography.TRADITIONAL,
                        domain=Domain.HISTORICAL,
                        source="condip_canger_nci",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                    )
                )
    return records


def ingest_lanceraleigh_idiez_html(
    html_path: Path, *, group_size: int = 100
) -> list[DatasetRecord]:
    """Ingest clean structured `const DICTIONARY = [...]` entries from IDIEZ HTML dump (`nhe`)."""
    raw = html_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"const DICTIONARY = (\[.*?\]);", raw, flags=re.DOTALL)
    if not m:
        return []
    entries: list[dict[str, Any]] = json.loads(m.group(1))
    records: list[DatasetRecord] = []
    attribution = (
        "IDIEZ Huasteca Nahuatl Dictionary (structured JSON via lanceraleigh/nahuatl_dictionary; "
        "research only)."
    )
    for idx, item in enumerate(entries):
        nah = normalize_text(str(item.get("nahuatl") or "")).strip()
        es = normalize_text(str(item.get("spanish") or "")).strip()
        en = normalize_text(str(item.get("english") or "")).strip()
        if len(nah) < 2 or has_ocr_garble(nah):
            continue
        morph_parts: list[str] = []
        if item.get("part_of_speech"):
            morph_parts.append(f"pos={item['part_of_speech']}")
        if item.get("class"):
            morph_parts.append(f"class={item['class']}")
        if item.get("argument_marker"):
            morph_parts.append(f"arg={item['argument_marker']}")
        morph_gloss = " | ".join(morph_parts) if morph_parts else None
        doc_group = f"idiez_json_nhe:blk_{idx // group_size:04d}"
        for lang, gloss in ((LanguageCode.ES, es), (LanguageCode.EN, en)):
            if len(gloss) >= 2 and not has_ocr_garble(gloss) and gloss.lower() != nah.lower():
                records.append(
                    DatasetRecord(
                        doc_group=doc_group,
                        tier=Tier.LEXICAL_MORPH,
                        src_lang=lang,
                        tgt_lang=LanguageCode.NAH,
                        src_text=gloss[:320],
                        tgt_text=nah,
                        variant=NahuatlVariant.NHE,
                        orthography=Orthography.ACK,
                        domain=Domain.DICTIONARY,
                        source="idiez_structured_json_nhe",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                        morph_gloss=morph_gloss,
                    )
                )
    return records


def ingest_americasnlp2025_omitlan_dir(
    st2_dir: Path, *, group_size: int = 50
) -> list[DatasetRecord]:
    """Ingest Omitlán Nahuatl (`nhm`) inflection sentences from AmericasNLP 2025 ST2."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "AmericasNLP 2025 Shared Task 2 — Educational Materials (nahuatl_omitlan; research only)."
    )
    for tsv in sorted(st2_dir.glob("omitlan_*.tsv")):
        with tsv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                change = str(row.get("Change") or "").strip()
                for col, tag in (("Source", "src"), ("Target", change or "tgt")):
                    txt = normalize_text(str(row.get(col) or "")).strip()
                    if len(txt) < 6 or has_ocr_garble(txt):
                        continue
                    key = txt.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    blk = len(records) // group_size
                    records.append(
                        DatasetRecord(
                            doc_group=f"americasnlp2025_omitlan:blk_{blk:03d}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            src_text=txt,
                            variant=NahuatlVariant.NHM,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.EDUCATIONAL,
                            source="americasnlp2025_st2_omitlan",
                            attribution=attribution,
                            license=SpdxLicense.UNKNOWN,
                            morph_gloss=f"st2_change={tag}" if col == "Target" and change else None,
                        )
                    )
    return records


def ingest_strict_positive_nah_finepdfs(finepdfs_dir: Path) -> list[DatasetRecord]:
    """Extract strictly verified non-religious Mexican civic/legal Nahuatl PDFs from FinePDFs."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "HuggingFaceFW/finepdfs — strictly filtered non-religious Nahuatl civic/legal PDFs "
        "(research only)."
    )
    for pq in sorted(finepdfs_dir.rglob("*.parquet")):
        variant = _map_variant(pq.parent.name)
        df = pl.read_parquet(pq)
        for row in df.iter_rows(named=True):
            txt = str(row.get("text") or "")
            url = str(row.get("url") or "")
            if "jw.org" in url.lower() or "bible" in url.lower():
                continue
            if len(_RELIGIOUS_FILTER_RE.findall(txt)) >= 3:
                continue
            toks = re.findall(r"[a-zA-Záéíóúñāēīō]+", txt.lower())
            if len(toks) < 35:
                continue
            nah_hits = sum(1 for t in toks if _NAH_POSITIVE_TOKEN_RE.fullmatch(t))
            if nah_hits / len(toks) < 0.25:
                continue
            doc_id = re.sub(r"[^a-z0-9]+", "_", str(row.get("id") or url).lower())[:36] or "doc"
            for raw_para in re.split(r"\n{2,}", txt):
                para = normalize_text(re.sub(r"\s+", " ", raw_para)).strip()
                if len(para) < 60 or len(para) > 3_500 or has_ocr_garble(para):
                    continue
                ptoks = re.findall(r"[a-zA-Záéíóúñāēīō]+", para.lower())
                if len(ptoks) < 10:
                    continue
                if sum(1 for t in ptoks if _NAH_POSITIVE_TOKEN_RE.fullmatch(t)) / len(ptoks) < 0.22:
                    continue
                low = para.lower()
                if low in seen:
                    continue
                seen.add(low)
                records.append(
                    DatasetRecord(
                        doc_group=f"finepdfs_nah:{variant.value}_{doc_id}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        src_text=para,
                        variant=variant,
                        orthography=Orthography.UNKNOWN,
                        domain=Domain.CIVIC,
                        source="finepdfs_strict_nah",
                        attribution=attribution,
                        license=SpdxLicense.UNKNOWN,
                    )
                )
    return records
