"""Deterministic parsers for Tlahtolli v1.7 Wave-2 digital, open-science, and speech-text corpora.

Covers:
1. Zenodo 7213020 — Complete 12-book *Florentine Codex* Nahuatl (``CC-BY-4.0`` -> apache2!).
2. Zenodo 23245041 — Intercontinental Dictionary Series v4.4 ``azz`` (``CC-BY-4.0`` -> apache2!).
3. Latest ``nah.wikipedia.org`` XML dump (``CC-BY-SA-4.0`` -> open_share_alike).
4. Mozilla Data Collective — Daily Expressions in Highland Puebla Nahuatl (``CC-BY-SA-4.0``).
5. Mozilla Data Collective — Lost In Transcription Nahuatl dev TSV (``CC-BY-SA-4.0``).
6. Mozilla Data Collective — Jonathan Amith 2026 Tequila-Zongolica (``nlv``) & Zacatlán-Tepetzintla
   (``nhi``) Transcriber ``.trs`` oral-history dialogues (``CC-BY-ND-4.0`` -> research_all).
7. Lguyogiro/nahuatl-tetelahtzincocah CoNLL parallel narratives (``nhi <-> ES`` -> research_all).
8. AmericasNLP 2025 ``extra.tsv`` (2,493 Constitution/OPUS/UDHR pairs) and ST2 Omitlán
   ``train.tsv`` (strictly excluding dev/test holdouts -> research_all).
9. ``nawatl.com`` literary parallel pairs CSV (``NAH <-> ES`` -> research_all).
10. INPI DILI WordPress posts JSON & CulturaX non-religious Nahuatl parquets (-> research_all).
"""

from __future__ import annotations

import bz2
import csv
import html as html_lib
import io
import json
import re
import tarfile
import xml.etree.ElementTree as ET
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
from tlahtolli.ingest.v17_sources import (
    is_strict_nahuatl as _is_strict_nahuatl,
)
from tlahtolli.ingest.v17_sources import (
    nah_token_ratio as _nah_token_ratio,
)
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


def _strip_wikitext(raw: str) -> str:
    txt = re.sub(r"<!--.*?-->", " ", raw, flags=re.S)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    for _ in range(3):
        txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    txt = re.sub(
        r"\[\[(?:File|Image|Archivo|Ixiptli|Category|Tlahtoltlalilli):[^\]]+\]\]",
        " ",
        txt,
        flags=re.I,
    )
    txt = re.sub(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", txt)
    txt = re.sub(r"'{2,5}", "", txt)
    txt = re.sub(r"^=+.*?=+$", "", txt, flags=re.M)
    return txt


_WS_RE = re.compile(r"\s+")
_FOLIO_RE = re.compile(r"^\s*(?:fo\.|fol\.|f\.)\s*\d+[rv]?\s*$", re.I)
_FOOTNOTE_NUM_RE = re.compile(r"\(\d{1,3}\)")
_TRS_MARKUP_RE = re.compile(r"\*{1,2}")
_VARIANT_LOOKUP: dict[str, NahuatlVariant] = {v.value: v for v in NahuatlVariant}


# ---------------------------------------------------------------------------
# 1. Zenodo 7213020 — Complete 12-Book Florentine Codex (CC-BY-4.0 -> apache2!)
# ---------------------------------------------------------------------------


def parse_zenodo_florentine_ccby_dir(floco_dir: Path) -> list[DatasetRecord]:
    """Parse Zenodo 7213020 *Transcript of the Florentine Codex (Nahuatl)* (CC-BY-4.0)."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "Bernardino de Sahagún (1577) / Ed. Valery A. Berthoud F. — "
        "Transcript of the Florentine Codex (Nahuatl), Zenodo 7213020 (CC-BY-4.0)."
    )
    for txt_path in sorted(floco_dir.glob("Book*.txt")):
        raw = txt_path.read_text(encoding="utf-8", errors="replace")
        book_slug = re.sub(r"[^a-z0-9]+", "_", txt_path.stem.lower()).strip("_")
        # Split on blank lines into natural codex paragraphs
        for idx, raw_block in enumerate(re.split(r"\r?\n\s*\r?\n", raw)):
            lines = [
                ln.strip()
                for ln in raw_block.splitlines()
                if ln.strip() and not _FOLIO_RE.match(ln)
            ]
            if not lines:
                continue
            joined = " ".join(lines)
            joined = _FOOTNOTE_NUM_RE.sub("", joined)
            para = normalize_text(_WS_RE.sub(" ", joined).strip())
            if len(para.split()) < 6 or has_ocr_garble(para):
                continue
            # Filter pure Spanish headings if any appear
            if (
                _stopword_ratio(para, _ES_STOPWORDS) > 0.25
                or _stopword_ratio(para, _EN_STOPWORDS) > 0.25
            ):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"zenodo_florentine_{book_slug}_{idx // 25}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=NahuatlVariant.NCI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.HISTORICAL,
                    source=f"zenodo_7213020_florentine_{book_slug}",
                    license=SpdxLicense.CC_BY_4_0,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 2. Zenodo 23245041 — Intercontinental Dictionary Series v4.4 CLDF (CC-BY-4.0)
# ---------------------------------------------------------------------------


def parse_zenodo_ids_cldf_zip(zip_path: Path) -> list[DatasetRecord]:
    """Extract Sierra de Zacapoaxtla Nahuatl (``azz``) concepts from IDS v4.4 CLDF (CC-BY-4.0)."""
    if not zip_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Key & Comrie — Intercontinental Dictionary Series v4.4 CLDF, Zenodo 23245041 (CC-BY-4.0)."
    )
    with zipfile.ZipFile(zip_path) as zf:
        lang_mem = next((n for n in zf.namelist() if n.endswith("cldf/languages.csv")), None)
        param_mem = next((n for n in zf.namelist() if n.endswith("cldf/parameters.csv")), None)
        form_mem = next((n for n in zf.namelist() if n.endswith("cldf/forms.csv")), None)
        if not (lang_mem and param_mem and form_mem):
            return []

        nah_lang_ids: dict[str, NahuatlVariant] = {}
        for row in csv.DictReader(io.StringIO(zf.read(lang_mem).decode("utf-8", errors="replace"))):
            iso = (row.get("ISO639P3code") or "").strip().lower()
            if iso in _VARIANT_LOOKUP and iso not in ("unknown", "nah"):
                nah_lang_ids[row["ID"]] = _VARIANT_LOOKUP[iso]
            elif "nahuatl" in (row.get("Name") or "").lower():
                nah_lang_ids[row["ID"]] = _VARIANT_LOOKUP.get(iso, NahuatlVariant.AZZ)

        params: dict[str, str] = {}
        for row in csv.DictReader(
            io.StringIO(zf.read(param_mem).decode("utf-8", errors="replace"))
        ):
            params[row["ID"]] = (row.get("Name") or "").strip()

        for row in csv.DictReader(io.StringIO(zf.read(form_mem).decode("utf-8", errors="replace"))):
            lid = row.get("Language_ID") or ""
            if lid not in nah_lang_ids:
                continue
            form = normalize_text((row.get("Form") or row.get("Value") or "").strip())
            gloss = normalize_text(params.get(row.get("Parameter_ID") or "", ""))
            if len(form) < 2 or len(gloss) < 2 or has_ocr_garble(form) or has_ocr_garble(gloss):
                continue
            key = (form.lower(), gloss.lower())
            if key in seen:
                continue
            seen.add(key)
            var = nah_lang_ids[lid]
            records.append(
                DatasetRecord(
                    doc_group=f"zenodo_ids_v44_{var.value}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.EN,
                    src_text=form,
                    tgt_text=gloss,
                    variant=var,
                    orthography=Orthography.UNKNOWN,
                    domain=Domain.DICTIONARY,
                    source="zenodo_23245041_ids_v44_cldf",
                    license=SpdxLicense.CC_BY_4_0,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 3. Latest nah.wikipedia.org XML Dump (CC-BY-SA-4.0 -> open_share_alike)
# ---------------------------------------------------------------------------


def parse_nahwiki_xml_bz2(bz2_path: Path) -> list[DatasetRecord]:
    """Parse ``nahwiki-latest-pages-articles.xml.bz2`` into clean encyclopedic paragraphs."""
    if not bz2_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "Wikipedia contributors — Huiquipedia (nah.wikipedia.org, CC-BY-SA-4.0)."

    with bz2.open(bz2_path, "rt", encoding="utf-8", errors="replace") as fh:
        xml_txt = fh.read()

    page_re = re.compile(r"<page>(.*?)</page>", re.S)
    title_re = re.compile(r"<title>(.*?)</title>", re.S)
    text_re = re.compile(r"<text[^>]*>(.*?)</text>", re.S)

    for m in page_re.finditer(xml_txt):
        page = m.group(1)
        if "<ns>0</ns>" not in page:
            continue
        tm = text_re.search(page)
        if not tm:
            continue
        raw = html_lib.unescape(tm.group(1))
        if raw.lstrip().lower().startswith(("#redirect", "#tlacuepaliztli")):
            continue
        tmatch = title_re.search(page)
        title = html_lib.unescape(tmatch.group(1)) if tmatch else "article"
        cleaned = _strip_wikitext(raw)
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "art"
        for raw_para in re.split(r"\n+", cleaned):
            para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
            if not _is_strict_nahuatl(para, min_words=8, min_nah_density=0.28):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"nahwiki_2026_{slug}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=NahuatlVariant.UNKNOWN,
                    orthography=Orthography.MIXED,
                    domain=Domain.ENCYCLOPEDIC,
                    source="nahwiki_20261201_dump",
                    license=SpdxLicense.CC_BY_SA_4_0,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 4 & 5. Mozilla Data Collective Open CC-BY-SA-4.0 Datasets (azz / nhi / nhw)
# ---------------------------------------------------------------------------


def parse_mdc_daily_expressions_tar(tar_path: Path) -> list[DatasetRecord]:
    """Parse MDC *Daily Expressions in Highland Puebla Nahuatl* (CC-BY-SA-4.0)."""
    if not tar_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen_par: set[tuple[str, str]] = set()
    seen_mono: set[str] = set()
    attribution = (
        "Mozilla Data Collective — Daily Expressions in Highland Puebla Nahuatl "
        "(azz, CC-BY-SA-4.0)."
    )
    with tarfile.open(tar_path) as tf:
        tsv_mem = next((m for m in tf.getmembers() if m.isfile() and m.name.endswith(".tsv")), None)
        if not tsv_mem:
            return []
        fobj = tf.extractfile(tsv_mem)
        if fobj is None:
            return []
        reader = csv.DictReader(
            io.StringIO(fobj.read().decode("utf-8", errors="replace")), delimiter="\t"
        )
        for idx, row in enumerate(reader):
            nah = normalize_text(_WS_RE.sub(" ", (row.get("azz") or "").strip()))
            spa = normalize_text(_WS_RE.sub(" ", (row.get("spa") or "").strip()))
            if len(nah) < 3 or has_ocr_garble(nah):
                continue
            if spa and len(spa) >= 3 and not has_ocr_garble(spa):
                pkey = (nah.lower(), spa.lower())
                if pkey in seen_par:
                    continue
                seen_par.add(pkey)
                tier = (
                    Tier.PARALLEL_GOLD
                    if len(nah.split()) >= 3 and len(spa.split()) >= 3
                    else Tier.LEXICAL_MORPH
                )
                records.append(
                    DatasetRecord(
                        doc_group=f"mdc_daily_expr_azz_{idx // 50}",
                        tier=tier,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=LanguageCode.ES,
                        src_text=nah,
                        tgt_text=spa,
                        variant=NahuatlVariant.AZZ,
                        orthography=Orthography.SEP,
                        domain=Domain.CONVERSATIONAL,
                        source="mdc_daily_expressions_hpn_azz",
                        license=SpdxLicense.CC_BY_SA_4_0,
                        attribution=attribution,
                    )
                )
            elif len(nah.split()) >= 4:
                mkey = nah.lower()
                if mkey in seen_mono:
                    continue
                seen_mono.add(mkey)
                records.append(
                    DatasetRecord(
                        doc_group=f"mdc_daily_expr_azz_mono_{idx // 50}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=nah,
                        tgt_text=None,
                        variant=NahuatlVariant.AZZ,
                        orthography=Orthography.SEP,
                        domain=Domain.CONVERSATIONAL,
                        source="mdc_daily_expressions_hpn_azz",
                        license=SpdxLicense.CC_BY_SA_4_0,
                        attribution=attribution,
                    )
                )
    return records


def parse_mdc_lost_in_transcription_tar(tar_path: Path) -> list[DatasetRecord]:
    """Parse MDC *Lost In Transcription* dev TSV (``azz``/``nhi``/``nhw``, CC-BY-SA-4.0)."""
    if not tar_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "Mozilla Data Collective — Lost In Transcription Competition Nahuatl Dev Data "
        "(CC-BY-SA-4.0)."
    )
    with tarfile.open(tar_path) as tf:
        tsv_mem = next((m for m in tf.getmembers() if m.isfile() and m.name.endswith(".tsv")), None)
        if not tsv_mem:
            return []
        fobj = tf.extractfile(tsv_mem)
        if fobj is None:
            return []
        reader = csv.DictReader(
            io.StringIO(fobj.read().decode("utf-8", errors="replace")), delimiter="\t"
        )
        for row in reader:
            lang = (row.get("language") or "").strip().lower()
            if lang not in _VARIANT_LOOKUP or lang in ("unknown", "nah"):
                continue
            txt = normalize_text(_WS_RE.sub(" ", (row.get("transcript") or "").strip()))
            if len(txt.split()) < 4 or has_ocr_garble(txt):
                continue
            if _stopword_ratio(txt, _ES_STOPWORDS) > 0.35:
                continue
            key = txt.lower()
            if key in seen:
                continue
            seen.add(key)
            convo = (row.get("convo_id") or "0").strip()
            records.append(
                DatasetRecord(
                    doc_group=f"mdc_lit_{lang}_c{convo}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=txt,
                    tgt_text=None,
                    variant=_VARIANT_LOOKUP[lang],
                    orthography=Orthography.MIXED,
                    domain=Domain.CONVERSATIONAL,
                    source=f"mdc_lost_in_transcription_{lang}",
                    license=SpdxLicense.CC_BY_SA_4_0,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 6. Mozilla Data Collective — Jonathan Amith 2026 .trs Oral Dialogues (CC-BY-ND-4.0)
# ---------------------------------------------------------------------------


def parse_mdc_amith_trs_tar(
    tar_path: Path,
    *,
    variant: NahuatlVariant,
    source: str,
    attribution: str,
) -> list[DatasetRecord]:
    """Parse Jonathan Amith Transcriber ``.trs`` XML tarballs (``nlv`` / ``nhi``, CC-BY-ND-4.0)."""
    if not tar_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()

    with tarfile.open(tar_path) as tf:
        trs_members = sorted(
            (m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".trs")),
            key=lambda m: m.name,
        )
        for mem in trs_members:
            fobj = tf.extractfile(mem)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            # Transcriber files declare ISO-8859-1; decode cleanly to UTF-8
            enc = "iso-8859-1" if b"ISO-8859-1" in raw_bytes[:200] else "utf-8"
            raw_xml = raw_bytes.decode(enc, errors="replace")
            # Strip DOCTYPE so stdlib ET parses without DTD resolution
            raw_xml = re.sub(r"<!DOCTYPE[^>]*>", "", raw_xml, count=1)
            raw_xml = re.sub(r'encoding=["\'][^"\']+["\']', 'encoding="utf-8"', raw_xml, count=1)
            try:
                root = ET.fromstring(raw_xml.encode("utf-8"))
            except ET.ParseError:
                continue

            stem = re.sub(r"[^a-z0-9]+", "_", Path(mem.name).stem.lower()).strip("_")[:48]
            # Collect clean utterances per Turn and bundle short adjacent turns into ~60w chunks
            utts: list[str] = []
            for turn in root.iter("Turn"):
                parts = [t.strip() for t in turn.itertext() if t and t.strip()]
                if not parts:
                    continue
                utt = _TRS_MARKUP_RE.sub("", " ".join(parts))
                utt = normalize_text(_WS_RE.sub(" ", utt).strip())
                if len(utt.split()) >= 2 and not has_ocr_garble(utt):
                    utts.append(utt)

            buf: list[str] = []
            buf_w = 0
            chunk_idx = 0
            for utt in utts:
                buf.append(utt)
                buf_w += len(utt.split())
                if buf_w >= 55:
                    para = " ".join(buf)
                    buf = []
                    buf_w = 0
                    if _stopword_ratio(para, _ES_STOPWORDS) > 0.35:
                        continue
                    key = para.lower()
                    if key not in seen:
                        seen.add(key)
                        records.append(
                            DatasetRecord(
                                doc_group=f"{source}_{stem}_{chunk_idx // 5}",
                                tier=Tier.CPT_MONO,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=None,
                                src_text=para,
                                tgt_text=None,
                                variant=variant,
                                orthography=Orthography.ACK,
                                domain=Domain.CONVERSATIONAL,
                                source=source,
                                license=SpdxLicense.CC_BY_ND_4_0,
                                attribution=attribution,
                            )
                        )
                        chunk_idx += 1
            if buf and buf_w >= 8:
                para = " ".join(buf)
                key = para.lower()
                if key not in seen and _stopword_ratio(para, _ES_STOPWORDS) <= 0.35:
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"{source}_{stem}_{chunk_idx // 5}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=para,
                            tgt_text=None,
                            variant=variant,
                            orthography=Orthography.ACK,
                            domain=Domain.CONVERSATIONAL,
                            source=source,
                            license=SpdxLicense.CC_BY_ND_4_0,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 7. Lguyogiro/nahuatl-tetelahtzincocah CoNLL Parallel Narratives (nhi <-> ES)
# ---------------------------------------------------------------------------


def parse_tetela_conll_dir(conll_dir: Path) -> list[DatasetRecord]:
    """Parse Tetela/Zacatlán ``nhi`` CoNLL files with ``# text`` and ``# text[spa]``."""
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Lguyogiro/nahuatl-tetelahtzincocah — Ihquin tlahtouah in Tetelahtzincocah "
        "(nhi <-> ES oral narratives; research only)."
    )
    for cp in sorted(conll_dir.glob("*.conll")):
        stem = re.sub(r"[^a-z0-9]+", "_", cp.stem.lower()).strip("_")[:44]
        cur_nah = ""
        cur_spa = ""
        nhi_toks = 0
        tot_toks = 0

        def flush(doc_stem: str = stem) -> None:
            nonlocal cur_nah, cur_spa, nhi_toks, tot_toks
            nah = normalize_text(_WS_RE.sub(" ", cur_nah).strip())
            spa = normalize_text(_WS_RE.sub(" ", cur_spa).strip())
            if (
                len(nah.split()) >= 3
                and len(spa.split()) >= 3
                and not has_ocr_garble(nah)
                and not has_ocr_garble(spa)
                and (tot_toks == 0 or (nhi_toks / tot_toks) >= 0.45)
            ):
                key = (nah.lower(), spa.lower())
                if key not in seen:
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"tetela_conll_{doc_stem}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah,
                            tgt_text=spa,
                            variant=NahuatlVariant.NHI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.CONVERSATIONAL,
                            source=f"tetelahtzincocah_{doc_stem}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
            cur_nah = ""
            cur_spa = ""
            nhi_toks = 0
            tot_toks = 0

        for line in cp.read_text(encoding="utf-8", errors="replace").splitlines():
            st = line.strip()
            if not st:
                flush()
                continue
            if st.startswith("# text ="):
                cur_nah = st.split("=", 1)[1].strip()
            elif st.startswith("# text[spa] ="):
                cur_spa = st.split("=", 1)[1].strip()
            elif not st.startswith("#"):
                cols = st.split("\t")
                if len(cols) >= 3:
                    tot_toks += 1
                    if cols[2].strip().lower() in ("nhi", "nah", "mix"):
                        nhi_toks += 1
        flush()
    return records


# ---------------------------------------------------------------------------
# 8. AmericasNLP 2025 extra.tsv & ST2 Omitlán Train (STRICTLY train/extra only!)
# ---------------------------------------------------------------------------


def parse_americasnlp2025_extra_tsv(tsv_path: Path) -> list[DatasetRecord]:
    """Parse AmericasNLP 2025 ``extra.tsv`` (2,493 aligned Constitution/OPUS/UDHR pairs)."""
    if not tsv_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "AmericasNLP 2025 Shared Task (De Gibert et al. 2023) — "
        "extra.tsv parallel Nahuatl-Spanish corpus (research only)."
    )
    for idx, line in enumerate(tsv_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        origin = parts[0].strip()
        spa = normalize_text(_WS_RE.sub(" ", parts[1].strip()))
        nah = normalize_text(_WS_RE.sub(" ", parts[2].strip()))
        if (
            len(nah.split()) < 3
            or len(spa.split()) < 3
            or has_ocr_garble(nah)
            or has_ocr_garble(spa)
        ):
            continue
        if _stopword_ratio(nah, _ES_STOPWORDS) > 0.25:
            continue
        key = (nah.lower(), spa.lower())
        if key in seen:
            continue
        seen.add(key)
        is_const = "constitution" in origin.lower()
        var = NahuatlVariant.NHE if is_const else NahuatlVariant.UNKNOWN
        dom = Domain.CIVIC if (is_const or "udhr" in origin.lower()) else Domain.NEWS
        slug = re.sub(r"[^a-z0-9]+", "_", origin.lower()).strip("_") or "extra"
        records.append(
            DatasetRecord(
                doc_group=f"americasnlp2025_{slug}_{idx // 40}",
                tier=Tier.PARALLEL_GOLD,
                src_lang=LanguageCode.NAH,
                tgt_lang=LanguageCode.ES,
                src_text=nah,
                tgt_text=spa,
                variant=var,
                orthography=Orthography.SEP if is_const else Orthography.UNKNOWN,
                domain=dom,
                source=f"americasnlp2025_extra_{slug}",
                license=SpdxLicense.UNKNOWN,
                attribution=attribution,
            )
        )
    return records


def parse_americasnlp2025_st2_train_tsv(tsv_path: Path) -> list[DatasetRecord]:
    """Parse AmericasNLP 2025 ST2 Omitlán ``nahuatl_omitlan-train.tsv`` (train split ONLY)."""
    if not tsv_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "AmericasNLP 2025 ST2 Educational Materials — Omitlán Nahuatl train split (research only)."
    )
    reader = csv.DictReader(
        io.StringIO(tsv_path.read_text(encoding="utf-8", errors="replace")), delimiter="\t"
    )
    for idx, row in enumerate(reader):
        for col in ("Source", "Target"):
            txt = normalize_text(_WS_RE.sub(" ", (row.get(col) or "").strip()))
            if len(txt.split()) < 3 or has_ocr_garble(txt):
                continue
            key = txt.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"americasnlp2025_st2_nhi_{idx // 50}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=txt,
                    tgt_text=None,
                    variant=NahuatlVariant.NHI,
                    orthography=Orthography.TRADITIONAL,
                    domain=Domain.EDUCATIONAL,
                    source="americasnlp2025_st2_omitlan_train",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 9. nawatl.com Literary Parallel Pairs CSV (jiwonbuilds/textos_pairs.csv)
# ---------------------------------------------------------------------------


def parse_nawatl_com_pairs_csv(csv_path: Path) -> list[DatasetRecord]:
    """Parse ``textos_pairs.csv`` extracted from ``nawatl.com/textos`` (NAH <-> ES)."""
    if not csv_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "nawatl.com / jiwonbuilds — Textos literarios paralelos náhuatl-español (research only)."
    )
    with csv_path.open(encoding="utf-8", errors="replace") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            nah = normalize_text(_WS_RE.sub(" ", (row.get("Nahuatl") or "").strip()))
            spa = normalize_text(_WS_RE.sub(" ", (row.get("Spanish") or "").strip()))
            if (
                len(nah.split()) < 3
                or len(spa.split()) < 3
                or has_ocr_garble(nah)
                or has_ocr_garble(spa)
            ):
                continue
            if _nah_token_ratio(nah) < 0.22 or _stopword_ratio(nah, _ES_STOPWORDS) > 0.22:
                continue
            key = (nah.lower(), spa.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"nawatl_com_lit_{idx // 25}",
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=LanguageCode.ES,
                    src_text=nah,
                    tgt_text=spa,
                    variant=NahuatlVariant.UNKNOWN,
                    orthography=Orthography.MIXED,
                    domain=Domain.LITERARY,
                    source="nawatl_com_literary_pairs",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 10. INPI DILI Posts JSON & CulturaX Non-Religious Parquets
# ---------------------------------------------------------------------------


def parse_dili_inpi_posts_json(json_path: Path) -> list[DatasetRecord]:
    """Extract strictly verified living Nahuatl paragraphs from INPI DILI WordPress JSON."""
    if not json_path.exists():
        return []
    posts = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "INPI México — DILI Publicaciones en Náhuatl (dili.inpi.gob.mx; research only)."
    tag_re = re.compile(r"<[^>]+>")
    for post in posts:
        pid = post.get("id", 0)
        content = post.get("content", {})
        rendered = content.get("rendered", "") if isinstance(content, dict) else ""
        txt = html_lib.unescape(tag_re.sub("\n", rendered))
        for raw_para in txt.splitlines():
            para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
            if not _is_strict_nahuatl(para, min_words=6, min_nah_density=0.28):
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"inpi_dili_{pid}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=NahuatlVariant.UNKNOWN,
                    orthography=Orthography.SEP,
                    domain=Domain.EDUCATIONAL,
                    source="inpi_dili_nahuatl",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


def parse_culturax_parquet_dir(culturax_dir: Path) -> list[DatasetRecord]:
    """Extract strictly non-religious Nahuatl paragraphs from CulturaX ``nah`` parquets."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "CulturaX (uonlp/CulturaX) — Non-religious Nahuatl web subset (research only)."
    rel_re = re.compile(
        r"\b(?:Jesús|Jesucristo|Cristo|Biblia|Evangelio|Mateo|Marcos|Lucas|Jehová|Apóstol)\b", re.I
    )
    for pq_path in sorted(culturax_dir.rglob("*.parquet")):
        tbl = pq.read_table(pq_path)
        for idx, row in enumerate(tbl.to_pylist()):
            text = str(row.get("text") or "")
            url = str(row.get("url") or "").lower()
            if (
                any(h in url for h in ("bible", "biblia", "jw.org", "ebible"))
                or len(rel_re.findall(text)) >= 2
            ):
                continue
            for raw_para in re.split(r"\n+", text):
                para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
                if not _is_strict_nahuatl(para, min_words=8, min_nah_density=0.28):
                    continue
                key = para.lower()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    DatasetRecord(
                        doc_group=f"culturax_nah_{idx // 25}",
                        tier=Tier.CPT_MONO,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=None,
                        src_text=para,
                        tgt_text=None,
                        variant=NahuatlVariant.UNKNOWN,
                        orthography=Orthography.MIXED,
                        domain=Domain.NEWS,
                        source="culturax_nah_nonrel",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
    return records
