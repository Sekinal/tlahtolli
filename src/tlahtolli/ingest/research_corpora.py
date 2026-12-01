"""Local research-only ingestors (`research_all` profile ONLY — never redistributed in Apache-2.0).

Supports:
- `BibleNLP/ebible`: 1:1 verse-aligned multi-variant Nahuatl corpora (11 ISO 639-3 variants)
- `AmericasNLP 2021`: training split ONLY (keeping dev/test strictly isolated for eval)
- `Axolotl` (UNAM / Elotl): grouped by upstream source book (`src`)
- User Drive Eastern Huasteca (`nhe`) corpora: *Nahuatl Tequitl - Crispin* & *Hablamos Náhuatl*

Every record emitted here carries `CC-BY-NC-ND-4.0` or `NOASSERTION` (`RESEARCH_ONLY`), so
`--profile apache2` and `--profile open_share_alike` deterministically exclude 100% of them.
"""

from __future__ import annotations

import csv
import html
import re
import subprocess
import zipfile
from pathlib import Path

import polars as pl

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

_ISO_TO_VARIANT: dict[str, NahuatlVariant] = {v.value: v for v in NahuatlVariant}


def ingest_ebible_parallel(
    nah_txt: Path,
    ref_txt: Path,
    vref_txt: Path,
    *,
    variant: NahuatlVariant,
    ref_lang: LanguageCode = LanguageCode.ES,
    edition_slug: str,
) -> list[DatasetRecord]:
    """Align a BibleNLP/eBible Nahuatl file 1:1 against a reference Bible using `vref.txt`."""
    nah_lines = nah_txt.read_text(encoding="utf-8", errors="replace").splitlines()
    ref_lines = ref_txt.read_text(encoding="utf-8", errors="replace").splitlines()
    vrefs = vref_txt.read_text(encoding="utf-8", errors="replace").splitlines()

    records: list[DatasetRecord] = []
    for vref, nah_raw, ref_raw in zip(vrefs, nah_lines, ref_lines, strict=False):
        nah = normalize_text(nah_raw)
        ref = normalize_text(ref_raw)
        if not nah or not ref or nah.startswith("<range>") or ref.startswith("<range>"):
            continue
        # Group by Bible book code (e.g. 'MAT 1:1' -> 'MAT') for zero-leakage book splits
        book = vref.split(maxsplit=1)[0].upper() if vref.strip() else "UNK"
        records.append(
            DatasetRecord(
                doc_group=f"ebible:{edition_slug}:{book}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=ref_lang,
                tgt_lang=LanguageCode.NAH,
                src_text=ref,
                tgt_text=nah,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=Domain.RELIGIOUS,
                source=f"ebible_{edition_slug}",
                attribution=(
                    f"eBible.org / BibleNLP ({edition_slug}; CC-BY-NC-ND-4.0, research only)."
                ),
                license=SpdxLicense.CC_BY_NC_ND_4_0,
            )
        )
    return records


def ingest_americasnlp_train(
    es_path: Path,
    nah_path: Path,
    *,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Ingest AmericasNLP 2021 Nahuatl-Spanish training split ONLY (`research_all`)."""
    es_lines = es_path.read_text(encoding="utf-8", errors="replace").splitlines()
    nah_lines = nah_path.read_text(encoding="utf-8", errors="replace").splitlines()

    records: list[DatasetRecord] = []
    for idx, (es_raw, nah_raw) in enumerate(zip(es_lines, nah_lines, strict=True)):
        es = normalize_text(es_raw)
        nah = normalize_text(nah_raw)
        if not es or not nah:
            continue
        records.append(
            DatasetRecord(
                doc_group=f"americasnlp2021_train:blk_{idx // group_size:04d}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es,
                tgt_text=nah,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.UNKNOWN,
                domain=Domain.LITERARY,
                source="americasnlp_nah",
                attribution="AmericasNLP 2021 Shared Task Train Split (research only).",
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


def ingest_axolotl_dataframe(df: pl.DataFrame) -> list[DatasetRecord]:
    """Ingest UNAM/Elotl Axolotl Spanish-Nahuatl corpus grouped by source book (`research_all`)."""
    records: list[DatasetRecord] = []
    for row in df.iter_rows(named=True):
        es = normalize_text(str(row.get("sp") or ""))
        nah = normalize_text(str(row.get("nah") or ""))
        if not es or not nah:
            continue
        src_book = str(row.get("src") or "unknown").strip()
        var_raw = str(row.get("var") or "").strip().lower()
        variant = (
            NahuatlVariant.NCI
            if "classic" in var_raw or "clásic" in var_raw
            else (_ISO_TO_VARIANT.get(var_raw, NahuatlVariant.UNKNOWN))
        )
        domain = Domain.RELIGIOUS if "bible" in src_book.lower() else Domain.LITERARY
        slug = "".join(ch if ch.isalnum() else "_" for ch in src_book.lower()).strip("_")[:50]
        records.append(
            DatasetRecord(
                doc_group=f"axolotl:{slug or 'book'}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es,
                tgt_text=nah,
                variant=variant,
                orthography=Orthography.UNKNOWN,
                domain=domain,
                source="axolotl_unam",
                attribution=f"UNAM / Comunidad Elotl Axolotl ({src_book}; research only).",
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


def ingest_crispin_tequitl_tsv(tsv_path: Path, *, group_size: int = 50) -> list[DatasetRecord]:
    """Ingest human-translated Eastern Huasteca (`nhe`) pairs from *Nahuatl Tequitl - Crispin*."""
    records: list[DatasetRecord] = []
    with tsv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        rows = list(reader)

    # Row index 2 is header: ['', 'Nahuatlahtolli', 'Coyotlahtolli', ...]
    for idx, row in enumerate(rows[3:]):
        if len(row) < 3:
            continue
        nah = normalize_text(row[1])
        es = normalize_text(row[2])
        if not nah or not es:
            continue
        notes = normalize_text(row[3]) if len(row) > 3 and row[3].strip() else None
        records.append(
            DatasetRecord(
                doc_group=f"crispin_tequitl_nhe:blk_{idx // group_size:04d}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es,
                tgt_text=nah,
                variant=NahuatlVariant.NHE,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.LITERARY,
                source="crispin_tequitl_nhe",
                attribution=(
                    "Crispín Martínez Rosas, Tlallamiquiliztli inelhuayo — "
                    "Nahuatl Tequitl collaborative translation (research only)."
                ),
                license=SpdxLicense.UNKNOWN,
                morph_gloss=notes,
            )
        )
    return records


def ingest_hablamos_nahuatl_parquet(parquet_path: Path) -> list[DatasetRecord]:
    """Ingest conversational Eastern Huasteca (`nhe`) pairs from *Hablamos Náhuatl* Parquet."""
    df = pl.read_parquet(parquet_path)
    records: list[DatasetRecord] = []
    for row in df.iter_rows(named=True):
        nah = normalize_text(str(row.get("nahuatl") or ""))
        es = normalize_text(str(row.get("spanish") or ""))
        if not nah or not es:
            continue
        sec = str(row.get("section_spanish") or "sec").strip()
        slug = "".join(ch if ch.isalnum() else "_" for ch in sec.lower()).strip("_")[:45]
        records.append(
            DatasetRecord(
                doc_group=f"hablamos_nahuatl_nhe:{slug or 'sec'}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es,
                tgt_text=nah,
                variant=NahuatlVariant.NHE,
                orthography=Orthography.TRADITIONAL,
                domain=Domain.CONVERSATIONAL,
                source="hablamos_nahuatl_nhe",
                attribution="Hablamos Náhuatl y Castellano parallel corpus (research only).",
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


def ingest_americasnlp_extra_tsv(
    tsv_path: Path,
    *,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Ingest `AmericasNLP 2025` `extra.tsv` (`TAG\\tES\\tNAH`, research only)."""
    records: list[DatasetRecord] = []
    for idx, raw_line in enumerate(
        tsv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        parts = raw_line.split("\t")
        if len(parts) < 3:
            continue
        tag = parts[0].strip()
        es = normalize_text(parts[1]).strip()
        nah = normalize_text(parts[2]).strip()
        if not es or not nah:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")[:40] or "extra"
        domain = (
            Domain.CIVIC
            if any(k in slug for k in ("constitution", "udhr", "ley"))
            else Domain.LITERARY
        )
        records.append(
            DatasetRecord(
                doc_group=f"americasnlp2025_extra:{slug}_{idx // group_size:03d}",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es,
                tgt_text=nah,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.UNKNOWN,
                domain=domain,
                source="americasnlp2025_extra",
                attribution=(
                    f"AmericasNLP 2025 Extra Corpus ({tag}; De Gibert et al., 2023; research only)."
                ),
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


_AULEX_ROW_SIMPLE_RE = re.compile(
    r"<p>\s*<span class=dict>(?P<head>[^<]+)</span>\s*<span class=text>(?P<body>.*?)</span>\s*</p>",
    re.IGNORECASE,
)
_AULEX_ABRE_RE = re.compile(r"<span class=abre>([^<]+)</span>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def ingest_aulex_html_zip(
    zip_path: Path,
    *,
    reverse_es_to_nah: bool = False,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Parse Aulex HTML dump zip (`nah-es.htm` or `es-nah.htm`) into `ES -> NAH` lexical entries."""
    records: list[DatasetRecord] = []
    with zipfile.ZipFile(zip_path) as zf:
        htm_names = [n for n in zf.namelist() if n.lower().endswith((".htm", ".html"))]
        if not htm_names:
            return []
        raw_html = zf.read(htm_names[0]).decode("utf-8", errors="replace")

    seen: set[tuple[str, str]] = set()
    for line in raw_html.splitlines():
        m = _AULEX_ROW_SIMPLE_RE.search(line)
        if not m:
            continue
        head_clean = normalize_text(html.unescape(m.group("head"))).strip().rstrip(":").strip()
        body_raw = m.group("body")
        pos_tags = [t.strip() for t in _AULEX_ABRE_RE.findall(body_raw) if t.strip()]
        body_no_abre = _AULEX_ABRE_RE.sub("", body_raw)
        body_clean = normalize_text(
            re.sub(r"\s+", " ", html.unescape(_HTML_TAG_RE.sub("", body_no_abre)))
        ).strip(" ;,")
        if not head_clean or not body_clean:
            continue

        es_text, nah_text = (
            (head_clean, body_clean) if reverse_es_to_nah else (body_clean, head_clean)
        )
        key = (es_text.lower(), nah_text.lower())
        if key in seen:
            continue
        seen.add(key)
        morph_gloss = f"pos={','.join(dict.fromkeys(pos_tags))}" if pos_tags else None
        records.append(
            DatasetRecord(
                doc_group=f"aulex_dict:blk_{len(records) // group_size:04d}",
                tier=Tier.LEXICAL_MORPH,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text=es_text,
                tgt_text=nah_text,
                variant=NahuatlVariant.UNKNOWN,
                orthography=Orthography.SEP,
                domain=Domain.DICTIONARY,
                source="aulex_dict_es_nah",
                attribution="Aulex Diccionario Náhuatl-Español (aulex.ohui.net; research only).",
                license=SpdxLicense.UNKNOWN,
                morph_gloss=morph_gloss,
            )
        )
    return records


_IDIEZ_TRI_HEAD_RE = re.compile(
    r"^(?P<head>[a-zA-ZāēīōĀĒĪŌñÑ'-]{2,40}\d?)\.\s+"
    r"(?P<pos>tlach[1-4]|tlat|quen|tlap|tlatzimpihuililli|tlac|tlaix|tlam|piltlah|cahu|tlan)\.\s+"
    r"(?P<rest>.+)$"
)
_IDIEZ_PRE_RE = re.compile(
    r"^(?P<morph>(?:---?[a-zA-Zāēīō'-]+|ni\.|nic\.|nino\.|ninoc\.|nite\.|nitla\.|"
    r"[a-zA-Zāēīō'-]+(?:\(qui\))?))\.\s+(?P<gloss>.+)$"
)


def split_idiez_es_en(gloss: str) -> tuple[str, str]:
    """Split IDIEZ's concatenated `Spanish.English.` or `1. Es.1. En.` gloss pair."""
    # Case 1: Numbered multi-sense split like "... 2. es...1. en..."
    m_num = re.search(r"\.(?=1\.\s)", gloss)
    if m_num:
        return gloss[: m_num.start() + 1].strip(), gloss[m_num.start() + 1 :].strip()
    # Case 2: Concatenated period without space: "neblina.fog." or "calabaza.squash."
    m_dot = re.search(r"\.(?=[a-zA-Z])", gloss)
    if m_dot:
        left = gloss[: m_dot.start()].strip()
        right = gloss[m_dot.start() + 1 :].strip().rstrip(".")
        if len(left) >= 2 and len(right) >= 2:
            return left, right
    return gloss.strip().rstrip("."), ""


def ingest_idiez_trilingual_pdf(
    pdf_path: Path,
    *,
    start_page: int = 2,
    end_page: int = 209,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Parse IDIEZ trilingual `diccionario_nahuatl_esp_ing.pdf` (`nhe`, research only)."""
    raw = subprocess.run(
        ["pdftotext", "-f", str(start_page), "-l", str(end_page), str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    # Unwrap wrapped entry lines (a new entry begins with `word. POS.`)
    entries: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.isdigit():
            continue
        if _IDIEZ_TRI_HEAD_RE.match(s):
            entries.append(s)
        elif entries:
            entries[-1] = f"{entries[-1]} {s}"

    records: list[DatasetRecord] = []
    attribution = (
        "IDIEZ — Diccionario Náhuatl al Español-Inglés (Chicontepec, Veracruz; "
        "© IDIEZ / University of Warsaw, research only)."
    )
    for idx, entry in enumerate(entries):
        m = _IDIEZ_TRI_HEAD_RE.match(entry)
        if not m:
            continue
        head = normalize_text(re.sub(r"\d+$", "", m.group("head"))).strip()
        pos = m.group("pos").strip()
        rest = normalize_text(m.group("rest")).strip()
        morph_parts = [f"pos={pos}"]
        m_pre = _IDIEZ_PRE_RE.match(rest)
        if m_pre and not rest.startswith("raíz") and not rest.startswith("raīz"):
            morph_parts.append(f"form={m_pre.group('morph')}")
            rest = m_pre.group("gloss").strip()

        es_gloss, en_gloss = split_idiez_es_en(rest)
        morph_gloss = " | ".join(morph_parts)
        doc_group = f"idiez_trilingual_nhe:blk_{idx // group_size:04d}"

        if len(es_gloss) >= 2:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_gloss,
                    tgt_text=head,
                    variant=NahuatlVariant.NHE,
                    orthography=Orthography.ACK,
                    domain=Domain.DICTIONARY,
                    source="idiez_trilingual_dict_nhe",
                    attribution=attribution,
                    license=SpdxLicense.UNKNOWN,
                    morph_gloss=morph_gloss,
                )
            )
        if len(en_gloss) >= 2:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=en_gloss,
                    tgt_text=head,
                    variant=NahuatlVariant.NHE,
                    orthography=Orthography.ACK,
                    domain=Domain.DICTIONARY,
                    source="idiez_trilingual_dict_nhe",
                    attribution=attribution,
                    license=SpdxLicense.UNKNOWN,
                    morph_gloss=morph_gloss,
                )
            )
    return records


_SULLIVAN_HEAD_RE = re.compile(
    r"^(?P<head>[A-ZĀĒĪŌÑ'-]{2,40}\d?)\.\s+"
    r"(?P<pos>tlach[1-4]|tlat|quen|tlap|tlatzimpihuililli|tlac|tlaix|tlam|piltlah|cahu|tlan)\.\s+"
)


def ingest_idiez_monolingual_dict_pdf(
    pdf_path: Path,
    *,
    start_page: int = 16,
    end_page: int = 642,
    group_size: int = 25,
) -> list[DatasetRecord]:
    """Parse Sullivan et al. (2016) *Tlahtolxitlauhcayotl Chicontepec* (`nhe`, research only)."""
    raw = subprocess.run(
        ["pdftotext", "-f", str(start_page), "-l", str(end_page), str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    entries: list[str] = []
    for raw_line in raw.splitlines():
        s = raw_line.strip()
        if not s or s.isdigit():
            continue
        # Skip running ALL-CAPS page headers (single token without period)
        if re.fullmatch(r"[A-ZĀĒĪŌÑ\s0-9-]+", s) and "." not in s:
            continue
        if _SULLIVAN_HEAD_RE.match(s):
            entries.append(s)
        elif entries:
            if entries[-1].endswith("-"):
                entries[-1] = entries[-1][:-1] + s
            else:
                entries[-1] = f"{entries[-1]} {s}"

    records: list[DatasetRecord] = []
    attribution = (
        "John Sullivan, Eduardo de la Cruz Cruz, Abelardo de la Cruz de la Cruz et al. (2016), "
        "Tlahtolxitlauhcayotl Chicontepec, Veracruz "
        "(© IDIEZ / University of Warsaw; research only)."
    )
    for idx, entry in enumerate(entries):
        clean = normalize_text(re.sub(r"\s+", " ", entry)).strip()
        if len(clean) < 35:
            continue
        records.append(
            DatasetRecord(
                doc_group=f"idiez_monolingual_nhe:blk_{idx // group_size:04d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=clean,
                variant=NahuatlVariant.NHE,
                orthography=Orthography.ACK,
                domain=Domain.DICTIONARY,
                source="idiez_monolingual_dict_nhe",
                attribution=attribution,
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


_NON_NAH_MARKERS = frozenset(
    {
        "the",
        "and",
        "with",
        "from",
        "that",
        "this",
        "university",
        "copyright",
        "isbn",
        "editorial",
        "prólogo",
        "introducción",
        "przedmowa",
        "język",
        "polski",
        "współpracy",
        "derechos",
        "reservados",
        "capítulo",
        "página",
        "edición",
    }
)


def ingest_nahuatl_pdf_mono(
    pdf_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    start_page: int = 1,
    end_page: int | None = None,
    domain: Domain = Domain.LITERARY,
    orthography: Orthography = Orthography.ACK,
    min_chars: int = 60,
    group_size: int = 10,
) -> list[DatasetRecord]:
    """Extract clean monolingual Nahuatl paragraphs from a modern literary/ethnographic PDF."""
    cmd = ["pdftotext", "-f", str(start_page)]
    if end_page is not None:
        cmd.extend(["-l", str(end_page)])
    cmd.extend([str(pdf_path), "-"])
    raw = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    # Clean page breaks, standalone page numbers, and hyphen wraps
    cleaned = raw.replace("\x0c", "\n\n")
    cleaned = re.sub(r"-\n([a-zāēīōñ])", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", cleaned)

    records: list[DatasetRecord] = []
    for raw_para in re.split(r"\n{2,}", cleaned):
        para = normalize_text(re.sub(r"\s+", " ", raw_para)).strip()
        if len(para) < min_chars:
            continue
        # Reject table-of-contents dotted leader lines (e.g. "Capítulo 1 ........ 15")
        if re.search(r"\.{5,}", para):
            continue
        # Reject front-matter / Spanish / English / Polish editorial paragraphs
        words = re.findall(r"[a-zA-Zāēīōáéíóúñüąęćłńśźż]+", para.lower())
        if len(words) < 8:
            continue
        non_nah_hits = sum(1 for w in words if w in _NON_NAH_MARKERS)
        if non_nah_hits / len(words) > 0.08:
            continue
        # Also reject Polish diacritics (`ł`, `ą`, `ę`, `ś`, `ź`, `ż`, `ć`, `ń`)
        if any(ch in para.lower() for ch in "łąęśźżćń"):
            continue
        records.append(
            DatasetRecord(
                doc_group=f"{source}:blk_{len(records) // group_size:04d}",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text=para,
                variant=variant,
                orthography=orthography,
                domain=domain,
                source=source,
                attribution=attribution,
                license=SpdxLicense.UNKNOWN,
            )
        )
    return records


_HUEYAPAN_POS_TAIL_RE = re.compile(
    r"\s+(?P<pos>(?:vt|vi|vr|s|adj|adv|prep|pron|conj|interj|num|pospr|imper|fut|pres|pret|compl)"
    r"(?:\s+(?:vt|vi|vr|s|adj|adv|prep|pron|conj|interj|num|pospr|imper|fut|pres|pret|compl|press|pl))*)$",
    re.IGNORECASE,
)


def ingest_hueyapan_dict_pdf(
    pdf_path: Path,
    *,
    group_size: int = 100,
) -> list[DatasetRecord]:
    """Parse Marcelino Montero Baeza's two-column Hueyapan Morelos (`nhm`) dictionary PDF."""
    raw = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pages = raw.split("\x0c")
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str]] = set()
    attribution = (
        "Marcelino Montero Baeza (2016), Diccionario Español-Náhuatl de Hueyapan, Morelos "
        "(CDI / INPI; research only)."
    )
    for page_idx, page in enumerate(pages, start=1):
        if page_idx < 51:
            continue
        for raw_line in page.splitlines():
            line = raw_line.strip()
            if not line or "DICCIONARIO ESPAÑOL-NÁHUATL" in line or line.isdigit():
                continue
            cols = re.split(r"\s{3,}", line)
            if len(cols) != 2:
                continue
            es_raw, nhm_raw = cols[0].strip(), cols[1].strip()
            if len(es_raw) < 2 or len(nhm_raw) < 2:
                continue
            pos_match = _HUEYAPAN_POS_TAIL_RE.search(es_raw)
            morph_gloss: str | None = None
            if pos_match:
                morph_gloss = f"pos={pos_match.group('pos').strip()}"
                es_clean = normalize_text(es_raw[: pos_match.start()]).strip()
            else:
                es_clean = normalize_text(es_raw).strip()
            nhm_clean = normalize_text(nhm_raw).strip()
            if len(es_clean) < 2 or len(nhm_clean) < 2:
                continue
            key = (es_clean.lower(), nhm_clean.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"hueyapan_dict_nhm:blk_{len(records) // group_size:04d}",
                    tier=Tier.LEXICAL_MORPH,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_clean,
                    tgt_text=nhm_clean,
                    variant=NahuatlVariant.NHM,
                    orthography=Orthography.SEP,
                    domain=Domain.DICTIONARY,
                    source="hueyapan_dict_nhm",
                    attribution=attribution,
                    license=SpdxLicense.UNKNOWN,
                    morph_gloss=morph_gloss,
                )
            )
    return records
