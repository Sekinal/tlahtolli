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
