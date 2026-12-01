"""Core JSONL/Parquet serialization and local file ingestors."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson
import polars as pl

from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)


def write_records_jsonl(records: Iterable[DatasetRecord], path: Path) -> int:
    """Write validated DatasetRecord items to deterministic UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("wb") as fh:
        for rec in records:
            line = orjson.dumps(rec.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS)
            fh.write(line + b"\n")
            count += 1
    return count


def read_records_jsonl(path: Path) -> list[DatasetRecord]:
    """Read and validate canonical DatasetRecord items from a JSONL file."""
    records: list[DatasetRecord] = []
    with path.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            data = orjson.loads(stripped)
            try:
                records.append(DatasetRecord.model_validate(data))
            except Exception as exc:
                msg = f"Invalid record at {path}:{line_no}: {exc}"
                raise ValueError(msg) from exc
    return records


def _flatten_record(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "record_id": rec.record_id,
        "doc_group": rec.doc_group,
        "tier": rec.tier.value,
        "src_lang": rec.src_lang.value,
        "tgt_lang": rec.tgt_lang.value if rec.tgt_lang else None,
        "src_text": rec.src_text,
        "tgt_text": rec.tgt_text,
        "variant": rec.variant.value,
        "orthography": rec.orthography.value,
        "domain": rec.domain.value,
        "source": rec.source,
        "attribution": rec.attribution,
        "license": rec.license.value,
        "is_synthetic": rec.is_synthetic,
        "morph_gloss": rec.morph_gloss,
        "char_ratio": rec.quality.char_ratio,
        "chrf_roundtrip": rec.quality.chrf_roundtrip,
        "morph_valid_ratio": rec.quality.morph_valid_ratio,
        "spanish_overlap_ratio": rec.quality.spanish_overlap_ratio,
        "has_illegal_native_chars": rec.quality.has_illegal_native_chars,
        "human_verified": rec.quality.human_verified,
    }


_PARQUET_SCHEMA: dict[str, pl.DataType] = {
    "record_id": pl.String(),
    "doc_group": pl.String(),
    "tier": pl.String(),
    "src_lang": pl.String(),
    "tgt_lang": pl.String(),
    "src_text": pl.String(),
    "tgt_text": pl.String(),
    "variant": pl.String(),
    "orthography": pl.String(),
    "domain": pl.String(),
    "source": pl.String(),
    "attribution": pl.String(),
    "license": pl.String(),
    "is_synthetic": pl.Boolean(),
    "morph_gloss": pl.String(),
    "char_ratio": pl.Float64(),
    "chrf_roundtrip": pl.Float64(),
    "morph_valid_ratio": pl.Float64(),
    "spanish_overlap_ratio": pl.Float64(),
    "has_illegal_native_chars": pl.Boolean(),
    "human_verified": pl.Boolean(),
}


def write_records_parquet(records: Iterable[DatasetRecord], path: Path) -> int:
    """Export records to a strongly-typed Parquet file ready for HuggingFace Hub."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_flatten_record(r) for r in records]
    df = pl.DataFrame(rows, schema=_PARQUET_SCHEMA)
    df.write_parquet(path, compression="zstd")
    return len(rows)


def ingest_jsonl(path: Path) -> list[DatasetRecord]:
    """Alias for ingesting already-canonical JSONL files (e.g., `data/gold/*.jsonl`)."""
    return read_records_jsonl(path)


def ingest_tsv(
    path: Path,
    *,
    source: str,
    tier: Tier,
    src_lang: LanguageCode,
    tgt_lang: LanguageCode | None,
    src_col: str,
    tgt_col: str | None = None,
    doc_group_col: str | None = None,
    variant: NahuatlVariant = NahuatlVariant.UNKNOWN,
    orthography: Orthography = Orthography.UNKNOWN,
    domain: Domain = Domain.UNKNOWN,
    license_spdx: SpdxLicense = SpdxLicense.UNKNOWN,
    attribution: str = "",
    delimiter: str = "\t",
) -> list[DatasetRecord]:
    """Ingest a local TSV/CSV file into canonical DatasetRecord objects."""
    records: list[DatasetRecord] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for idx, row in enumerate(reader):
            src_val = (row.get(src_col) or "").strip()
            tgt_val = (row.get(tgt_col) or "").strip() if tgt_col else None
            if not src_val:
                continue
            if tgt_col and not tgt_val:
                continue
            raw_group = (row.get(doc_group_col) or "").strip() if doc_group_col else ""
            doc_group = raw_group or f"{source}:{path.stem}:{idx // 50}"
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=tier,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src_text=src_val,
                    tgt_text=tgt_val,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                )
            )
    return records
