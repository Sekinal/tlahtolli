"""HuggingFace dataset ingestor with explicit schema & license enforcement."""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset

from tlahtolli.registry import CorpusSource, get_source
from tlahtolli.schema import (
    DatasetRecord,
    LanguageCode,
    NahuatlVariant,
    Orthography,
)


@dataclass(frozen=True, slots=True)
class HFColumnMapping:
    """Maps upstream HuggingFace columns to Tlahtolli canonical fields."""

    src_col: str
    tgt_col: str | None = None
    src_lang: LanguageCode = LanguageCode.ES
    tgt_lang: LanguageCode | None = LanguageCode.NAH
    doc_group_col: str | None = None
    variant_col: str | None = None
    orthography_col: str | None = None


def _coerce_variant(raw: object, default: NahuatlVariant) -> NahuatlVariant:
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        for member in NahuatlVariant:
            if member.value == cleaned:
                return member
    return default


def _coerce_orthography(raw: object, default: Orthography) -> Orthography:
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        for member in Orthography:
            if member.value == cleaned:
                return member
    return default


def ingest_hf_dataset(
    source_slug: str,
    mapping: HFColumnMapping,
    *,
    dataset_id: str | None = None,
    config_name: str | None = None,
    split: str = "train",
    max_rows: int | None = None,
) -> list[DatasetRecord]:
    """Load rows from a HuggingFace dataset into validated DatasetRecord instances."""
    meta: CorpusSource = get_source(source_slug)
    resolved_id = dataset_id or meta.hf_dataset_id
    if not resolved_id:
        msg = f"Source {source_slug!r} has no hf_dataset_id configured; pass dataset_id explicitly."
        raise ValueError(msg)

    ds = load_dataset(resolved_id, config_name, split=split)
    records: list[DatasetRecord] = []

    for idx, row in enumerate(ds):
        if max_rows is not None and len(records) >= max_rows:
            break
        if not isinstance(row, dict):
            continue
        raw_src = row.get(mapping.src_col)
        raw_tgt = row.get(mapping.tgt_col) if mapping.tgt_col else None
        if not isinstance(raw_src, str) or not raw_src.strip():
            continue
        if mapping.tgt_col and (not isinstance(raw_tgt, str) or not raw_tgt.strip()):
            continue

        raw_group = row.get(mapping.doc_group_col) if mapping.doc_group_col else None
        doc_group = (
            f"{meta.slug}:{raw_group}"
            if isinstance(raw_group, str) and raw_group.strip()
            else f"{meta.slug}:{split}:{idx // 50}"
        )

        variant = (
            _coerce_variant(row.get(mapping.variant_col), meta.default_variant)
            if mapping.variant_col
            else meta.default_variant
        )
        ortho = (
            _coerce_orthography(row.get(mapping.orthography_col), meta.default_orthography)
            if mapping.orthography_col
            else meta.default_orthography
        )

        records.append(
            DatasetRecord(
                doc_group=doc_group,
                tier=meta.tier,
                src_lang=mapping.src_lang,
                tgt_lang=mapping.tgt_lang,
                src_text=raw_src.strip(),
                tgt_text=raw_tgt.strip() if isinstance(raw_tgt, str) else None,
                variant=variant,
                orthography=ortho,
                domain=meta.domain,
                source=meta.slug,
                attribution=meta.attribution,
                license=meta.license,
            )
        )

    return records
