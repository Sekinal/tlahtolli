"""End-to-end publishable dataset build pipeline for Tlahtolli."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from tlahtolli.ingest.base import write_records_jsonl, write_records_parquet
from tlahtolli.orthography import dedup_key, normalize_text
from tlahtolli.quality import (
    QualityFilterConfig,
    deduplicate_records,
    enrich_record,
    passes_quality_gate,
    split_by_doc_group,
)
from tlahtolli.schema import DatasetRecord, ReleaseProfile


def load_holdout_keys(holdout_dir: Path, *, min_chars: int = 16) -> tuple[set[str], set[str]]:
    """Load normalized lowercase and cross-orthography ``dedup_key`` sets from a holdout dir."""
    raw_keys: set[str] = set()
    ortho_keys: set[str] = set()
    if not holdout_dir.exists():
        return raw_keys, ortho_keys
    for path in sorted(holdout_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
            ".txt",
            ".nah",
            ".es",
            ".en",
            ".tsv",
            ".csv",
            ".jsonl",
        }:
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            for cell in (line, *line.split("\t")):
                norm = " ".join(normalize_text(cell).lower().split())
                if len(norm) >= min_chars:
                    raw_keys.add(norm)
                    dk = dedup_key(norm)
                    if len(dk) >= min_chars:
                        ortho_keys.add(dk)
    return raw_keys, ortho_keys


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Configuration for a reproducible Tlahtolli dataset release build."""

    profile: ReleaseProfile = ReleaseProfile.APACHE2
    quality: QualityFilterConfig = field(default_factory=QualityFilterConfig)
    enable_near_dedup: bool = True
    jaccard_threshold: float = 0.85
    dev_ratio: float = 0.05
    test_ratio: float = 0.05
    seed: int = 42
    write_jsonl: bool = True
    exclude_holdout_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class BuildReport:
    """Summary metrics and artifact paths from a dataset build run."""

    profile: ReleaseProfile
    input_count: int
    license_dropped: int
    quality_dropped: int
    exact_dedup_dropped: int
    near_dedup_dropped: int
    train_count: int
    dev_count: int
    test_count: int
    output_dir: Path
    manifest_path: Path
    card_path: Path
    holdout_dropped: int = 0


def _count_field(records: list[DatasetRecord], attr: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for rec in records:
        val = getattr(rec, attr)
        counter[str(val.value if hasattr(val, "value") else val)] += 1
    return dict(sorted(counter.items()))


def _render_dataset_card(
    profile: ReleaseProfile,
    all_kept: list[DatasetRecord],
    train_n: int,
    dev_n: int,
    test_n: int,
) -> str:
    card_license = (
        "apache-2.0"
        if profile == ReleaseProfile.APACHE2
        else ("cc-by-sa-4.0" if profile == ReleaseProfile.OPEN_SHARE_ALIKE else "other")
    )
    variants = _count_field(all_kept, "variant")
    orthographies = _count_field(all_kept, "orthography")
    tiers = _count_field(all_kept, "tier")
    licenses = _count_field(all_kept, "license")
    raw_attributions = sorted({r.attribution for r in all_kept if r.attribution.strip()})
    tatoeba_attrs = [a for a in raw_attributions if a.startswith("Tatoeba Contributors")]
    other_attrs = [a for a in raw_attributions if not a.startswith("Tatoeba Contributors")]
    if len(tatoeba_attrs) > 5:
        other_attrs.append(
            f"Tatoeba Contributors (CC-BY-2.0-FR; {len(tatoeba_attrs):,} per-sentence "
            "author attributions preserved in each record's `attribution` field)."
        )
    else:
        other_attrs.extend(tatoeba_attrs)
    attributions = sorted(other_attrs)

    def _bullet_counts(counts: dict[str, int]) -> str:
        if not counts:
            return "- *(none)*"
        return "\n".join(f"- `{k}`: {v:,}" for k, v in counts.items())

    attr_lines = (
        "\n".join(f"- {a}" for a in attributions) if attributions else "- Tlahtolli Contributors"
    )

    return f"""---
license: {card_license}
task_categories:
- translation
language:
- nah
- es
- en
pretty_name: Tlahtolli Nahuatl Translation Corpus ({profile.value})
tags:
- nahuatl
- low-resource
- machine-translation
- mesoamerican-languages
---

# Tlahtolli Nahuatl Translation Corpus (`{profile.value}`)

A variant-aware, orthography-tagged, license-audited corpus for Nahuatl machine translation.

## Split Summary
- **Train:** {train_n:,} records
- **Dev:** {dev_n:,} records
- **Test:** {test_n:,} records
- **Total:** {len(all_kept):,} records

## Distribution by Tier
{_bullet_counts(tiers)}

## Distribution by Variant (ISO 639-3)
{_bullet_counts(variants)}

## Distribution by Orthography
{_bullet_counts(orthographies)}

## Upstream Licenses Included
{_bullet_counts(licenses)}

## Attributions
{attr_lines}
"""


def build_dataset(
    records: list[DatasetRecord],
    output_dir: Path,
    config: BuildConfig | None = None,
) -> BuildReport:
    """Run enrichment, license gating, quality filtering, dedup, splitting, and export."""
    cfg = config or BuildConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. License gate FIRST so restricted records never touch downstream artifacts
    licensed = [rec for rec in records if rec.allowed_in(cfg.profile)]
    license_dropped = len(records) - len(licensed)

    # 2. Text repair, orthography detection, and quality diagnostics
    enriched = [enrich_record(rec) for rec in licensed]
    quality_kept = [rec for rec in enriched if passes_quality_gate(rec, cfg.quality)]
    quality_dropped = len(enriched) - len(quality_kept)

    # 2b. Zero-leakage external eval holdout barrier (e.g., AmericasNLP / BOUQuET)
    holdout_dropped = 0
    if cfg.exclude_holdout_dir is not None:
        raw_h, ortho_h = load_holdout_keys(cfg.exclude_holdout_dir)
        if raw_h or ortho_h:
            clean_kept: list[DatasetRecord] = []
            for rec in quality_kept:
                nah_norm = " ".join(normalize_text(rec.nahuatl_text).lower().split())
                if nah_norm in raw_h or dedup_key(nah_norm) in ortho_h:
                    holdout_dropped += 1
                    continue
                clean_kept.append(rec)
            quality_kept = clean_kept

    # 3. Cross-orthography exact + MinHash near-deduplication
    dedup = deduplicate_records(
        quality_kept,
        enable_near_dedup=cfg.enable_near_dedup,
        jaccard_threshold=cfg.jaccard_threshold,
    )

    # 4. Zero-leakage document-grouped train/dev/test splits
    splits = split_by_doc_group(
        dedup.kept,
        dev_ratio=cfg.dev_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )

    data_dir = output_dir / "data"
    write_records_parquet(splits.train, data_dir / "train.parquet")
    write_records_parquet(splits.dev, data_dir / "dev.parquet")
    write_records_parquet(splits.test, data_dir / "test.parquet")

    if cfg.write_jsonl:
        jsonl_dir = output_dir / "jsonl"
        write_records_jsonl(splits.train, jsonl_dir / "train.jsonl")
        write_records_jsonl(splits.dev, jsonl_dir / "dev.jsonl")
        write_records_jsonl(splits.test, jsonl_dir / "test.jsonl")

    all_kept = [*splits.train, *splits.dev, *splits.test]
    manifest: dict[str, Any] = {
        "profile": cfg.profile.value,
        "input_count": len(records),
        "license_dropped": license_dropped,
        "quality_dropped": quality_dropped,
        "holdout_dropped": holdout_dropped,
        "exact_dedup_dropped": dedup.exact_dropped,
        "near_dedup_dropped": dedup.near_dropped,
        "splits": {
            "train": len(splits.train),
            "dev": len(splits.dev),
            "test": len(splits.test),
        },
        "variants": _count_field(all_kept, "variant"),
        "orthographies": _count_field(all_kept, "orthography"),
        "tiers": _count_field(all_kept, "tier"),
        "licenses": _count_field(all_kept, "license"),
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    )

    card_path = output_dir / "README.md"
    card_path.write_text(
        _render_dataset_card(
            cfg.profile,
            all_kept,
            len(splits.train),
            len(splits.dev),
            len(splits.test),
        ),
        encoding="utf-8",
    )

    return BuildReport(
        profile=cfg.profile,
        input_count=len(records),
        license_dropped=license_dropped,
        quality_dropped=quality_dropped,
        exact_dedup_dropped=dedup.exact_dropped,
        near_dedup_dropped=dedup.near_dropped,
        train_count=len(splits.train),
        dev_count=len(splits.dev),
        test_count=len(splits.test),
        output_dir=output_dir,
        manifest_path=manifest_path,
        card_path=card_path,
        holdout_dropped=holdout_dropped,
    )
