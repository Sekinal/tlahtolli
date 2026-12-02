"""Quality diagnostics, cross-orthography MinHash deduplication, and zero-leakage splits."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

from tlahtolli.orthography import dedup_key, detect_orthography, normalize_text
from tlahtolli.schema import (
    DatasetRecord,
    LicenseCompatibility,
    Orthography,
    QualityScores,
    Tier,
    license_compatibility,
)

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō]+")
_LOWER_ILLEGAL_NATIVE_RE = re.compile(r"\b[a-zà-öø-ÿāēīō]*[bdfgrv][a-zà-öø-ÿāēīō]*\b")
_CONTROL_OR_REPLACEMENT_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")
_OCR_GARBLE_SYMBOL_RE = re.compile(r"[£¢¬¤¥]")
_OCR_GARBLE_PATTERN_RE = re.compile(
    r"(?:"
    r"(?<!\w)[<(\[]j[aeiouáéíóú]"  # Abbyy scan cedilla ç -> <j / (j / [j
    r"|\]os\b"  # Abbyy scan 'los' -> ']os'
    r"|IIII"  # 4+ consecutive capital I scan-line artifacts
    r"|[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌō]{3,}\d{1,3}[a-zà-öø-ÿāēīō]{3,}"  # Glued footnote superscripts
    r"|\b9[aeo][a-z]{1,}"  # Abbyy scan cedilla ç -> 9 (e.g. '9an', '9enca')
    r"|\(\s*:\s*\)"  # Garbled glyph like '(:)'
    r")"
)


def has_ocr_garble(text: str) -> bool:
    """Return True if text contains high-confidence legacy OCR corruption markers."""
    if _CONTROL_OR_REPLACEMENT_RE.search(text):
        return True
    if _OCR_GARBLE_SYMBOL_RE.search(text):
        return True
    return bool(_OCR_GARBLE_PATTERN_RE.search(text))


_TIER_PRIORITY: dict[Tier, int] = {
    Tier.EVAL_HOLDOUT: 5,
    Tier.PARALLEL_GOLD: 4,
    Tier.LEXICAL_MORPH: 3,
    Tier.PARALLEL_SILVER: 2,
    Tier.CPT_MONO: 1,
}

_LICENSE_PRIORITY: dict[LicenseCompatibility, int] = {
    LicenseCompatibility.APACHE2_SAFE: 3,
    LicenseCompatibility.SHARE_ALIKE: 2,
    LicenseCompatibility.RESEARCH_ONLY: 1,
}


@dataclass(frozen=True, slots=True)
class QualityFilterConfig:
    """Configurable thresholds for dropping corrupted or unaligned records."""

    min_nah_chars: int = 3
    min_lexical_nah_chars: int = 2
    max_nah_chars: int = 16_000
    min_char_ratio: float = 0.25
    max_char_ratio: float = 4.0
    lexical_min_char_ratio: float = 0.03
    lexical_max_char_ratio: float = 8.0
    max_spanish_overlap: float = 0.70
    reject_ocr_garble: bool = True


@dataclass(frozen=True, slots=True)
class DeduplicationResult:
    """Result of exact + MinHash LSH deduplication."""

    kept: list[DatasetRecord]
    exact_dropped: int
    near_dropped: int


@dataclass(frozen=True, slots=True)
class SplitBundle:
    """Zero-leakage train/dev/test splits grouped by `doc_group`."""

    train: list[DatasetRecord]
    dev: list[DatasetRecord]
    test: list[DatasetRecord]


def assess_quality(record: DatasetRecord) -> QualityScores:
    """Compute automated linguistic and alignment quality diagnostics for a record."""
    nah = normalize_text(record.nahuatl_text)
    other = normalize_text(record.other_text) if record.other_text is not None else None

    char_ratio: float | None = None
    spanish_overlap_ratio: float | None = None
    if other is not None and len(other) > 0:
        char_ratio = round(len(nah) / len(other), 4)
        nah_tokens = {t.lower() for t in _TOKEN_RE.findall(nah) if len(t) >= 3}
        other_tokens = {t.lower() for t in _TOKEN_RE.findall(other) if len(t) >= 3}
        if nah_tokens:
            spanish_overlap_ratio = round(len(nah_tokens & other_tokens) / len(nah_tokens), 4)
        else:
            spanish_overlap_ratio = 0.0

    has_illegal = bool(_LOWER_ILLEGAL_NATIVE_RE.search(nah))
    return QualityScores(
        char_ratio=char_ratio,
        chrf_roundtrip=record.quality.chrf_roundtrip,
        morph_valid_ratio=record.quality.morph_valid_ratio,
        spanish_overlap_ratio=spanish_overlap_ratio,
        has_illegal_native_chars=has_illegal,
        human_verified=record.quality.human_verified,
    )


def enrich_record(record: DatasetRecord) -> DatasetRecord:
    """Normalize text, infer orthography when unknown, and attach quality diagnostics."""
    norm_src = normalize_text(record.src_text)
    norm_tgt = normalize_text(record.tgt_text) if record.tgt_text is not None else None
    updated = record.model_copy(update={"src_text": norm_src, "tgt_text": norm_tgt})

    ortho = updated.orthography
    if ortho == Orthography.UNKNOWN:
        ortho = detect_orthography(updated.nahuatl_text).orthography

    scores = assess_quality(updated)
    return updated.model_copy(update={"orthography": ortho, "quality": scores})


def passes_quality_gate(
    record: DatasetRecord,
    config: QualityFilterConfig | None = None,
) -> bool:
    """Return True if a record passes basic length, ratio, and overlap sanity checks."""
    cfg = config or QualityFilterConfig()
    is_lexical = record.tier == Tier.LEXICAL_MORPH
    min_chars = cfg.min_lexical_nah_chars if is_lexical else cfg.min_nah_chars
    nah_len = len(record.nahuatl_text)
    if nah_len < min_chars or nah_len > cfg.max_nah_chars:
        return False
    if cfg.reject_ocr_garble and (
        has_ocr_garble(record.src_text)
        or (record.tgt_text is not None and has_ocr_garble(record.tgt_text))
    ):
        return False
    if record.quality.human_verified:
        return True
    min_ratio = cfg.lexical_min_char_ratio if is_lexical else cfg.min_char_ratio
    max_ratio = cfg.lexical_max_char_ratio if is_lexical else cfg.max_char_ratio
    if record.quality.char_ratio is not None and not (
        min_ratio <= record.quality.char_ratio <= max_ratio
    ):
        return False
    return not (
        record.quality.spanish_overlap_ratio is not None
        and record.quality.spanish_overlap_ratio > cfg.max_spanish_overlap
    )


def _record_priority(record: DatasetRecord) -> tuple[int, int, int, int, str]:
    """Higher tuple wins when deduplicating collisions across corpora."""
    return (
        _TIER_PRIORITY[record.tier],
        int(record.quality.human_verified),
        _LICENSE_PRIORITY[license_compatibility(record.license)],
        int(not record.is_synthetic),
        record.record_id,
    )


def _shingles(text: str, k: int = 4) -> set[str]:
    if len(text) <= k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def _make_minhash(text: str, num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    shingles = _shingles(text)
    if shingles:
        mh.update_batch([sh.encode("utf-8") for sh in shingles])
    return mh


def deduplicate_records(
    records: list[DatasetRecord],
    *,
    enable_near_dedup: bool = True,
    jaccard_threshold: float = 0.85,
    num_perm: int = 64,
    min_near_dedup_chars: int = 24,
) -> DeduplicationResult:
    """Deduplicate records across orthographies, keeping the highest-priority copy.

    Pass 1: Exact deduplication on cross-orthography `dedup_key(nahuatl_text)`
            (plus normalized `other_text` for parallel pairs).
    Pass 2: Optional MinHash LSH near-deduplication on normalized Nahuatl text.
    """
    ordered = sorted(records, key=_record_priority, reverse=True)

    seen_exact: set[tuple[str, str]] = set()
    after_exact: list[DatasetRecord] = []
    exact_dropped = 0

    for rec in ordered:
        nah_key = dedup_key(rec.nahuatl_text)
        other_key = normalize_text(rec.other_text).lower() if rec.other_text else ""
        key = (nah_key, other_key)
        if key in seen_exact:
            exact_dropped += 1
            continue
        seen_exact.add(key)
        after_exact.append(rec)

    if not enable_near_dedup:
        return DeduplicationResult(kept=after_exact, exact_dropped=exact_dropped, near_dropped=0)

    # Partition LSH buckets by language direction so trilingual pairs (e.g., es<->nhn
    # and en<->nhn sharing the same Nahuatl sentence) are never dropped against each other.
    lsh_by_pair: dict[tuple[str, str], MinHashLSH] = {}
    kept: list[DatasetRecord] = []
    near_dropped = 0

    for idx, rec in enumerate(after_exact):
        nah_key = dedup_key(rec.nahuatl_text)
        if len(nah_key) < min_near_dedup_chars:
            kept.append(rec)
            continue
        pair_key = (rec.src_lang.value, rec.tgt_lang.value if rec.tgt_lang else "")
        lsh = lsh_by_pair.get(pair_key)
        if lsh is None:
            lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
            lsh_by_pair[pair_key] = lsh
        mh = _make_minhash(nah_key, num_perm=num_perm)
        if lsh.query(mh):
            near_dropped += 1
            continue
        lsh.insert(f"r{idx}", mh)
        kept.append(rec)

    return DeduplicationResult(kept=kept, exact_dropped=exact_dropped, near_dropped=near_dropped)


def _group_bucket(doc_group: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{doc_group}".encode()).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(1 << 64)


def split_by_doc_group(
    records: list[DatasetRecord],
    *,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> SplitBundle:
    """Deterministically partition records into train/dev/test by `doc_group`.

    Guarantees:
    - All records in `Tier.EVAL_HOLDOUT` always go to `test`.
    - Every `doc_group` belongs exclusively to one split (zero document leakage).
    - Records whose normalized `dedup_key(nahuatl_text)` collides with `test` or `dev`
      are removed from `train` to prevent cross-document text leakage.
    """
    if not (0.0 <= dev_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and dev_ratio + test_ratio < 1.0):
        msg = "dev_ratio and test_ratio must be in [0, 1) and sum to < 1.0."
        raise ValueError(msg)

    grouped: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.doc_group].append(rec)

    train: list[DatasetRecord] = []
    dev: list[DatasetRecord] = []
    test: list[DatasetRecord] = []

    for doc_group in sorted(grouped):
        group_recs = grouped[doc_group]
        if any(r.tier == Tier.EVAL_HOLDOUT for r in group_recs):
            test.extend(group_recs)
            continue
        bucket = _group_bucket(doc_group, seed)
        if bucket < test_ratio:
            test.extend(group_recs)
        elif bucket < test_ratio + dev_ratio:
            dev.extend(group_recs)
        else:
            train.extend(group_recs)

    # Final safety barrier: strip any train record whose normalized Nahuatl key appears in dev/test
    protected_keys = {dedup_key(r.nahuatl_text) for r in (*dev, *test)}
    clean_train = [r for r in train if dedup_key(r.nahuatl_text) not in protected_keys]

    return SplitBundle(train=clean_train, dev=dev, test=test)
