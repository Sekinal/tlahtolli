"""Tlahtolli: Publishable, variant-aware, Apache-2.0 Nahuatl translation corpus pipeline."""

from tlahtolli.orthography import (
    OrthographyReport,
    convert_orthography,
    dedup_key,
    detect_orthography,
    normalize_text,
)
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LicenseCompatibility,
    NahuatlVariant,
    Orthography,
    QualityScores,
    ReleaseProfile,
    SpdxLicense,
    Tier,
)

__all__ = [
    "DatasetRecord",
    "Domain",
    "LicenseCompatibility",
    "NahuatlVariant",
    "Orthography",
    "OrthographyReport",
    "QualityScores",
    "ReleaseProfile",
    "SpdxLicense",
    "Tier",
    "convert_orthography",
    "dedup_key",
    "detect_orthography",
    "normalize_text",
]
