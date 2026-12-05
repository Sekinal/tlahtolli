"""Canonical data schema and Apache-2.0 license compatibility gates for Tlahtolli."""

from __future__ import annotations

import hashlib
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Tier(StrEnum):
    """Training stage tier for a dataset record."""

    CPT_MONO = "cpt_mono"
    LEXICAL_MORPH = "lexical_morph"
    PARALLEL_SILVER = "parallel_silver"
    PARALLEL_GOLD = "parallel_gold"
    EVAL_HOLDOUT = "eval_holdout"


class LanguageCode(StrEnum):
    """High-level language codes supported in Tlahtolli."""

    NAH = "nah"
    ES = "es"
    EN = "en"
    FR = "fr"
    LA = "la"


class NahuatlVariant(StrEnum):
    """ISO 639-3 Nahuatl variant codes (never silently conflate dialects)."""

    NHE = "nhe"  # Eastern Huasteca Nahuatl
    NHW = "nhw"  # Western Huasteca Nahuatl
    NCH = "nch"  # Central Huasteca Nahuatl
    NCI = "nci"  # Classical Nahuatl
    NGU = "ngu"  # Guerrero Nahuatl
    AZZ = "azz"  # Highland Puebla Nahuatl
    NCJ = "ncj"  # Northern Puebla Nahuatl
    NCX = "ncx"  # Central Puebla Nahuatl
    NHI = "nhi"  # Zacatlán-Ahuacatlán-Tepetzintla Nahuatl
    NPL = "npl"  # Southeastern Puebla Nahuatl
    NHG = "nhg"  # Tetelcingo Nahuatl
    NHM = "nhm"  # Morelos Nahuatl
    NHN = "nhn"  # Central Nahuatl
    NHY = "nhy"  # Northern Oaxaca Nahuatl
    NLN = "nln"  # Durango Nahuatl
    NHQ = "nhq"  # Huaxcaleca Nahuatl
    NLV = "nlv"  # Orizaba Nahuatl
    NHX = "nhx"  # Isthmus-Mecayapan Nahuatl
    NHC = "nhc"  # Tabasco Nahuatl
    NCL = "ncl"  # Michoacán Nahuatl
    NHV = "nhv"  # Temascaltepec Nahuatl
    NUZ = "nuz"  # Tlamacazapa Nahuatl
    NHT = "nht"  # Ometepec Nahuatl
    NHP = "nhp"  # Isthmus-Pajapan Nahuatl
    NSU = "nsu"  # Sierra Negra Nahuatl
    NHK = "nhk"  # Isthmus-Cosoleacaque Nahuatl
    NAZ = "naz"  # Coatepec Nahuatl
    AZD = "azd"  # Eastern Durango Nahuatl
    AZN = "azn"  # Western Durango Nahuatl
    PPL = "ppl"  # Pipil / Nawat (El Salvador, sister Nahuan language)
    UNKNOWN = "unknown"


class Orthography(StrEnum):
    """Nahuatl orthographic system."""

    INALI = "inali"  # Modern phonemic: k, kw, w, s, ts, tl, h (saltillo)
    SEP = "sep"  # Modern school phonemic: k, kw, w/u, s, ts, tl, j (saltillo)
    ACK = "ack"  # Neoclassical / IDIEZ / Carochi: c/qu, hu/uh, tz, h (+ macrons)
    TRADITIONAL = "traditional"  # Colonial / Spanish-based / folk spelling
    MIXED = "mixed"  # Contains conflicting orthographic conventions
    UNKNOWN = "unknown"


class Domain(StrEnum):
    """Text domain for balanced sampling and style control."""

    CONVERSATIONAL = "conversational"
    LITERARY = "literary"
    HISTORICAL = "historical"
    EDUCATIONAL = "educational"
    CIVIC = "civic"
    NEWS = "news"
    DICTIONARY = "dictionary"
    MORPHOLOGY = "morphology"
    RELIGIOUS = "religious"
    ENCYCLOPEDIC = "encyclopedic"
    UNKNOWN = "unknown"


class SpdxLicense(StrEnum):
    """Explicit per-record SPDX license identifier."""

    CC0_1_0 = "CC0-1.0"
    PUBLIC_DOMAIN = "Public-Domain"
    APACHE_2_0 = "Apache-2.0"
    MIT = "MIT"
    BSD_3_CLAUSE = "BSD-3-Clause"
    CC_BY_4_0 = "CC-BY-4.0"
    CC_BY_3_0 = "CC-BY-3.0"
    CC_BY_2_0_FR = "CC-BY-2.0-FR"
    CC_BY_SA_4_0 = "CC-BY-SA-4.0"
    CC_BY_SA_3_0 = "CC-BY-SA-3.0"
    MPL_2_0 = "MPL-2.0"
    CC_BY_NC_4_0 = "CC-BY-NC-4.0"
    CC_BY_ND_4_0 = "CC-BY-ND-4.0"
    CC_BY_NC_SA_4_0 = "CC-BY-NC-SA-4.0"
    CC_BY_NC_ND_4_0 = "CC-BY-NC-ND-4.0"
    UNKNOWN = "NOASSERTION"


class LicenseCompatibility(StrEnum):
    """Redistribution compatibility tier relative to an Apache-2.0 dataset release."""

    APACHE2_SAFE = "apache2_safe"  # Permissive / PD / CC-BY (with attribution in NOTICE)
    SHARE_ALIKE = "share_alike"  # CC-BY-SA (must ship in separate SA split, not Apache-2.0)
    RESEARCH_ONLY = "research_only"  # NC/ND/NOASSERTION (local research only, never published)


class ReleaseProfile(StrEnum):
    """Release filter profile controlling which licenses may enter a built export."""

    APACHE2 = "apache2"  # Strictly Apache-2.0 compatible sources only
    OPEN_SHARE_ALIKE = "open_share_alike"  # Apache-2.0 safe + CC-BY-SA (commercial OK, SA required)
    RESEARCH_ALL = "research_all"  # All local sources including NC/unverified (never publish)


_LICENSE_COMPAT_MAP: dict[SpdxLicense, LicenseCompatibility] = {
    SpdxLicense.CC0_1_0: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.PUBLIC_DOMAIN: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.APACHE_2_0: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.MIT: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.BSD_3_CLAUSE: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.CC_BY_4_0: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.CC_BY_3_0: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.CC_BY_2_0_FR: LicenseCompatibility.APACHE2_SAFE,
    SpdxLicense.CC_BY_SA_4_0: LicenseCompatibility.SHARE_ALIKE,
    SpdxLicense.CC_BY_SA_3_0: LicenseCompatibility.SHARE_ALIKE,
    SpdxLicense.MPL_2_0: LicenseCompatibility.SHARE_ALIKE,
    SpdxLicense.CC_BY_NC_4_0: LicenseCompatibility.RESEARCH_ONLY,
    SpdxLicense.CC_BY_ND_4_0: LicenseCompatibility.RESEARCH_ONLY,
    SpdxLicense.CC_BY_NC_SA_4_0: LicenseCompatibility.RESEARCH_ONLY,
    SpdxLicense.CC_BY_NC_ND_4_0: LicenseCompatibility.RESEARCH_ONLY,
    SpdxLicense.UNKNOWN: LicenseCompatibility.RESEARCH_ONLY,
}


def license_compatibility(spdx: SpdxLicense) -> LicenseCompatibility:
    """Return redistribution compatibility tier for an SPDX license."""
    return _LICENSE_COMPAT_MAP[spdx]


def is_allowed_in_profile(spdx: SpdxLicense, profile: ReleaseProfile) -> bool:
    """Return True if a record with `spdx` may be included in `profile`."""
    compat = license_compatibility(spdx)
    if profile == ReleaseProfile.APACHE2:
        return compat == LicenseCompatibility.APACHE2_SAFE
    if profile == ReleaseProfile.OPEN_SHARE_ALIKE:
        return compat in (LicenseCompatibility.APACHE2_SAFE, LicenseCompatibility.SHARE_ALIKE)
    return True


class QualityScores(BaseModel):
    """Automated and human verification metadata attached to a record."""

    model_config = ConfigDict(extra="forbid")

    char_ratio: float | None = Field(default=None, ge=0.0)
    chrf_roundtrip: float | None = Field(default=None, ge=0.0, le=100.0)
    morph_valid_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    spanish_overlap_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    has_illegal_native_chars: bool = False
    human_verified: bool = False


class DatasetRecord(BaseModel):
    """Canonical record for every monolingual, parallel, or lexical item in Tlahtolli."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default="", description="Deterministic SHA-256 prefix ID.")
    doc_group: str = Field(
        min_length=1,
        description="Document/source group key used for zero-leakage train/dev/test splits.",
    )
    tier: Tier
    src_lang: LanguageCode
    tgt_lang: LanguageCode | None = None
    src_text: str = Field(min_length=1)
    tgt_text: str | None = None
    variant: NahuatlVariant = NahuatlVariant.UNKNOWN
    orthography: Orthography = Orthography.UNKNOWN
    domain: Domain = Domain.UNKNOWN
    source: str = Field(min_length=1, description="Registry source slug.")
    attribution: str = Field(
        default="",
        description="Upstream attribution string propagated to NOTICE / dataset card.",
    )
    license: SpdxLicense = SpdxLicense.UNKNOWN
    is_synthetic: bool = False
    morph_gloss: str | None = Field(
        default=None,
        description="Optional interlinear morphological breakdown (e.g., ni-mits-tlasohtla).",
    )
    quality: QualityScores = Field(default_factory=QualityScores)

    @model_validator(mode="after")
    def _validate_structure_and_id(self) -> DatasetRecord:
        if self.tier in (Tier.PARALLEL_SILVER, Tier.PARALLEL_GOLD, Tier.EVAL_HOLDOUT):
            if self.tgt_lang is None or self.tgt_text is None or not self.tgt_text.strip():
                msg = f"Tier {self.tier.value!r} requires non-empty tgt_lang and tgt_text."
                raise ValueError(msg)
            if self.src_lang == self.tgt_lang:
                msg = "Parallel records must have distinct src_lang and tgt_lang."
                raise ValueError(msg)
            if LanguageCode.NAH not in (self.src_lang, self.tgt_lang):
                msg = "At least one side of a parallel record must be Nahuatl ('nah')."
                raise ValueError(msg)
        elif self.tier == Tier.CPT_MONO and self.src_lang != LanguageCode.NAH:
            msg = "Monolingual CPT records in this corpus must have src_lang='nah'."
            raise ValueError(msg)

        if not self.record_id:
            payload = (
                f"{self.source}|{self.variant.value}|{self.src_lang.value}|"
                f"{self.tgt_lang.value if self.tgt_lang else ''}|"
                f"{self.src_text}|{self.tgt_text or ''}"
            )
            self.record_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
        return self

    @property
    def nahuatl_text(self) -> str:
        """Return whichever side of the record contains Nahuatl text."""
        if self.src_lang == LanguageCode.NAH:
            return self.src_text
        if self.tgt_lang == LanguageCode.NAH and self.tgt_text is not None:
            return self.tgt_text
        msg = "Record does not contain a Nahuatl text side."
        raise ValueError(msg)

    @property
    def other_text(self) -> str | None:
        """Return the non-Nahuatl side of a parallel record, or None if monolingual."""
        if self.src_lang != LanguageCode.NAH:
            return self.src_text
        return self.tgt_text

    def allowed_in(self, profile: ReleaseProfile) -> bool:
        """Return True if this record passes the license gate for `profile`."""
        return is_allowed_in_profile(self.license, profile)
