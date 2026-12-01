"""Tests for canonical dataset schema and Apache-2.0 license gating."""

import pytest
from pydantic import ValidationError

from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    LicenseCompatibility,
    NahuatlVariant,
    Orthography,
    ReleaseProfile,
    SpdxLicense,
    Tier,
    is_allowed_in_profile,
    license_compatibility,
)


def test_parallel_record_requires_target_and_nahuatl() -> None:
    with pytest.raises(ValidationError, match="requires non-empty tgt_lang"):
        DatasetRecord(
            doc_group="g1",
            tier=Tier.PARALLEL_GOLD,
            src_lang=LanguageCode.ES,
            src_text="Buenos días",
            source="tlahtolli_gold",
            license=SpdxLicense.APACHE_2_0,
        )

    with pytest.raises(ValidationError, match="must be Nahuatl"):
        DatasetRecord(
            doc_group="g1",
            tier=Tier.PARALLEL_SILVER,
            src_lang=LanguageCode.ES,
            tgt_lang=LanguageCode.EN,
            src_text="Hola",
            tgt_text="Hello",
            source="tlahtolli_gold",
            license=SpdxLicense.APACHE_2_0,
        )


def test_deterministic_record_id_and_side_helpers() -> None:
    rec = DatasetRecord(
        doc_group="doc:1",
        tier=Tier.PARALLEL_GOLD,
        src_lang=LanguageCode.ES,
        tgt_lang=LanguageCode.NAH,
        src_text="Buen día",
        tgt_text="Kwali tonali",
        variant=NahuatlVariant.NHE,
        orthography=Orthography.INALI,
        domain=Domain.CONVERSATIONAL,
        source="tlahtolli_gold",
        license=SpdxLicense.APACHE_2_0,
    )
    assert len(rec.record_id) == 20
    assert rec.nahuatl_text == "Kwali tonali"
    assert rec.other_text == "Buen día"


@pytest.mark.parametrize(
    ("spdx", "expected_compat", "apache2_ok", "sa_ok"),
    [
        (SpdxLicense.APACHE_2_0, LicenseCompatibility.APACHE2_SAFE, True, True),
        (SpdxLicense.CC0_1_0, LicenseCompatibility.APACHE2_SAFE, True, True),
        (SpdxLicense.PUBLIC_DOMAIN, LicenseCompatibility.APACHE2_SAFE, True, True),
        (SpdxLicense.CC_BY_4_0, LicenseCompatibility.APACHE2_SAFE, True, True),
        (SpdxLicense.CC_BY_SA_4_0, LicenseCompatibility.SHARE_ALIKE, False, True),
        (SpdxLicense.CC_BY_NC_ND_4_0, LicenseCompatibility.RESEARCH_ONLY, False, False),
        (SpdxLicense.UNKNOWN, LicenseCompatibility.RESEARCH_ONLY, False, False),
    ],
)
def test_license_compatibility_matrix(
    spdx: SpdxLicense,
    expected_compat: LicenseCompatibility,
    apache2_ok: bool,
    sa_ok: bool,
) -> None:
    assert license_compatibility(spdx) == expected_compat
    assert is_allowed_in_profile(spdx, ReleaseProfile.APACHE2) is apache2_ok
    assert is_allowed_in_profile(spdx, ReleaseProfile.OPEN_SHARE_ALIKE) is sa_ok
    assert is_allowed_in_profile(spdx, ReleaseProfile.RESEARCH_ALL) is True
