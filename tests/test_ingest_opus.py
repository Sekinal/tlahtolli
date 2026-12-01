"""Unit tests for OPUS Moses and XCES parallel corpus ingestors."""

from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

from tlahtolli.ingest.opus import ingest_opus_moses_zip, ingest_opus_xces
from tlahtolli.schema import LanguageCode, NahuatlVariant, ReleaseProfile, SpdxLicense


def test_ingest_opus_moses_zip_filters_untranslated_copies(tmp_path: Path) -> None:
    zpath = tmp_path / "wiki.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("wikimedia.es-nah.es", "Montaña\nFirefox\nAgua limpia\n")
        zf.writestr("wikimedia.es-nah.nah", "Tepetl\nFirefox\nAtl chipahuac\n")

    recs = ingest_opus_moses_zip(
        zpath,
        ref_ext="es",
        nah_ext="nah",
        ref_lang=LanguageCode.ES,
        variant=NahuatlVariant.UNKNOWN,
        source="opus_wikimedia",
        attribution="OPUS Wikimedia (CC-BY-SA-4.0)",
        license_spdx=SpdxLicense.CC_BY_SA_4_0,
    )
    assert len(recs) == 2
    assert recs[0].src_text == "Montaña"
    assert recs[0].tgt_text == "Tepetl"
    assert recs[1].tgt_text == "Atl chipahuac"


def test_ingest_opus_xces_aligns_and_filters_fluent_brand_only(tmp_path: Path) -> None:
    from_zip = tmp_path / "azz.zip"
    to_zip = tmp_path / "es.zip"
    align_gz = tmp_path / "azz-es.xml.gz"

    with zipfile.ZipFile(from_zip, "w") as zf:
        zf.writestr(
            "Mozilla-I10n/raw/azz/doc.xml",
            '<text><s id="1">{ -brand-name }</s><s id="2">Kuali tonal</s></text>',
        )
    with zipfile.ZipFile(to_zip, "w") as zf:
        zf.writestr(
            "Mozilla-I10n/raw/es/doc.xml",
            '<text><s id="10">{ -brand-name }</s><s id="11">Buen día</s></text>',
        )
    align_xml = (
        '<cesAlign><linkGrp fromDoc="azz/doc.xml.gz" toDoc="es/doc.xml.gz">'
        '<link xtargets="1;10"/><link xtargets="2;11"/>'
        "</linkGrp></cesAlign>"
    )
    align_gz.write_bytes(gzip.compress(align_xml.encode("utf-8")))

    recs = ingest_opus_xces(
        align_gz,
        from_zip=from_zip,
        to_zip=to_zip,
        nah_is_from=True,
        ref_lang=LanguageCode.ES,
        variant=NahuatlVariant.AZZ,
        source="opus_mozilla_l10n",
        attribution="Mozilla L10n via OPUS (MPL-2.0)",
        license_spdx=SpdxLicense.MPL_2_0,
    )
    assert len(recs) == 1
    assert recs[0].src_text == "Buen día"
    assert recs[0].tgt_text == "Kuali tonal"
    assert recs[0].variant == NahuatlVariant.AZZ
    assert recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is True
    assert recs[0].allowed_in(ReleaseProfile.APACHE2) is False
