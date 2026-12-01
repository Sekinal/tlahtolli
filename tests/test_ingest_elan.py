"""Tests for ELAN `.eaf` XML speech translation ingestor (`OpenSLR #92`)."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

from tlahtolli.ingest.elan import ingest_elan_tgz, parse_elan_xml
from tlahtolli.schema import (
    LanguageCode,
    NahuatlVariant,
    ReleaseProfile,
    SpdxLicense,
    Tier,
)

_SAMPLE_EAF = b"""<?xml version="1.0" encoding="UTF-8"?>
<ANNOTATION_DOCUMENT>
  <TIER TIER_ID="Ruben Macario">
    <ANNOTATION>
      <ALIGNABLE_ANNOTATION ANNOTATION_ID="a1" TIME_SLOT_REF1="ts1" TIME_SLOT_REF2="ts2">
        <ANNOTATION_VALUE>*Kema, nikmati ka:ni onkak in xiwit.**</ANNOTATION_VALUE>
      </ALIGNABLE_ANNOTATION>
    </ANNOTATION>
    <ANNOTATION>
      <ALIGNABLE_ANNOTATION ANNOTATION_ID="a2" TIME_SLOT_REF1="ts3" TIME_SLOT_REF2="ts4">
        <ANNOTATION_VALUE>Bueno</ANNOTATION_VALUE>
      </ALIGNABLE_ANNOTATION>
    </ANNOTATION>
  </TIER>
  <TIER TIER_ID="RMM Traduccion" PARENT_REF="Ruben Macario">
    <ANNOTATION>
      <REF_ANNOTATION ANNOTATION_ID="a10" ANNOTATION_REF="a1">
        <ANNOTATION_VALUE>Si, se donde hay esa hierba [risas].</ANNOTATION_VALUE>
      </REF_ANNOTATION>
    </ANNOTATION>
    <ANNOTATION>
      <REF_ANNOTATION ANNOTATION_ID="a11" ANNOTATION_REF="a2">
        <ANNOTATION_VALUE>Bueno</ANNOTATION_VALUE>
      </REF_ANNOTATION>
    </ANNOTATION>
  </TIER>
</ANNOTATION_DOCUMENT>
"""


def test_parse_elan_xml_joins_ref_annotations_and_cleans_markers() -> None:
    records = parse_elan_xml(
        _SAMPLE_EAF,
        recording_id="Tzina_Botan_001",
        source="openslr92_highland_puebla_eaf",
        variant=NahuatlVariant.AZZ,
        attribution="Amith (OpenSLR #92)",
    )
    # Identical loanword "Bueno" / "Bueno" is skipped; first utterance is kept & cleaned
    assert len(records) == 1
    rec = records[0]
    assert rec.tier == Tier.PARALLEL_SILVER
    assert rec.src_lang == LanguageCode.ES
    assert rec.tgt_lang == LanguageCode.NAH
    assert rec.src_text == "Si, se donde hay esa hierba ."
    assert rec.tgt_text == "Kema, nikmati ka:ni onkak in xiwit."
    assert rec.variant == NahuatlVariant.AZZ
    assert rec.license == SpdxLicense.CC_BY_NC_SA_4_0
    assert not rec.allowed_in(ReleaseProfile.APACHE2)
    assert not rec.allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE)
    assert rec.allowed_in(ReleaseProfile.RESEARCH_ALL)


def test_ingest_elan_tgz_streams_archive(tmp_path: Path) -> None:
    tgz = tmp_path / "sample.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        info = tarfile.TarInfo(name="Highland-Puebla/rec_01.eaf")
        info.size = len(_SAMPLE_EAF)
        tf.addfile(info, io.BytesIO(_SAMPLE_EAF))

    records = ingest_elan_tgz(tgz)
    assert len(records) == 1
    assert records[0].doc_group == "openslr92_highland_puebla_eaf:rec_01"
