"""Unit tests for the Mozilla Common Voice CC0-1.0 TSV ingestor."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.common_voice import ingest_common_voice_dir
from tlahtolli.schema import LanguageCode, NahuatlVariant, SpdxLicense, Tier


def test_ingest_common_voice_deduplicates_across_tsvs(tmp_path: Path) -> None:
    (tmp_path / "validated_sentences.tsv").write_text(
        "sentence_id\tsentence\tsource\n"
        "id1\tXiuiqui xinechpaleui titlaahcocuisque.\tCreated by speaker\n"
        "id2\tTimotah.\tself\n",
        encoding="utf-8",
    )
    (tmp_path / "other.tsv").write_text(
        "client_id\tpath\tsentence_id\tsentence\n"
        "c1\ta.mp3\tid1\tXiuiqui xinechpaleui titlaahcocuisque.\n"
        "c1\tb.mp3\tid3\tSiquen yopeuque tiquite, uan amo ehco quiyouitl.\n",
        encoding="utf-8",
    )

    recs = ingest_common_voice_dir(tmp_path, "nhi")
    assert len(recs) == 3
    assert all(r.variant == NahuatlVariant.NHI for r in recs)
    assert all(r.license == SpdxLicense.CC0_1_0 for r in recs)
    assert all(r.tier == Tier.CPT_MONO for r in recs)
    assert all(r.src_lang == LanguageCode.NAH for r in recs)
    assert recs[0].source == "common_voice_nhi"
