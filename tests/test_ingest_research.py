"""Unit tests for local research-only ingestors (strictly excluded from Apache-2.0/Open-SA)."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.research_corpora import (
    ingest_americasnlp_train,
    ingest_crispin_tequitl_tsv,
    ingest_ebible_parallel,
)
from tlahtolli.schema import Domain, NahuatlVariant, ReleaseProfile, SpdxLicense


def test_ingest_ebible_parallel_skips_ranges_and_gates_to_research_only(tmp_path: Path) -> None:
    vref = tmp_path / "vref.txt"
    nah = tmp_path / "nhe.txt"
    es = tmp_path / "spa.txt"

    vref.write_text("MAT 1:1\nMAT 1:2\nJHN 1:1\n", encoding="utf-8")
    nah.write_text(
        "Nican pehua...\n<range>\nIpan pehualistli eltoya nopa Tlajtoli.\n", encoding="utf-8"
    )
    es.write_text(
        "Libro de la genealogía...\nAbraham engendró...\nEn el principio era el Verbo.\n",
        encoding="utf-8",
    )

    recs = ingest_ebible_parallel(nah, es, vref, variant=NahuatlVariant.NHE, edition_slug="nheBl")
    assert len(recs) == 2
    assert recs[0].doc_group == "ebible:nheBl:MAT"
    assert recs[1].doc_group == "ebible:nheBl:JHN"
    assert recs[0].domain == Domain.RELIGIOUS
    assert recs[0].license == SpdxLicense.CC_BY_NC_ND_4_0
    assert recs[0].allowed_in(ReleaseProfile.APACHE2) is False
    assert recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is False
    assert recs[0].allowed_in(ReleaseProfile.RESEARCH_ALL) is True


def test_ingest_crispin_and_americasnlp_stay_research_only(tmp_path: Path) -> None:
    tsv = tmp_path / "crispin.tsv"
    tsv.write_text(
        "Nahuatl Tequitl\nCrispin\n\tNahuatlahtolli\tCoyotlahtolli\tNotes\n"
        "\tTlazcamatiliztli\tAgradecimiento\t\n"
        "\tOnly nahuatl\t\t\n",
        encoding="utf-8",
    )
    crispin = ingest_crispin_tequitl_tsv(tsv)
    assert len(crispin) == 1
    assert crispin[0].variant == NahuatlVariant.NHE
    assert crispin[0].allowed_in(ReleaseProfile.APACHE2) is False
    assert crispin[0].allowed_in(ReleaseProfile.RESEARCH_ALL) is True

    es_f = tmp_path / "train.es"
    nah_f = tmp_path / "train.nah"
    es_f.write_text("Buenos días.\n", encoding="utf-8")
    nah_f.write_text("Cualli tonalli.\n", encoding="utf-8")
    anlp = ingest_americasnlp_train(es_f, nah_f)
    assert len(anlp) == 1
    assert anlp[0].allowed_in(ReleaseProfile.RESEARCH_ALL) is True
    assert anlp[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is False
