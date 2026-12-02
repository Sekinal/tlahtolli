"""End-to-end tests for the Tlahtolli publishable dataset build pipeline."""

from pathlib import Path

import orjson
import polars as pl

from tlahtolli.pipeline import BuildConfig, build_dataset
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    QualityScores,
    ReleaseProfile,
    SpdxLicense,
    Tier,
)


def test_apache2_build_filters_non_permissive_and_exports_parquet(tmp_path: Path) -> None:
    distinct_pairs = [
        ("Buenos días, ¿cómo amaneciste hoy?", "Kwali tonali, kenijkatsa timetski aman?"),
        ("El águila vuela alto sobre el cerro.", "In kwahtli patlani wehkapan ipan tepetl."),
        ("Los niños juegan cerca del río limpio.", "In konemeh mawiltiah nechka chipawak atoyatl."),
        ("Vamos a sembrar maíz antes de la lluvia.", "Titokaskeh tlayoli achto tlen kiawitl."),
        (
            "Mi abuela cuenta historias por la noche.",
            "Nosihtsin tepowilia tlahtolmeh ipan yowalli.",
        ),
        (
            "Necesitamos agua fresca para cocinar frijoles.",
            "Tiknekih sesek atl para tikchihchiwaskeh etl.",
        ),
    ]
    records = [
        DatasetRecord(
            doc_group=f"gold:{i}",
            tier=Tier.PARALLEL_GOLD,
            src_lang=LanguageCode.ES,
            tgt_lang=LanguageCode.NAH,
            src_text=es,
            tgt_text=nah,
            variant=NahuatlVariant.NHE,
            orthography=Orthography.INALI,
            domain=Domain.CONVERSATIONAL,
            source="tlahtolli_gold",
            attribution="Tlahtolli Contributors (Apache-2.0)",
            license=SpdxLicense.APACHE_2_0,
            quality=QualityScores(human_verified=True),
        )
        for i, (es, nah) in enumerate(distinct_pairs)
    ]
    # Add a cross-orthography duplicate of record 0 -> must be dropped by dedup
    records.append(
        DatasetRecord(
            doc_group="gold:dup",
            tier=Tier.PARALLEL_SILVER,
            src_lang=LanguageCode.ES,
            tgt_lang=LanguageCode.NAH,
            src_text="Buenos días, ¿cómo amaneciste hoy?",
            tgt_text="Cualli tonalli, quenijkatsa timetski aman?",
            variant=NahuatlVariant.NHE,
            source="tatoeba_nah",
            attribution="Tatoeba Contributors (CC-BY-2.0-FR)",
            license=SpdxLicense.CC_BY_2_0_FR,
        )
    )
    # Add CC-BY-SA and CC-BY-NC-ND records that MUST be excluded from Apache-2.0 release
    records.extend(
        [
            DatasetRecord(
                doc_group="wiki:1",
                tier=Tier.CPT_MONO,
                src_lang=LanguageCode.NAH,
                src_text="Nawatlahtolli se weyi tlahtolli tlen Mexihko.",
                source="wikipedia_nah",
                license=SpdxLicense.CC_BY_SA_4_0,
            ),
            DatasetRecord(
                doc_group="ebible:1",
                tier=Tier.PARALLEL_SILVER,
                src_lang=LanguageCode.ES,
                tgt_lang=LanguageCode.NAH,
                src_text="En el principio era el verbo.",
                tgt_text="Ipan pewayotl itstoya in tlahtolli.",
                source="ebible_nah_variants",
                license=SpdxLicense.CC_BY_NC_ND_4_0,
            ),
        ]
    )

    out_dir = tmp_path / "release_apache2"
    report = build_dataset(
        records,
        output_dir=out_dir,
        config=BuildConfig(profile=ReleaseProfile.APACHE2, dev_ratio=0.2, test_ratio=0.2, seed=42),
    )

    assert report.input_count == 9
    assert report.license_dropped == 2
    assert report.exact_dedup_dropped == 1
    assert report.train_count + report.dev_count + report.test_count == 6

    # Verify Parquet outputs are valid and contain ONLY Apache-2.0 records
    frames = [
        pl.read_parquet(out_dir / "data" / split)
        for split in ("train.parquet", "dev.parquet", "test.parquet")
    ]
    combined = pl.concat(frames)
    assert combined.height == 6
    assert set(combined["license"].to_list()) == {"Apache-2.0"}

    # Verify manifest and HuggingFace Dataset Card
    manifest = orjson.loads(report.manifest_path.read_bytes())
    assert manifest["profile"] == "apache2"
    assert manifest["license_dropped"] == 2
    card = report.card_path.read_text(encoding="utf-8")
    assert "license: apache-2.0" in card
    assert "Tlahtolli Contributors (Apache-2.0)" in card


def test_build_dataset_excludes_external_eval_holdout(tmp_path: Path) -> None:
    holdout_dir = tmp_path / "eval_holdout" / "americasnlp2021"
    holdout_dir.mkdir(parents=True)
    (holdout_dir / "dev.nah").write_text(
        "Kwali tonali, kenijkatsa timetski aman ipan altepetl?\n", encoding="utf-8"
    )
    records = [
        DatasetRecord(
            doc_group="g1",
            tier=Tier.CPT_MONO,
            src_lang=LanguageCode.NAH,
            src_text="Cualli tonalli, quenijkatsa timetski aman ipan altepetl?",
            variant=NahuatlVariant.NHE,
            source="test_src",
            license=SpdxLicense.APACHE_2_0,
        ),
        DatasetRecord(
            doc_group="g2",
            tier=Tier.CPT_MONO,
            src_lang=LanguageCode.NAH,
            src_text="Titokaskeh tlayoli achto tlen kiawitl ipan toaltepew.",
            variant=NahuatlVariant.NHE,
            source="test_src",
            license=SpdxLicense.APACHE_2_0,
        ),
    ]
    rep = build_dataset(
        records,
        output_dir=tmp_path / "out",
        config=BuildConfig(
            profile=ReleaseProfile.APACHE2,
            exclude_holdout_dir=tmp_path / "eval_holdout",
        ),
    )
    assert rep.holdout_dropped == 1
    assert rep.train_count + rep.dev_count + rep.test_count == 1
