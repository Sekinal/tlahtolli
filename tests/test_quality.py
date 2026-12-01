"""Unit and Hypothesis property tests for quality gates, dedup, and zero-leakage splits."""

from hypothesis import given
from hypothesis import strategies as st

from tlahtolli.orthography import dedup_key
from tlahtolli.quality import (
    deduplicate_records,
    enrich_record,
    has_ocr_garble,
    passes_quality_gate,
    split_by_doc_group,
)
from tlahtolli.schema import (
    DatasetRecord,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    QualityScores,
    SpdxLicense,
    Tier,
)


def _make_parallel(
    src: str,
    tgt: str,
    *,
    doc_group: str = "doc:1",
    tier: Tier = Tier.PARALLEL_SILVER,
    license_spdx: SpdxLicense = SpdxLicense.APACHE_2_0,
    human_verified: bool = False,
) -> DatasetRecord:
    return DatasetRecord(
        doc_group=doc_group,
        tier=tier,
        src_lang=LanguageCode.ES,
        tgt_lang=LanguageCode.NAH,
        src_text=src,
        tgt_text=tgt,
        variant=NahuatlVariant.NHE,
        orthography=Orthography.UNKNOWN,
        source="test_src",
        license=license_spdx,
        quality=QualityScores(human_verified=human_verified),
    )


def test_cross_orthography_dedup_keeps_higher_tier() -> None:
    silver = _make_parallel(
        "Buenos días amigo",
        "Cualli tonalli nocniuhtzin",
        tier=Tier.PARALLEL_SILVER,
        license_spdx=SpdxLicense.CC_BY_SA_4_0,
    )
    gold = _make_parallel(
        "Buenos días amigo",
        "Kwali tonali nokniwtsin",
        tier=Tier.PARALLEL_GOLD,
        license_spdx=SpdxLicense.APACHE_2_0,
        human_verified=True,
    )
    res = deduplicate_records([silver, gold])
    assert len(res.kept) == 1
    assert res.kept[0].tier == Tier.PARALLEL_GOLD
    assert res.exact_dropped == 1


def test_trilingual_pairs_sharing_nahuatl_are_both_preserved() -> None:
    es_rec = _make_parallel(
        "Todos los seres humanos nacen libres e iguales en dignidad y derechos.",
        "Nochi tlakamej uan siuamej kipiaj manoj kuali tlakatisej ipan tlaltikpak.",
    )
    en_rec = DatasetRecord(
        doc_group="doc:1",
        tier=Tier.PARALLEL_SILVER,
        src_lang=LanguageCode.EN,
        tgt_lang=LanguageCode.NAH,
        src_text="All human beings are born free and equal in dignity and rights.",
        tgt_text="Nochi tlakamej uan siuamej kipiaj manoj kuali tlakatisej ipan tlaltikpak.",
        variant=NahuatlVariant.NHN,
        source="udhr_un_nhn",
        license=SpdxLicense.PUBLIC_DOMAIN,
    )
    res = deduplicate_records([es_rec, en_rec], enable_near_dedup=True)
    assert len(res.kept) == 2
    assert res.near_dropped == 0


def test_quality_gate_rejects_spanish_copy_paste() -> None:
    bad = enrich_record(
        _make_parallel(
            "El perro corre por el campo verde todos los dias",
            "El perro corre por el campo verde todos los dias",
        )
    )
    assert bad.quality.spanish_overlap_ratio == 1.0
    assert passes_quality_gate(bad) is False


def test_has_ocr_garble_flags_scan_noise_and_allows_clean_nahuatl() -> None:
    assert has_ocr_garble("In £anio tlacatl <janio quitoa") is True
    assert has_ocr_garble("In 9an oncan conittoa12contenehua") is True
    assert has_ocr_garble("En ]os campos IIII de milpa") is True
    assert has_ocr_garble("Nikan\ufffd tlakatl") is True
    assert has_ocr_garble("Mā ximopanoltītzino, çan cualtzin in tlahtōlli Ꞌihuan īxtli.") is False
    assert has_ocr_garble("Article 12: Nochi tlakamej uan siuamej (2024).") is False

    bad_rec = enrich_record(_make_parallel("Los hombres dicen", "In £anio tlacatl quitoa"))
    assert passes_quality_gate(bad_rec) is False
    clean_rec = enrich_record(
        _make_parallel("Los hombres hablan bien", "In tlakamej kuali tlahtōaj")
    )
    assert passes_quality_gate(clean_rec) is True


@given(
    st.lists(
        st.tuples(
            st.sampled_from([f"book_{i}" for i in range(12)]),
            st.text(alphabet="aeiokwstlmnpxyh ", min_size=8, max_size=40),
            st.sampled_from([Tier.CPT_MONO, Tier.EVAL_HOLDOUT]),
        ),
        min_size=5,
        max_size=40,
    )
)
def test_split_by_doc_group_guarantees_zero_leakage(
    items: list[tuple[str, str, Tier]],
) -> None:
    records: list[DatasetRecord] = []
    for idx, (group, text, tier) in enumerate(items):
        cleaned = text.strip() or f"tlahtolli{idx}"
        if tier == Tier.EVAL_HOLDOUT:
            records.append(
                DatasetRecord(
                    doc_group=f"holdout_{group}",
                    tier=Tier.EVAL_HOLDOUT,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=f"Frase numero {idx}",
                    tgt_text=cleaned,
                    source="tlahtolli_eval",
                    license=SpdxLicense.APACHE_2_0,
                )
            )
        else:
            records.append(
                DatasetRecord(
                    doc_group=group,
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=cleaned,
                    source="common_voice_ncx",
                    license=SpdxLicense.CC0_1_0,
                )
            )

    bundle = split_by_doc_group(records, dev_ratio=0.15, test_ratio=0.15, seed=7)

    # 1. Zero doc_group overlap across train/dev/test
    train_groups = {r.doc_group for r in bundle.train}
    dev_groups = {r.doc_group for r in bundle.dev}
    test_groups = {r.doc_group for r in bundle.test}
    assert train_groups.isdisjoint(dev_groups)
    assert train_groups.isdisjoint(test_groups)
    assert dev_groups.isdisjoint(test_groups)

    # 2. EVAL_HOLDOUT never enters train or dev
    assert all(r.tier != Tier.EVAL_HOLDOUT for r in bundle.train)
    assert all(r.tier != Tier.EVAL_HOLDOUT for r in bundle.dev)

    # 3. Zero normalized Nahuatl text leakage from dev/test into train
    train_keys = {dedup_key(r.nahuatl_text) for r in bundle.train}
    eval_keys = {dedup_key(r.nahuatl_text) for r in (*bundle.dev, *bundle.test)}
    assert train_keys.isdisjoint(eval_keys)
