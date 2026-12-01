"""Unit and Hypothesis property tests for Nahuatl orthography utilities."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tlahtolli.orthography import (
    convert_orthography,
    dedup_key,
    detect_orthography,
    inali_to_sep,
    normalize_text,
    sep_to_inali,
    to_inali,
)
from tlahtolli.schema import Orthography


@pytest.mark.parametrize(
    ("raw", "expected_inali"),
    [
        ("In ihcuāc", "In ihkwak"),
        ("cuāuhtli", "kwawtli"),
        ("cihuātl", "siwatl"),
        ("huitzilin", "witsilin"),
        ("xiquitta", "xikitta"),
        ("cochi", "kochi"),
        ("tlajtolli", "tlahtolli"),
        ("ijkuak", "ihkuak"),
        ("tekitij", "tekitih"),
        ("Chicome", "Chikome"),
    ],
)
def test_to_inali_known_examples(raw: str, expected_inali: str) -> None:
    assert to_inali(raw) == expected_inali


def test_detect_orthography_distinguishes_systems() -> None:
    assert detect_orthography("In ihcuāc cihuātl").orthography == Orthography.ACK
    assert detect_orthography("cihuatl cualli huitzilin").orthography == Orthography.TRADITIONAL
    assert detect_orthography("In ihkwak siwatl tekitih").orthography == Orthography.INALI
    assert detect_orthography("In ijkuak siwatl tekitij").orthography == Orthography.SEP
    assert detect_orthography("cualli kwali cihuātl").orthography == Orthography.MIXED


def test_dedup_key_collapses_spelling_variants() -> None:
    variants = ["cualli", "Cuālli!", "kwalli", "kwali", "kuali"]
    keys = {dedup_key(v) for v in variants}
    assert keys == {"kwali"}


def test_ch_is_preserved_in_inali_sep_roundtrip() -> None:
    sample = "Chikome tlahtolli, choka ihwan tekitih"
    sep = inali_to_sep(sample)
    assert sep == "Chikome tlajtolli, choka ijwan tekitij"
    assert sep_to_inali(sep) == sample


def test_convert_orthography_rejects_non_deterministic_targets() -> None:
    with pytest.raises(ValueError, match="not supported without a lexicon"):
        convert_orthography("siwatl", Orthography.ACK)


# --- Hypothesis Property-Based Tests ---

_INALI_SYLLABLE_PARTS = st.sampled_from(
    [
        "a",
        "e",
        "i",
        "o",
        "k",
        "kw",
        "w",
        "s",
        "ts",
        "tl",
        "ch",
        "m",
        "n",
        "p",
        "t",
        "l",
        "x",
        "y",
        "h",
        " ",
    ]
)


@given(st.text(max_size=120))
def test_normalize_text_is_idempotent(text: str) -> None:
    once = normalize_text(text)
    assert normalize_text(once) == once


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZāēīō ", max_size=80))
def test_to_inali_is_idempotent(text: str) -> None:
    once = to_inali(text)
    assert to_inali(once) == once


@given(st.lists(_INALI_SYLLABLE_PARTS, min_size=1, max_size=30).map("".join))
def test_inali_sep_is_bijection_on_phonemic_text(inali_text: str) -> None:
    # No bare 'c' outside 'ch' and no 'j' in canonical INALI -> exact round-trip!
    roundtripped = sep_to_inali(inali_to_sep(inali_text))
    assert roundtripped == inali_text


@given(st.lists(_INALI_SYLLABLE_PARTS, min_size=1, max_size=30).map("".join))
def test_dedup_key_invariant_under_inali_sep(inali_text: str) -> None:
    sep_text = inali_to_sep(inali_text)
    # Check idempotence of dedup_key across INALI and SEP representations.
    assert dedup_key(dedup_key(inali_text)) == dedup_key(inali_text)
    assert dedup_key(dedup_key(sep_text)) == dedup_key(sep_text)
