"""Unit tests for the Universal Dependencies CoNLL-U Nahuatl treebank ingestor."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.ud_treebank import parse_conllu_treebank
from tlahtolli.schema import LanguageCode, NahuatlVariant, ReleaseProfile, SpdxLicense, Tier


def test_parse_conllu_treebank_extracts_parallel_and_morph_gloss(tmp_path: Path) -> None:
    sample = """# sent_id = ALIMG:998
# text = ¡Xipeua xitiquiti!
# text[spa] = ¡Empieza a trabajar!
1\t¡\t¡\tPUNCT\t_\t_\t2\tpunct\t_\tSpaceAfter=No
2\tXipeua\tpeua\tVERB\t_\tMood=Opt\t0\troot\t_\t_
3\txitiquiti\ttiquiti\tVERB\t_\tMood=Opt|Person[subj]=2\t2\tparataxis\t_\tSpaceAfter=No
4\t!\t!\tPUNCT\t_\t_\t2\tpunct\t_\tSpaceAfter=No

# sent_id = mono:1
# text = Kuali etok!
1\tKuali\tkuali\tADV\t_\t_\t0\troot\t_\t_
2\tetok\tetok\tAUX\t_\tNumber[subj]=Sing\t1\tcop\t_\t_
"""
    p = tmp_path / "sample.conllu"
    p.write_text(sample, encoding="utf-8")

    recs = parse_conllu_treebank(
        p,
        source="ud_nhi_mesotree",
        variant=NahuatlVariant.NHI,
        attribution="UD MesoTree (CC-BY-SA-4.0)",
    )
    assert len(recs) == 2

    par = recs[0]
    assert par.tier == Tier.PARALLEL_SILVER
    assert par.src_lang == LanguageCode.ES
    assert par.tgt_lang == LanguageCode.NAH
    assert par.src_text == "¡Empieza a trabajar!"
    assert par.tgt_text == "¡Xipeua xitiquiti!"
    assert par.license == SpdxLicense.CC_BY_SA_4_0
    assert par.allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is True
    assert par.allowed_in(ReleaseProfile.APACHE2) is False
    assert par.morph_gloss is not None
    assert "xitiquiti[tiquiti:VERB|Mood=Opt|Person[subj]=2]" in par.morph_gloss

    mono = recs[1]
    assert mono.tier == Tier.CPT_MONO
    assert mono.src_text == "Kuali etok!"
    assert mono.doc_group == "ud_nhi_mesotree:mono"


def test_parse_conllu_treebank_prefer_norm_uses_normalized_floco_text(tmp_path: Path) -> None:
    sample = """# sent_id = Book_12:1
# text = Injc matlactetl omume amoxtli, itechpa tlatoa.
# text[norm] = Inic matlactetl omome amoxtli, itechpa tlatoa.
1\tInjc\tinic\tSCONJ\t_\t_\t_\t_\t_\tNorm=Inic
2\tamoxtli\tamoxtli\tNOUN\t_\tState=Abs\t_\t_\t_\t_
"""
    p = tmp_path / "floco.conllu"
    p.write_text(sample, encoding="utf-8")

    recs = parse_conllu_treebank(
        p,
        source="ud_nci_floco",
        variant=NahuatlVariant.NCI,
        attribution="FloCo (research only)",
        license_spdx=SpdxLicense.UNKNOWN,
        prefer_norm=True,
    )
    assert len(recs) == 1
    assert recs[0].src_text == "Inic matlactetl omome amoxtli, itechpa tlatoa."
    assert recs[0].allowed_in(ReleaseProfile.OPEN_SHARE_ALIKE) is False
    assert recs[0].allowed_in(ReleaseProfile.RESEARCH_ALL) is True
