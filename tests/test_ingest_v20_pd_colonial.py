"""Unit tests for Tlahtolli v2.0 Public-Domain colonial VLM OCR parsers (1550–1642)."""

from __future__ import annotations

from pathlib import Path

from tlahtolli.ingest.v20_pd_colonial import (
    parse_avila_1717_platicas_traces,
    parse_biondelli_1858_evangeliarium_traces,
    parse_boas_1917_pochutla_traces,
    parse_colonial_pd_traces,
)
from tlahtolli.ocr_traces import OcrTraceRecord
from tlahtolli.schema import Domain, LanguageCode, NahuatlVariant, Orthography, SpdxLicense, Tier


def _write_traces(path: Path, pages: list[tuple[int, str]]) -> None:
    lines: list[str] = []
    for page_num, md in pages:
        tr = OcrTraceRecord(
            trace_id=f"test_p{page_num}",
            source="test_colonial_pd",
            source_pdf="test.pdf",
            page_number=page_num,
            image_relpath=f"p{page_num:04d}.png",
            image_sha256="0" * 64,
            dpi=150,
            teacher_model="gpt-6.2-sol",
            prompt_version="v1",
            raw_markdown=md,
            variant=NahuatlVariant.NCI,
            orthography=Orthography.TRADITIONAL,
            license=SpdxLicense.PUBLIC_DOMAIN,
            attribution="Test Public Domain imprint.",
        )
        lines.append(tr.model_dump_json())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_colonial_columns_aligns_two_column_doctrina(tmp_path: Path) -> None:
    traces_p = tmp_path / "dominicos.jsonl"
    md = (
        "Articulo de la diuinidad. fo. lij\n\n"
        "### Columna izquierda\n\n"
        "Por tanto mis muy amados hijos quando tuuieredes de algo necessidad, "
        "a solo este gran rey y Señor nuestro lo aueys de pedir, porque el solo "
        "es el que os crio y da todo quanto aueys menester.\n\n"
        "### Columna derecha\n\n"
        "Yehica notlaçotlane yn icoac ytla amotechmonequiz, ca çan ycel tzin "
        "in to uey tlatocauh in Dios anquitlanilizque, ca uel yeuatl amechyo-\n"
        "cux yuan amechmomaquilia yn ixquich in amotechmonequi.\n\n"
        "f ij\n"
    )
    _write_traces(traces_p, [(57, md)])

    recs = parse_colonial_pd_traces(
        traces_p,
        source="dominicos_1550_pd",
        attribution="Dominicos (1550), Public Domain.",
        layout="columns",
        domain=Domain.RELIGIOUS,
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec.tier == Tier.PARALLEL_GOLD
    assert rec.license == SpdxLicense.PUBLIC_DOMAIN
    assert rec.src_lang == LanguageCode.NAH
    assert rec.tgt_lang == LanguageCode.ES
    assert "amechyocux" in rec.src_text  # hyphenated line break rejoined
    assert "fo. lij" not in (rec.tgt_text or "")
    assert "f ij" not in rec.src_text


def test_parse_colonial_table_aligns_alva_confessionario(tmp_path: Path) -> None:
    traces_p = tmp_path / "alva.jsonl"
    md = (
        "Confessionario, en lengua Mexicana. 24.\n\n"
        "| Nahuatl | Español |\n"
        "|---|---|\n"
        "| Cuix ticmati in teoyotl, in nauhtlamantli yhuan in neltoconi? R. Ca quemaca. | "
        "Sabes la Doctrina Christiana, las quatro Oraciones y los Articulos? R. Si se. |\n"
        "| Cuix tinamique? | Eres casado? |\n"
        "| 12 Cuix quenmanian oticmatocac in monacayo, in aca cihuatl tic ilnamictica? | "
        "10 Por ventura quando fuiste a confesar no dixiste todos tus pecados? |\n"
    )
    _write_traces(traces_p, [(24, md)])

    recs = parse_colonial_pd_traces(
        traces_p,
        source="alva_1634_pd",
        attribution="Bartolomé de Alva (1634), Public Domain.",
        layout="table",
    )
    assert len(recs) == 3
    assert recs[0].tier == Tier.PARALLEL_GOLD
    assert recs[0].src_text.startswith("Cuix ticmati")
    assert (recs[0].tgt_text or "").startswith("Sabes la Doctrina")
    assert recs[1].tier == Tier.LEXICAL_MORPH
    # Mismatched numbered row (12 vs 10) must NOT be emitted as parallel, only clean CPT_MONO
    assert recs[2].tier == Tier.CPT_MONO
    assert recs[2].tgt_text is None
    assert "oticmatocac" in recs[2].src_text


def test_parse_colonial_interleaved_aligns_lorra_baquio(tmp_path: Path) -> None:
    traces_p = tmp_path / "lorra.jsonl"
    md = (
        "*Mexicano.* 21\n\n"
        "## §. 4.\n\n"
        "O nocnihuane, noteyccahuane, ye onamechpohuili, onnamechmelahuili, "
        "quenin huel yehuatzin in çemanahuac temaquixtiani oquimotlalilitehuac.\n\n"
        "*Ea amigos mios, y hermanos mios, ya os he declarado como nuestro Señor "
        "Iesu Christo instituyó, y nos dexò este santo Sacramento de la Confirmacion.*\n\n"
        "In nequaatequiliztli in teoyotica techicahualiztli, in neyolcuitiliztli, "
        "tlamacehualiztli, yhuan in teopixcayotl cenca qualli yectli.\n"
    )
    _write_traces(traces_p, [(59, md)])

    recs = parse_colonial_pd_traces(
        traces_p,
        source="lorra_baquio_1634_pd",
        attribution="Francisco de Lorra Baquio (1634), Public Domain.",
        layout="interleaved",
    )
    assert len(recs) == 2
    assert recs[0].tier == Tier.PARALLEL_GOLD
    assert "nocnihuane" in recs[0].src_text
    assert "amigos mios" in (recs[0].tgt_text or "")
    assert recs[1].tier == Tier.CPT_MONO
    assert "nequaatequiliztli" in recs[1].src_text


def test_parse_colonial_sermon_or_grammar_extracts_mono_and_glosses(tmp_path: Path) -> None:
    traces_p = tmp_path / "sermon.jsonl"
    md = (
        "IN EPIPHANIA. 20\n\n"
        "Notlaçopilhuane ca ye anquimomachitia, ca yniquac tlauizcalpan yalquiça "
        "tonatiuh, ynitlanex ynitonameyo ca achtopa yntechmoquetza yn veueintin tetepe.\n\n"
        "Nota que *tlatlacolli* — pecado, y *tlatoani* — señor o rey.\n"
    )
    _write_traces(traces_p, [(57, md)])

    recs = parse_colonial_pd_traces(
        traces_p,
        source="anunciacion_1577_pd",
        attribution="Anunciación (1577), Public Domain.",
        layout="sermon_or_grammar",
    )
    tiers = {r.tier for r in recs}
    assert Tier.CPT_MONO in tiers
    assert any("Notlaçopilhuane" in r.src_text for r in recs)
    assert any(r.src_text == "tlatlacolli" and r.tgt_text == "pecado" for r in recs)


def test_parse_biondelli_1858_evangeliarium_aligns_nci_and_latin(tmp_path: Path) -> None:
    traces_p = tmp_path / "biondelli.jsonl"
    md = (
        "## LECTIO ECCLESIASTICI\n\n"
        "| Nahuatl | Latin |\n"
        "|---|---|\n"
        "| Quemachhuel yehuatl inipan nemi teotlamatiliztli, "
        "yuan inipan tlalnamiquiz inqualli melahuac. | "
        "22. *Beatus ille qui vivit in sapientia, et inde meditabitur sancta.* |\n"
    )
    _write_traces(traces_p, [(71, md)])

    recs = parse_biondelli_1858_evangeliarium_traces(traces_p)
    assert len(recs) == 1
    assert recs[0].tier == Tier.PARALLEL_GOLD
    assert recs[0].src_lang == LanguageCode.NAH
    assert recs[0].tgt_lang == LanguageCode.LA
    assert recs[0].license == SpdxLicense.PUBLIC_DOMAIN
    assert "teotlamatiliztli" in recs[0].src_text
    assert "Beatus ille" in (recs[0].tgt_text or "")


def test_parse_avila_1717_platicas_joins_line_by_line_table(tmp_path: Path) -> None:
    traces_p = tmp_path / "avila.jsonl"
    md = (
        "| Español | Nahuatl |\n"
        "|---|---|\n"
        "| à nadie | Ayac quixneztiz |\n"
        "| antes si | Ocachi |\n"
        "| tiene obligacion | Yuquiuh |\n"
        "| de callar | Quimixpachilhuiz |\n"
        "| las culpas, | Intlapilchihualli, |\n"
        "| y morir | Manelmiqiz |\n"
    )
    _write_traces(traces_p, [(92, md)])

    recs = parse_avila_1717_platicas_traces(traces_p)
    assert any(
        r.tier == Tier.PARALLEL_GOLD
        and "Ayac quixneztiz" in r.src_text
        and "tiene obligacion" in (r.tgt_text or "")
        for r in recs
    )


def test_parse_boas_1917_pochutla_extracts_sentences_and_tables(tmp_path: Path) -> None:
    traces_p = tmp_path / "boas.jsonl"
    md = (
        "18 INTERNATIONAL JOURNAL OF AMERICAN LINGUISTICS VOL. I\n\n"
        "| *namocti'* | casarse | *tinamocti'* | te casas |\n"
        "*nui' nig'to'z ce tzoct* voy a tejer un paño S\n"
        "*tzepo't* (mex. *tzapotl*) zapote M Mr S\n"
    )
    _write_traces(traces_p, [(20, md)])

    recs = parse_boas_1917_pochutla_traces(traces_p)
    by_src = {r.src_text: r for r in recs}
    assert by_src["namocti'"].tgt_text == "casarse"
    assert by_src["tinamocti'"].tgt_text == "te casas"
    assert by_src["nui' nig'to'z ce tzoct"].tier == Tier.PARALLEL_GOLD
    assert by_src["nui' nig'to'z ce tzoct"].tgt_text == "voy a tejer un paño"
    assert by_src["tzepo't"].tgt_text == "zapote"
