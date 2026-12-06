"""Unit tests for v2.0 web parsers (Getty Florentine, Kaikki 2026, ENL, UW, JW 5-dialect)."""

from __future__ import annotations

import json
from pathlib import Path

from tlahtolli.ingest.v20_web import (
    parse_enl_oregon_manuscripts,
    parse_getty_florentine_codex_jsonl,
    parse_jw_5dialects_dir,
    parse_kaikki_2026_dir,
    parse_uw_revitalization_articles,
)
from tlahtolli.schema import (
    Domain,
    LanguageCode,
    NahuatlVariant,
    SpdxLicense,
    Tier,
)


def test_parse_getty_florentine_codex_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "folios.jsonl"
    folio = {
        "book": 12,
        "folio": "1r",
        "texts": {
            "nahuatl_col": [
                {
                    "choice": "Nahuatl by Anderson & Dibble 1953–1982",
                    "markdown": (
                        "#### Inic ce capitulo\n\n"
                        "yn tetaoa anoço tenaoa qujmilhujaia yn jnpilhoan maca xonqujça "
                        "tlalpan aci temo in cioapipilti."
                    ),
                },
                {
                    "choice": "Nahuatl-to-English by Anderson & Dibble 1953–1982",
                    "markdown": (
                        "fathers or mothers told their children: &#8220;Go not forth; "
                        "the Ciuapipiltin arrive on earth.[^56]&#8221;\n\n"
                        "[^56]: *Note from Real Palacio MS.*"
                    ),
                },
                {
                    "choice": "Eastern Huasteca Nahuatl by Cruz Cruz 2023",
                    "markdown": (
                        "Ipan ni capitoloh ce zaniloa ica chicome tlamantli tlen "
                        "mopannextihqui huan nezqui pan ehelihuiz canahya."
                    ),
                },
                {
                    "choice": "Nahuatl-to-Spanish by Alcántara Rojas and Navarrete Linares 2023",
                    "markdown": (
                        "En este primer capítulo se narra sobre las siete señales "
                        "que aparecieron y se vieron en el cielo."
                    ),
                },
            ],
            "spanish_col": [
                {
                    "choice": "Spanish by López Austin & García Quintana 2000",
                    "markdown": (
                        "Y por esto los padres y madres vedaban a sus hijos que no "
                        "saliesen fuera de casa en aquellos días."
                    ),
                }
            ],
        },
    }
    p.write_text(json.dumps(folio) + "\n", encoding="utf-8")
    recs = parse_getty_florentine_codex_jsonl(p)
    assert len(recs) == 4
    assert any(r.variant == NahuatlVariant.NCI and r.tgt_lang == LanguageCode.EN for r in recs)
    assert any(r.variant == NahuatlVariant.NCI and r.tgt_lang == LanguageCode.ES for r in recs)
    assert any(r.variant == NahuatlVariant.NHE and r.tgt_lang == LanguageCode.ES for r in recs)
    assert all("Real Palacio MS" not in (r.tgt_text or "") for r in recs)


def test_parse_kaikki_2026_and_enl(tmp_path: Path) -> None:
    kdir = tmp_path / "kaikki"
    kdir.mkdir()
    (kdir / "fr_kaikki.org-dictionary-Nahuatlclassique.jsonl").write_text(
        json.dumps(
            {
                "word": "calli",
                "senses": [
                    {
                        "glosses": ["maison"],
                        "examples": [
                            {
                                "text": "In calli huel cualtzin.",
                                "translation": "La maison est belle.",
                            }
                        ],
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    krecs = parse_kaikki_2026_dir(kdir)
    assert len(krecs) == 2
    assert all(r.license == SpdxLicense.CC_BY_SA_4_0 for r in krecs)
    assert all(r.tgt_lang == LanguageCode.FR for r in krecs)

    enl_p = tmp_path / "enl.jsonl"
    enl_p.write_text(
        json.dumps(
            {
                "slug": "/1559hask",
                "html": (
                    "<table><tr>"
                    "<td>Yn ica ytocatzin dios tetahtzin nicpehualtia y notestamento "
                    "ma quimatican yn ixquichtin yn quittazque ynin amatzintly.</td>"
                    "<td>In the name of God the Father I begin my testament so that "
                    "all who see this paper may know.</td>"
                    "<td>En el nombre de Dios Padre comienzo mi testamento para que "
                    "todos los que vean este papel lo sepan.</td>"
                    "</tr></table>"
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    erecs = parse_enl_oregon_manuscripts(enl_p)
    assert len(erecs) == 2
    assert {r.tgt_lang for r in erecs} == {LanguageCode.EN, LanguageCode.ES}


def test_parse_uw_and_jw_5dialects(tmp_path: Path) -> None:
    uw_p = tmp_path / "uw.jsonl"
    uw_p.write_text(
        json.dumps(
            {
                "path": "/eng/Nahuatl/27/111/millahcochquetl",
                "nah": (
                    "Se tonalli nopa tlacatl yahqui ipan imillah huan ompa quiittac "
                    "hueyi cuahuitl tlen tlahuel cualtzin eltoya ipan nopa tlalli."
                ),
                "esp": (
                    "Un día un hombre fue a su milpa y allí vio un árbol grande "
                    "que era muy hermoso en aquella tierra de sus antepasados."
                ),
                "eng": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    urecs = parse_uw_revitalization_articles(uw_p)
    assert len(urecs) == 1
    assert urecs[0].tier == Tier.PARALLEL_GOLD
    assert urecs[0].domain == Domain.LITERARY

    jw_dir = tmp_path / "jw"
    jw_dir.mkdir()
    es_url = "https://www.jw.org/es/salud/"
    (jw_dir / "jw_nch.jsonl").write_text(
        json.dumps(
            {
                "url": "https://www.jw.org/nch/salud/",
                "es_url": es_url,
                "pids": {
                    "2": "Kej panotia tonali tlauel miakej tepajtianij kiijtouaj tlauel kuali.",
                    "3": "¿Mitspaktiskia tijpouas ni tlamachtili ipan tlajtoli %%?",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    es_cache = jw_dir / "es_cache.jsonl"
    es_cache.write_text(
        json.dumps(
            {
                "url": es_url,
                "pids": {
                    "2": (
                        "Con el paso del tiempo muchos profesionales de la salud "
                        "dicen que es muy bueno."
                    )
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    jrecs = parse_jw_5dialects_dir(jw_dir, es_cache_path=es_cache)
    assert len(jrecs) == 1
    assert jrecs[0].tier == Tier.PARALLEL_GOLD
    assert jrecs[0].variant == NahuatlVariant.NCH
    assert jrecs[0].domain == Domain.NEWS
