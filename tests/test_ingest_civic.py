"""Tests for UDHR XML ingestion and Codex chunking utilities."""

from pathlib import Path

from tlahtolli.ingest.civic import align_undrip_article_texts
from tlahtolli.ingest.codex_extract import chunk_pages, chunk_plain_text
from tlahtolli.ingest.udhr import ingest_udhr_parallel
from tlahtolli.schema import LanguageCode, NahuatlVariant, SpdxLicense


def test_ingest_udhr_parallel_aligns_matching_articles(tmp_path: Path) -> None:
    nah_xml = tmp_path / "udhr_nhn.xml"
    es_xml = tmp_path / "udhr_spa.xml"

    nah_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<udhr xmlns="http://efele.net/udhr">
  <preamble><para>Yolki tlatepanitalotl.</para></preamble>
  <article number="1"><para>Nochi tlakamej uan siuamej kuali tlakatisej.</para></article>
</udhr>
""",
        encoding="utf-8",
    )
    es_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<udhr xmlns="http://efele.net/udhr">
  <preamble><para>Considerando la dignidad.</para></preamble>
  <article number="1"><para>Todos los seres humanos nacen libres.</para></article>
</udhr>
""",
        encoding="utf-8",
    )

    records = ingest_udhr_parallel(nah_xml, es_xml, ref_lang=LanguageCode.ES)
    assert len(records) == 2
    assert records[0].variant == NahuatlVariant.NHN
    assert records[0].license == SpdxLicense.PUBLIC_DOMAIN
    assert records[1].doc_group == "udhr:nhn:article_1"
    assert records[1].src_text == "Todos los seres humanos nacen libres."
    assert records[1].tgt_text == "Nochi tlakamej uan siuamej kuali tlakatisej."


def test_codex_chunking_helpers_preserve_content() -> None:
    pages = ["Page one text", "", "Page three text", "Page four text"]
    chunks = chunk_pages(pages, pages_per_chunk=2)
    assert len(chunks) == 2
    assert "=== PAGE 1 ===" in chunks[0]
    assert "=== PAGE 3 ===" in chunks[1]

    long_text = "\n\n".join(f"Paragraph {i} with content." for i in range(20))
    text_chunks = chunk_plain_text(long_text, max_chars=120)
    assert len(text_chunks) >= 3
    assert "Paragraph 0" in text_chunks[0]
    assert "Paragraph 19" in text_chunks[-1]


def test_align_undrip_article_texts_splits_matching_numbered_clauses() -> None:
    nhx = [
        "Nochi yej mela’tajtowaj kipia iye’nemilismej.",
        (
            "1.- Altepemela’tajtolmej motatkimakaj iga italmej. "
            "2.- Altepemela’tajtolmej welij tekipanowaj."
        ),
    ]
    es = [
        "Los indígenas tienen derecho al disfrute pleno.",
        "1. Los pueblos indígenas tienen derecho a las tierras. 2. Tienen derecho a trabajar.",
    ]
    recs = align_undrip_article_texts(nhx, es, ref_lang=LanguageCode.ES)
    assert len(recs) == 3
    assert all(r.variant == NahuatlVariant.NHX for r in recs)
    assert recs[0].doc_group == "undrip_istmo_nhx:art_01"
    assert recs[1].doc_group == "undrip_istmo_nhx:art_02"
    assert recs[2].doc_group == "undrip_istmo_nhx:art_02"
    assert recs[1].src_text == "Los pueblos indígenas tienen derecho a las tierras."
    assert recs[2].tgt_text == "Altepemela'tajtolmej welij tekipanowaj."
