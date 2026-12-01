"""Dataset ingestors and deterministic I/O utilities."""

from tlahtolli.ingest.base import (
    ingest_jsonl,
    ingest_tsv,
    read_records_jsonl,
    write_records_jsonl,
    write_records_parquet,
)
from tlahtolli.ingest.civic import (
    align_undrip_article_texts,
    extract_mx_constitution_es_articles,
    extract_mx_constitution_nah_articles,
    ingest_escazu_mono,
    ingest_mx_constitution_mono,
    ingest_undrip_istmo_trilingual,
)
from tlahtolli.ingest.cldf import ingest_cldf_wordlist
from tlahtolli.ingest.codex_extract import (
    ChunkResult,
    ExtractionJob,
    chunk_pages,
    chunk_plain_text,
    extract_pdf_pages,
    run_extraction_swarm,
)
from tlahtolli.ingest.common_voice import ingest_common_voice_dir
from tlahtolli.ingest.historical import (
    extract_brinton_anp_poems_chunks,
    parse_brinton_anp_vocabulary,
    parse_molina_ocr_trace,
)
from tlahtolli.ingest.huggingface import HFColumnMapping, ingest_hf_dataset
from tlahtolli.ingest.opus import ingest_opus_moses_zip, ingest_opus_xces
from tlahtolli.ingest.research_corpora import (
    ingest_americasnlp_train,
    ingest_axolotl_dataframe,
    ingest_crispin_tequitl_tsv,
    ingest_ebible_parallel,
    ingest_hablamos_nahuatl_parquet,
)
from tlahtolli.ingest.tatoeba import ingest_tatoeba_nahuatl, parse_tatoeba_sentence_payload
from tlahtolli.ingest.ud_treebank import parse_conllu_treebank
from tlahtolli.ingest.udhr import ingest_udhr_parallel
from tlahtolli.ingest.wikipedia import clean_wikitext, ingest_nahwiki_dump
from tlahtolli.ingest.wiktionary import ingest_wiktionary_jsonl, parse_wiktionary_entry

__all__ = [
    "ChunkResult",
    "ExtractionJob",
    "HFColumnMapping",
    "align_undrip_article_texts",
    "chunk_pages",
    "chunk_plain_text",
    "clean_wikitext",
    "extract_brinton_anp_poems_chunks",
    "extract_mx_constitution_es_articles",
    "extract_mx_constitution_nah_articles",
    "extract_pdf_pages",
    "ingest_americasnlp_train",
    "ingest_axolotl_dataframe",
    "ingest_cldf_wordlist",
    "ingest_common_voice_dir",
    "ingest_crispin_tequitl_tsv",
    "ingest_ebible_parallel",
    "ingest_escazu_mono",
    "ingest_hablamos_nahuatl_parquet",
    "ingest_hf_dataset",
    "ingest_jsonl",
    "ingest_mx_constitution_mono",
    "ingest_nahwiki_dump",
    "ingest_opus_moses_zip",
    "ingest_opus_xces",
    "ingest_tatoeba_nahuatl",
    "ingest_tsv",
    "ingest_udhr_parallel",
    "ingest_undrip_istmo_trilingual",
    "ingest_wiktionary_jsonl",
    "parse_brinton_anp_vocabulary",
    "parse_conllu_treebank",
    "parse_molina_ocr_trace",
    "parse_tatoeba_sentence_payload",
    "parse_wiktionary_entry",
    "read_records_jsonl",
    "run_extraction_swarm",
    "write_records_jsonl",
    "write_records_parquet",
]
