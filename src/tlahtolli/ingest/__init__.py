"""Dataset ingestors and deterministic I/O utilities."""

from tlahtolli.ingest.base import (
    ingest_jsonl,
    ingest_tsv,
    read_records_jsonl,
    write_records_jsonl,
    write_records_parquet,
)
from tlahtolli.ingest.civic import (
    extract_mx_constitution_es_articles,
    extract_mx_constitution_nah_articles,
    ingest_escazu_mono,
    ingest_mx_constitution_mono,
)
from tlahtolli.ingest.codex_extract import (
    ChunkResult,
    ExtractionJob,
    chunk_pages,
    chunk_plain_text,
    extract_pdf_pages,
    run_extraction_swarm,
)
from tlahtolli.ingest.historical import (
    extract_brinton_anp_poems_chunks,
    parse_brinton_anp_vocabulary,
    parse_molina_ocr_trace,
)
from tlahtolli.ingest.huggingface import HFColumnMapping, ingest_hf_dataset
from tlahtolli.ingest.tatoeba import ingest_tatoeba_nahuatl, parse_tatoeba_sentence_payload
from tlahtolli.ingest.udhr import ingest_udhr_parallel

__all__ = [
    "ChunkResult",
    "ExtractionJob",
    "HFColumnMapping",
    "chunk_pages",
    "chunk_plain_text",
    "extract_brinton_anp_poems_chunks",
    "extract_mx_constitution_es_articles",
    "extract_mx_constitution_nah_articles",
    "extract_pdf_pages",
    "ingest_escazu_mono",
    "ingest_hf_dataset",
    "ingest_jsonl",
    "ingest_mx_constitution_mono",
    "ingest_tatoeba_nahuatl",
    "ingest_tsv",
    "ingest_udhr_parallel",
    "parse_brinton_anp_vocabulary",
    "parse_molina_ocr_trace",
    "parse_tatoeba_sentence_payload",
    "read_records_jsonl",
    "run_extraction_swarm",
    "write_records_jsonl",
    "write_records_parquet",
]
