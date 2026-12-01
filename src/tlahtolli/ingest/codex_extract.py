"""Parallel Codex CLI (GPT-6.2-Sol) swarm for structured PDF/text bilingual extraction.

Uses `pdftotext -layout` to extract raw page chunks and fans out parallel ephemeral
`codex exec --output-schema` workers to align verbatim bilingual spans without
paraphrasing, modernizing spelling, or hallucinating missing translations.
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pairs", "copyright_notice_found"],
    "properties": {
        "copyright_notice_found": {
            "type": ["string", "null"],
            "description": "Verbatim copyright or license string if present, else null.",
        },
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["src_text", "tgt_text", "confidence", "morph_gloss"],
                "properties": {
                    "src_text": {
                        "type": "string",
                        "description": "Verbatim reference-language text (Spanish or English).",
                    },
                    "tgt_text": {
                        "type": "string",
                        "description": "Verbatim aligned Nahuatl text preserving exact spelling.",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                    "morph_gloss": {
                        "type": ["string", "null"],
                        "description": "Verbatim gloss/notes if printed in the source, else null.",
                    },
                },
            },
        },
    },
}


@dataclass(frozen=True, slots=True)
class ExtractionJob:
    """Configuration for extracting aligned pairs from a document chunk."""

    source: str
    doc_group_prefix: str
    ref_lang: LanguageCode
    variant: NahuatlVariant
    domain: Domain
    license_spdx: SpdxLicense
    attribution: str
    tier: Tier = Tier.PARALLEL_SILVER
    orthography: Orthography = Orthography.UNKNOWN
    model: str = "gpt-6.2-sol"
    reasoning_effort: str = "low"
    max_workers: int = 4
    min_confidence: str = "medium"
    timeout_seconds: int = 240
    max_retries: int = 2


@dataclass(frozen=True, slots=True)
class ChunkResult:
    """Raw structured extraction result from one document chunk."""

    chunk_index: int
    copyright_notice_found: str | None
    pairs: list[dict[str, Any]]
    cached: bool


def extract_pdf_pages(
    pdf_path: Path, *, start_page: int = 1, end_page: int | None = None
) -> list[str]:
    """Extract per-page text from a PDF preserving column layout via `pdftotext -layout`."""
    cmd = ["pdftotext", "-layout", "-f", str(start_page)]
    if end_page is not None:
        cmd.extend(["-l", str(end_page)])
    cmd.extend([str(pdf_path), "-"])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # `pdftotext` separates pages with form-feed `\x0c`.
    raw_pages = proc.stdout.split("\x0c")
    if raw_pages and not raw_pages[-1].strip():
        raw_pages.pop()
    return raw_pages


def chunk_pages(pages: list[str], *, pages_per_chunk: int = 3) -> list[str]:
    """Group consecutive pages into chunks so bilingual facing pages stay together."""
    chunks: list[str] = []
    for i in range(0, len(pages), pages_per_chunk):
        batch = pages[i : i + pages_per_chunk]
        formatted = "\n\n".join(
            f"=== PAGE {i + offset + 1} ===\n{text.strip()}"
            for offset, text in enumerate(batch)
            if text.strip()
        )
        if formatted.strip():
            chunks.append(formatted)
    return chunks


def chunk_plain_text(text: str, *, max_chars: int = 7_500) -> list[str]:
    """Split a long plain-text book along paragraph boundaries for parallel extraction."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for para in paragraphs:
        if buf and buf_len + len(para) + 2 > max_chars:
            chunks.append("\n\n".join(buf))
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 2

    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _build_prompt(chunk_text: str, ref_lang: LanguageCode) -> str:
    ref_name = "Spanish" if ref_lang == LanguageCode.ES else "English"
    return (
        f"You are a meticulous philological data extractor aligning {ref_name} <-> Nahuatl text.\n"
        "STRICT RULES:\n"
        "1. Extract ONLY verbatim parallel pairs that genuinely appear in the provided text.\n"
        "2. NEVER translate, paraphrase, modernize, or invent missing lines.\n"
        "3. Preserve exact original Nahuatl orthography, diacritics, macrons, and saltillos.\n"
        "4. Fix broken line-wrap hyphens and multi-column reading order cleanly.\n"
        "5. Skip page numbers, headers, tables of contents, bibliographies, and unmatched prose.\n"
        "6. If a copyright or license statement appears, copy it into `copyright_notice_found`.\n"
        "7. Pair sentences or short coherent stanzas/paragraphs (1-3 sentences each).\n"
        "8. Answer directly from SOURCE TEXT only; do NOT call tools or run shell commands.\n\n"
        "SOURCE TEXT:\n"
        f"{chunk_text}"
    )


def _run_codex_chunk(
    chunk_index: int,
    chunk_text: str,
    job: ExtractionJob,
    schema_path: Path,
    cache_dir: Path | None,
) -> ChunkResult:
    chunk_hash = hashlib.sha256(
        f"{job.model}|{job.ref_lang.value}|{chunk_text}".encode()
    ).hexdigest()[:16]
    cache_file = cache_dir / f"chunk_{chunk_index:04d}_{chunk_hash}.json" if cache_dir else None

    if cache_file and cache_file.exists():
        data = orjson.loads(cache_file.read_bytes())
        return ChunkResult(
            chunk_index=chunk_index,
            copyright_notice_found=data.get("copyright_notice_found"),
            pairs=list(data.get("pairs", [])),
            cached=True,
        )

    prompt = _build_prompt(chunk_text, job.ref_lang)

    last_err: Exception | None = None
    for _attempt in range(job.max_retries + 1):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_out:
            out_path = Path(tmp_out.name)
        try:
            cmd = [
                "codex",
                "exec",
                "-m",
                job.model,
                "-c",
                f'model_reasoning_effort="{job.reasoning_effort}"',
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--output-schema",
                str(schema_path),
                "-o",
                str(out_path),
                "-",
            ]
            subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                check=True,
                timeout=job.timeout_seconds,
            )
            raw = out_path.read_bytes()
            data = orjson.loads(raw)
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(raw)
            return ChunkResult(
                chunk_index=chunk_index,
                copyright_notice_found=data.get("copyright_notice_found"),
                pairs=list(data.get("pairs", [])),
                cached=False,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError) as exc:
            last_err = exc
        finally:
            out_path.unlink(missing_ok=True)

    msg = f"Chunk {chunk_index} failed after {job.max_retries + 1} attempts: {last_err}"
    raise RuntimeError(msg) from last_err


def run_extraction_swarm(
    chunks: list[str],
    job: ExtractionJob,
    *,
    cache_dir: Path | None = None,
    skip_failures: bool = True,
) -> tuple[list[DatasetRecord], list[str]]:
    """Run parallel Codex GPT-6.2-Sol extraction workers and return records + copyright notes."""
    allowed_conf = {"high"} if job.min_confidence == "high" else {"high", "medium"}
    results: list[ChunkResult] = []

    with tempfile.NamedTemporaryFile(suffix=".schema.json", delete=False) as tmp_schema:
        schema_path = Path(tmp_schema.name)
        schema_path.write_bytes(orjson.dumps(EXTRACTION_JSON_SCHEMA))

    try:
        with ThreadPoolExecutor(max_workers=job.max_workers) as pool:
            futures = {
                pool.submit(_run_codex_chunk, idx, text, job, schema_path, cache_dir): idx
                for idx, text in enumerate(chunks)
            }
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception:
                    if not skip_failures:
                        raise
    finally:
        schema_path.unlink(missing_ok=True)

    results.sort(key=lambda r: r.chunk_index)

    records: list[DatasetRecord] = []
    copyright_notes: list[str] = []

    for res in results:
        if res.copyright_notice_found:
            copyright_notes.append(res.copyright_notice_found)
        for pair in res.pairs:
            conf = str(pair.get("confidence", "low"))
            if conf not in allowed_conf:
                continue
            src = str(pair.get("src_text", "")).strip()
            tgt = str(pair.get("tgt_text", "")).strip()
            if not src or not tgt:
                continue
            gloss_raw = pair.get("morph_gloss")
            gloss = (
                str(gloss_raw).strip() if isinstance(gloss_raw, str) and gloss_raw.strip() else None
            )
            records.append(
                DatasetRecord(
                    doc_group=f"{job.doc_group_prefix}:chunk_{res.chunk_index:04d}",
                    tier=job.tier,
                    src_lang=job.ref_lang,
                    tgt_lang=LanguageCode.NAH,
                    src_text=src,
                    tgt_text=tgt,
                    variant=job.variant,
                    orthography=job.orthography,
                    domain=job.domain,
                    source=job.source,
                    attribution=job.attribution,
                    license=job.license_spdx,
                    morph_gloss=gloss,
                )
            )

    return records, copyright_notes
