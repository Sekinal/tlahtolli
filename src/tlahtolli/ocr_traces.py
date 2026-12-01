"""Structured OCR trace capture for training a future Nahuatl-adapted OCR model.

Whenever a VLM / Codex agent performs OCR on a scanned PDF page, this module
persists the rasterized page image (content-addressed by SHA-256) alongside a
strictly typed `OcrTraceRecord` JSONL entry containing:
- Image provenance (PDF slug, page number, DPI, pixel dimensions, image SHA-256)
- Model & prompt provenance (teacher model ID, prompt version, raw structured output)
- Linguistic metadata (variant, orthography, SPDX license, human-verified corrections)

This ensures every OCR call performed during corpus ingestion simultaneously builds
a clean, reproducible `(image -> Nahuatl text)` distillation dataset.
"""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
from pydantic import BaseModel, ConfigDict, Field

from tlahtolli.schema import NahuatlVariant, Orthography, SpdxLicense

OCR_PROMPT_VERSION = "nahuatl_ocr_v1"

OCR_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "markdown_text",
        "layout_type",
        "has_macrons",
        "has_saltillo",
        "has_colonial_long_s",
        "uncertainty_notes",
    ],
    "properties": {
        "markdown_text": {
            "type": "string",
            "description": "Verbatim page transcription in reading order; preserve exact spelling.",
        },
        "layout_type": {
            "type": "string",
            "enum": ["single_column", "two_column_parallel", "dictionary_table", "mixed", "other"],
        },
        "has_macrons": {"type": "boolean"},
        "has_saltillo": {"type": "boolean"},
        "has_colonial_long_s": {"type": "boolean"},
        "uncertainty_notes": {
            "type": ["string", "null"],
            "description": "Any illegible spans or damaged print notes, else null.",
        },
    },
}


class OcrTraceRecord(BaseModel):
    """One persisted `(page_image -> teacher_ocr_output)` trace for OCR model training."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(default="", description="Deterministic SHA-256 prefix over image+model.")
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    source: str = Field(min_length=1)
    source_pdf: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    dpi: int = Field(ge=72, le=600)
    image_relpath: str = Field(min_length=1)
    image_sha256: str = Field(min_length=64, max_length=64)
    teacher_model: str = Field(min_length=1)
    prompt_version: str = Field(default=OCR_PROMPT_VERSION)
    variant: NahuatlVariant = NahuatlVariant.UNKNOWN
    orthography: Orthography = Orthography.UNKNOWN
    license: SpdxLicense = SpdxLicense.UNKNOWN
    attribution: str = ""
    layout_type: str = "other"
    raw_markdown: str = Field(min_length=1)
    corrected_markdown: str | None = Field(
        default=None,
        description="Optional human-verified gold transcription overriding `raw_markdown`.",
    )
    has_macrons: bool = False
    has_saltillo: bool = False
    has_colonial_long_s: bool = False
    uncertainty_notes: str | None = None
    human_verified: bool = False


def render_pdf_page_png(
    pdf_path: Path,
    page_number: int,
    images_dir: Path,
    *,
    dpi: int = 200,
) -> tuple[Path, str]:
    """Rasterize a single 1-indexed PDF page to a content-addressed PNG via `pdftoppm`."""
    images_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        prefix = Path(tmp_dir) / "page"
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-singlefile",
                str(pdf_path),
                str(prefix),
            ],
            check=True,
            capture_output=True,
        )
        raw_png = (Path(tmp_dir) / "page.png").read_bytes()

    sha256 = hashlib.sha256(raw_png).hexdigest()
    final_path = images_dir / f"{pdf_path.stem}_p{page_number:04d}_{sha256[:12]}.png"
    if not final_path.exists():
        final_path.write_bytes(raw_png)
    return final_path, sha256


def append_ocr_trace(trace: OcrTraceRecord, traces_jsonl: Path) -> None:
    """Append a validated `OcrTraceRecord` atomically to a JSONL trace log."""
    traces_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not trace.trace_id:
        key = f"{trace.image_sha256}|{trace.teacher_model}|{trace.prompt_version}"
        trace = trace.model_copy(update={"trace_id": hashlib.sha256(key.encode()).hexdigest()[:20]})
    line = orjson.dumps(trace.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS)
    with traces_jsonl.open("ab") as fh:
        fh.write(line + b"\n")


def read_ocr_traces(traces_jsonl: Path) -> list[OcrTraceRecord]:
    """Load and validate all persisted OCR traces from a JSONL file."""
    if not traces_jsonl.exists():
        return []
    traces: list[OcrTraceRecord] = []
    with traces_jsonl.open("rb") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                traces.append(OcrTraceRecord.model_validate(orjson.loads(stripped)))
    return traces


def run_codex_page_ocr(
    pdf_path: Path,
    page_number: int,
    *,
    traces_root: Path,
    source: str,
    variant: NahuatlVariant,
    license_spdx: SpdxLicense,
    attribution: str = "",
    orthography: Orthography = Orthography.UNKNOWN,
    dpi: int = 200,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "low",
) -> OcrTraceRecord:
    """Render a scanned PDF page, OCR it via `codex exec -i`, and persist the trace."""
    images_dir = traces_root / "images"
    traces_jsonl = traces_root / "traces.jsonl"
    image_path, image_sha = render_pdf_page_png(pdf_path, page_number, images_dir, dpi=dpi)

    # Cache hit check: never re-OCR an identical (image_sha, model, prompt_version)
    expected_id = hashlib.sha256(f"{image_sha}|{model}|{OCR_PROMPT_VERSION}".encode()).hexdigest()[
        :20
    ]
    for existing in read_ocr_traces(traces_jsonl):
        if existing.trace_id == expected_id:
            return existing

    prompt = (
        "Transcribe this scanned Nahuatl/bilingual page image verbatim into clean Markdown.\n"
        "STRICT RULES:\n"
        "1. Preserve exact original Nahuatl spelling, diacritics, macrons (ā ē ī ō), and "
        "saltillos (h, j, ', Ꞌ).\n"
        "2. Do NOT modernize, normalize, or translate text.\n"
        "3. Preserve bilingual column/paragraph boundaries clearly in reading order.\n"
        "4. If colonial long-s (ſ) appears, transcribe as modern 's' and set "
        "`has_colonial_long_s=true`.\n"
        "5. Note any damaged or illegible spans in `uncertainty_notes`.\n"
    )

    with (
        tempfile.NamedTemporaryFile(suffix=".schema.json", delete=False) as tmp_schema,
        tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_out,
    ):
        schema_path = Path(tmp_schema.name)
        out_path = Path(tmp_out.name)
        schema_path.write_bytes(orjson.dumps(OCR_OUTPUT_SCHEMA))

    try:
        subprocess.run(
            [
                "codex",
                "exec",
                "-m",
                model,
                "-c",
                f'model_reasoning_effort="{reasoning_effort}"',
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-i",
                str(image_path),
                "--output-schema",
                str(schema_path),
                "-o",
                str(out_path),
                "-",
            ],
            input=prompt,
            text=True,
            capture_output=True,
            check=True,
            timeout=180,
        )
        data = orjson.loads(out_path.read_bytes())
    finally:
        schema_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)

    trace = OcrTraceRecord(
        trace_id=expected_id,
        source=source,
        source_pdf=pdf_path.name,
        page_number=page_number,
        dpi=dpi,
        image_relpath=str(image_path.relative_to(traces_root)),
        image_sha256=image_sha,
        teacher_model=model,
        prompt_version=OCR_PROMPT_VERSION,
        variant=variant,
        orthography=orthography,
        license=license_spdx,
        attribution=attribution,
        layout_type=str(data.get("layout_type", "other")),
        raw_markdown=str(data["markdown_text"]).strip(),
        has_macrons=bool(data.get("has_macrons", False)),
        has_saltillo=bool(data.get("has_saltillo", False)),
        has_colonial_long_s=bool(data.get("has_colonial_long_s", False)),
        uncertainty_notes=data.get("uncertainty_notes"),
    )
    append_ocr_trace(trace, traces_jsonl)
    return trace
