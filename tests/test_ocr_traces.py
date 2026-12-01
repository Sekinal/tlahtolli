"""Tests for structured OCR trace persistence and validation."""

import hashlib
from pathlib import Path

from tlahtolli.ocr_traces import OcrTraceRecord, append_ocr_trace, read_ocr_traces
from tlahtolli.schema import NahuatlVariant, Orthography, SpdxLicense


def test_ocr_trace_roundtrip_and_deterministic_id(tmp_path: Path) -> None:
    fake_sha = hashlib.sha256(b"fake-page-png").hexdigest()
    traces_file = tmp_path / "traces.jsonl"

    trace = OcrTraceRecord(
        source="molina_1571",
        source_pdf="molina_1571.pdf",
        page_number=12,
        dpi=200,
        image_relpath="images/molina_1571_p0012.png",
        image_sha256=fake_sha,
        teacher_model="gpt-6.2-sol",
        variant=NahuatlVariant.NCI,
        orthography=Orthography.TRADITIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        layout_type="two_column_parallel",
        raw_markdown="Cihuātl. muger.",
        has_macrons=True,
        has_saltillo=False,
        has_colonial_long_s=True,
    )
    append_ocr_trace(trace, traces_file)
    loaded = read_ocr_traces(traces_file)
    assert len(loaded) == 1
    assert len(loaded[0].trace_id) == 20
    assert loaded[0].raw_markdown == "Cihuātl. muger."
    assert loaded[0].has_colonial_long_s is True
    assert loaded[0].license == SpdxLicense.PUBLIC_DOMAIN
