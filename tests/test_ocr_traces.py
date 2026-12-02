"""Tests for structured OCR trace persistence and validation."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import orjson
import pytest

from tlahtolli.ocr_traces import (
    OcrTraceRecord,
    append_ocr_trace,
    read_ocr_traces,
    run_claude_page_ocr,
)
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


def test_run_claude_page_ocr_persists_and_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_img = tmp_path / "images" / "book_p0001.jpg"
    fake_img.parent.mkdir(parents=True, exist_ok=True)
    fake_img.write_bytes(b"fake-jpg-bytes")
    fake_sha = hashlib.sha256(b"fake-jpg-bytes").hexdigest()

    def _fake_render(*_args: Any, **_kwargs: Any) -> tuple[Path, str]:
        return (fake_img, fake_sha)

    monkeypatch.setattr("tlahtolli.ocr_traces.render_pdf_page_image", _fake_render)

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        payload = {
            "structured_output": {
                "layout_type": "single_column",
                "markdown_text": "In nican ompehua in tlahtolli.",
                "has_macrons": True,
                "has_saltillo": False,
                "has_colonial_long_s": False,
                "uncertainty_notes": None,
            },
            "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 100, "outputTokens": 20}},
        }
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=orjson.dumps(payload).decode("utf-8"), stderr=""
        )

    monkeypatch.setattr("tlahtolli.ocr_traces.subprocess.run", _fake_run)

    trace = run_claude_page_ocr(
        tmp_path / "book.pdf",
        1,
        traces_root=tmp_path,
        source="test_pd",
        variant=NahuatlVariant.NCI,
        license_spdx=SpdxLicense.PUBLIC_DOMAIN,
        orthography=Orthography.ACK,
        model="sonnet",
    )
    assert len(calls) == 1
    assert "--bare" not in calls[0]
    assert trace.teacher_model == "claude-sonnet-5-5"
    assert trace.raw_markdown == "In nican ompehua in tlahtolli."

    # Second call should hit persisted trace cache without invoking subprocess again
    cached = run_claude_page_ocr(
        tmp_path / "book.pdf",
        1,
        traces_root=tmp_path,
        source="test_pd",
        variant=NahuatlVariant.NCI,
        license_spdx=SpdxLicense.PUBLIC_DOMAIN,
        orthography=Orthography.ACK,
        model="sonnet",
    )
    assert len(calls) == 1
    assert cached.trace_id == trace.trace_id
