"""Command-line interface for Tlahtolli dataset curation and release builds."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from tlahtolli.ingest.base import read_records_jsonl
from tlahtolli.orthography import convert_orthography, dedup_key, detect_orthography
from tlahtolli.pipeline import BuildConfig, build_dataset
from tlahtolli.registry import list_sources
from tlahtolli.schema import DatasetRecord, Orthography, ReleaseProfile

app = typer.Typer(
    name="tlahtolli",
    help="Tlahtolli: Publishable, variant-aware, Apache-2.0 Nahuatl dataset pipeline.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def sources(
    profile: Annotated[
        ReleaseProfile | None,
        typer.Option("--profile", "-p", help="Filter sources by release license profile."),
    ] = None,
) -> None:
    """List registered Nahuatl corpora and their Apache-2.0 license compatibility."""
    table = Table(title="Tlahtolli Corpus Registry")
    table.add_column("Slug", style="cyan", no_wrap=True)
    table.add_column("Tier", style="magenta")
    table.add_column("Variant")
    table.add_column("SPDX License", style="yellow")
    table.add_column("Apache-2.0 Safe", style="green")
    table.add_column("Notes")

    for src in list_sources(profile):
        compat = src.compatibility.value
        compat_style = (
            "[green]yes[/green]"
            if compat == "apache2_safe"
            else ("[yellow]share-alike[/yellow]" if compat == "share_alike" else "[red]no[/red]")
        )
        table.add_row(
            src.slug,
            src.tier.value,
            src.default_variant.value,
            src.license.value,
            compat_style,
            src.notes,
        )

    console.print(table)


@app.command()
def normalize(
    text: Annotated[str, typer.Argument(help="Nahuatl text to inspect and normalize.")],
    target: Annotated[
        Orthography,
        typer.Option("--target", "-t", help="Target orthography ('inali' or 'sep')."),
    ] = Orthography.INALI,
) -> None:
    """Detect orthography, convert to INALI/SEP, and show cross-orthography dedup key."""
    report = detect_orthography(text)
    converted = convert_orthography(text, target)
    key = dedup_key(text)

    table = Table(title="Orthography Analysis", show_header=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Input", text)
    table.add_row("Detected", report.orthography.value)
    table.add_row("Macrons", str(report.has_macrons))
    table.add_row(f"Converted ({target.value})", converted)
    table.add_row("Dedup Key", key)
    console.print(table)


@app.command()
def build(
    inputs: Annotated[
        list[Path],
        typer.Argument(help="One or more canonical JSONL files to merge and build."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for Parquet, JSONL, and Dataset Card."),
    ] = Path("data/releases/latest"),
    profile: Annotated[
        ReleaseProfile,
        typer.Option("--profile", "-p", help="License release profile."),
    ] = ReleaseProfile.APACHE2,
    dev_ratio: Annotated[float, typer.Option(help="Fraction of doc groups for dev split.")] = 0.05,
    test_ratio: Annotated[
        float, typer.Option(help="Fraction of doc groups for test split.")
    ] = 0.05,
    seed: Annotated[int, typer.Option(help="Deterministic split seed.")] = 42,
) -> None:
    """Build a license-audited, deduplicated, zero-leakage dataset release."""
    all_records: list[DatasetRecord] = []
    for path in inputs:
        all_records.extend(read_records_jsonl(path))

    report = build_dataset(
        all_records,
        output_dir=output_dir,
        config=BuildConfig(
            profile=profile,
            dev_ratio=dev_ratio,
            test_ratio=test_ratio,
            seed=seed,
        ),
    )

    table = Table(title=f"Tlahtolli Release Built ({report.profile.value})")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right")
    table.add_row("Input records", f"{report.input_count:,}")
    table.add_row("Dropped (license gate)", f"{report.license_dropped:,}")
    table.add_row("Dropped (quality gate)", f"{report.quality_dropped:,}")
    table.add_row("Dropped (exact dedup)", f"{report.exact_dedup_dropped:,}")
    table.add_row("Dropped (near dedup)", f"{report.near_dedup_dropped:,}")
    table.add_row("Train split", f"{report.train_count:,}")
    table.add_row("Dev split", f"{report.dev_count:,}")
    table.add_row("Test split", f"{report.test_count:,}")
    console.print(table)
    console.print(f"[green]Artifacts written to:[/green] {report.output_dir}")
