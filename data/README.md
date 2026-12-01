# Data Directory Layout

- `data/raw/` — Unmodified upstream downloads (gitignored; checksummed).
- `data/interim/` — Per-source canonicalized JSONL files before merging (gitignored).
- `data/gold/` — Tracked, native-verified Apache-2.0 gold and held-out benchmark JSONL files.
- `data/releases/` — Built, publishable HuggingFace-ready Parquet + manifest + Dataset Card outputs (gitignored).
