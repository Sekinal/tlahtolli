"""Universal Dependencies CoNLL-U ingestor for morphologically glossed Nahuatl treebanks.

Supports `CC-BY-SA-4.0` UD treebanks such as:
- `UD_Highland_Puebla_Nahuatl-ITML` (`azz`)
- `UD_Western_Sierra_Puebla_Nahuatl-MesoTree` (`nhi`)
- `UD_Classical_Nahuatl-FloCo` (`nci`)

These corpora are strictly tagged `SpdxLicense.CC_BY_SA_4_0` so they are included in
`--profile open_share_alike` and `research_all`, and NEVER leak into `--profile apache2`.
"""

from __future__ import annotations

from pathlib import Path

from tlahtolli.orthography import normalize_text
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)


def _format_morph_gloss(tokens: list[tuple[str, str, str, str]]) -> str | None:
    """Render compact token-level `form(lemma/UPOS/feats)` morphological gloss."""
    if not tokens:
        return None
    parts: list[str] = []
    for form, lemma, upos, feats in tokens:
        if upos == "PUNCT":
            continue
        if feats and feats != "_":
            parts.append(f"{form}[{lemma}:{upos}|{feats}]")
        else:
            parts.append(f"{form}[{lemma}:{upos}]")
    return " ".join(parts) if parts else None


def parse_conllu_treebank(
    conllu_path: Path,
    *,
    source: str,
    variant: NahuatlVariant,
    attribution: str,
    license_spdx: SpdxLicense = SpdxLicense.CC_BY_SA_4_0,
    domain: Domain = Domain.CONVERSATIONAL,
    orthography: Orthography = Orthography.UNKNOWN,
    prefer_norm: bool = False,
) -> list[DatasetRecord]:
    """Parse a UD `.conllu` file into parallel/mono records with morphological glosses.

    - Sentences with `# text[spa] = ...` emit `ES -> NAH` `Tier.PARALLEL_SILVER` records.
    - Sentences with `# text[eng] = ...` emit `EN -> NAH` `Tier.PARALLEL_SILVER` records.
    - Sentences without translations emit `NAH` `Tier.CPT_MONO` records.
    - When `prefer_norm=True` (e.g. Florentine Codex `FloCo`), uses `# text[norm] = ...`
      when present, falling back to `# text = ...`.
    - Every record carries the full token-level lemma/UPOS/morphological features in `morph_gloss`.
    """
    raw = conllu_path.read_text(encoding="utf-8")
    blocks = [blk.strip() for blk in raw.split("\n\n") if blk.strip()]
    records: list[DatasetRecord] = []

    for blk_idx, block in enumerate(blocks):
        sent_id = f"s{blk_idx:05d}"
        nah_text = ""
        nah_norm = ""
        es_text = ""
        en_text = ""
        tokens: list[tuple[str, str, str, str]] = []

        for line in block.splitlines():
            if line.startswith("#"):
                meta = line[1:].strip()
                if meta.startswith("sent_id ="):
                    sent_id = meta.split("=", 1)[1].strip()
                elif meta.startswith("text ="):
                    nah_text = normalize_text(meta.split("=", 1)[1].strip())
                elif meta.startswith("text[norm] ="):
                    nah_norm = normalize_text(meta.split("=", 1)[1].strip())
                elif meta.startswith(("text[spa] =", "text_es =", "translation_es =")):
                    es_text = normalize_text(meta.split("=", 1)[1].strip())
                elif meta.startswith(("text[eng] =", "text_en =", "translation_en =")):
                    en_text = normalize_text(meta.split("=", 1)[1].strip())
            else:
                cols = line.split("\t")
                if len(cols) >= 6 and "-" not in cols[0] and "." not in cols[0]:
                    tokens.append((cols[1], cols[2], cols[3], cols[5]))

        chosen_nah = nah_norm if (prefer_norm and nah_norm) else nah_text
        if not chosen_nah:
            continue

        # Group by document prefix before ':' in sent_id (e.g. 'ALIMG:998' -> 'ALIMG')
        doc_part = sent_id.split(":", 1)[0] if ":" in sent_id else f"blk_{blk_idx // 25:04d}"
        doc_group = f"{source}:{doc_part}"
        morph_gloss = _format_morph_gloss(tokens)

        emitted_parallel = False
        if es_text:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.ES,
                    tgt_lang=LanguageCode.NAH,
                    src_text=es_text,
                    tgt_text=chosen_nah,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=morph_gloss,
                )
            )
            emitted_parallel = True

        if en_text:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.PARALLEL_SILVER,
                    src_lang=LanguageCode.EN,
                    tgt_lang=LanguageCode.NAH,
                    src_text=en_text,
                    tgt_text=chosen_nah,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=morph_gloss,
                )
            )
            emitted_parallel = True

        if not emitted_parallel:
            records.append(
                DatasetRecord(
                    doc_group=doc_group,
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    src_text=chosen_nah,
                    variant=variant,
                    orthography=orthography,
                    domain=domain,
                    source=source,
                    attribution=attribution,
                    license=license_spdx,
                    morph_gloss=morph_gloss,
                )
            )

    return records
