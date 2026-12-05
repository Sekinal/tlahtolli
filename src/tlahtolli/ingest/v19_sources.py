"""Deterministic parsers for Tlahtolli v1.9 massive web, SEP 2026, and Pipil/Nawat corpora.

Covers:
1. ``allenai/MADLAD-400`` ``ngu`` & ``nhe`` (clean + noisy, 7.38M raw words; strictly verified
   Nahuatl paragraphs with transparent ``Domain.RELIGIOUS`` vs ``Domain.NEWS`` tagging).
2. ``Glot500`` Arrow IPC full ``ngu_Latn`` dataset (with transparent domain tagging).
3. ``Sigroy/NawaCoLex`` 30.6 MB structured SFM JSON (9 Pipil/Nawat ``ppl`` dictionaries &
   1,700+ full parallel ``ppl <-> ES`` sentences: Campbell 1985, Alan King 2011/2013,
   Ordóñez 2026, Hernández 2019, Aráuz 1960, Schultze Jena 1935, Todd 1953, Ramírez 2004).
4. CONALITEG SEP 2025/2026 born-digital indigenous textbooks (``.txt.json`` across all 9
   primary & secondary grades in Central Veracruz Nahuatl ``nlv``).
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pyarrow.ipc as pa_ipc

from tlahtolli.ingest.v16_sources import (
    EN_STOPWORDS as _EN_STOPWORDS,
)
from tlahtolli.ingest.v16_sources import (
    ES_STOPWORDS as _ES_STOPWORDS,
)
from tlahtolli.ingest.v16_sources import (
    stopword_ratio as _stopword_ratio,
)
from tlahtolli.ingest.v17_sources import is_strict_nahuatl as _is_strict_nahuatl
from tlahtolli.orthography import normalize_text
from tlahtolli.quality import has_ocr_garble
from tlahtolli.schema import (
    DatasetRecord,
    Domain,
    LanguageCode,
    NahuatlVariant,
    Orthography,
    SpdxLicense,
    Tier,
)

_WS_RE = re.compile(r"\s+")
_RELIGIOUS_RE = re.compile(
    r"\b(?:Jesús|Jesucristo|Cristo|Dios|Toteco|Toteotsin|Biblia|Evangelio|Mateo|Marcos|"
    r"Lucas|Corintios|Efesios|Génesis|Salmos|Jehová|Apóstol|Tlaixpantijkauan|Hechos|"
    r"Moisés|Zaqueo|Testamento|Jerusalén)\b",
    re.I,
)
_MADLAD_BOILERPLATE_RE = re.compile(
    r"(?:XIKTLAJTOLTI IKA|afrikáans albanés alemán|cookies|política de privacidad|"
    r"todos los derechos reservados|jw\.org|watch tower)",
    re.I,
)


def _domain_for_web_text(text: str) -> Domain:
    return Domain.RELIGIOUS if len(_RELIGIOUS_RE.findall(text)) >= 2 else Domain.NEWS


# ---------------------------------------------------------------------------
# 1. allenai/MADLAD-400 (ngu + nhe, clean + noisy; ODC-By -> research_all)
# ---------------------------------------------------------------------------


def parse_madlad400_dir(
    madlad_dir: Path,
    *,
    include_religious: bool = True,
    min_words: int = 8,
) -> list[DatasetRecord]:
    """Parse ``allenai/MADLAD-400`` ``*.jsonl.gz`` shards for ``ngu`` and ``nhe``."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "AllenAI — MADLAD-400 Multilingual Audited Dataset (ngu/nhe, ODC-By; research only)."
    )

    for gz_path in sorted(madlad_dir.glob("*.jsonl.gz")):
        stem = gz_path.name.replace(".jsonl.gz", "")
        var = NahuatlVariant.NGU if stem.startswith("ngu") else NahuatlVariant.NHE
        is_noisy = "noisy" in stem
        min_density = 0.30 if is_noisy else 0.25

        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
            for doc_idx, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                text = str(obj.get("text") or "")
                if not text:
                    continue
                doc_dom = _domain_for_web_text(text)
                if not include_religious and doc_dom == Domain.RELIGIOUS:
                    continue
                # MADLAD-400 stores literal "\n" escapes inside text
                text = text.replace("\\n", "\n")
                for raw_para in re.split(r"\n+", text):
                    if _MADLAD_BOILERPLATE_RE.search(raw_para):
                        continue
                    para = normalize_text(_WS_RE.sub(" ", raw_para).strip())
                    if not _is_strict_nahuatl(
                        para,
                        min_words=min_words,
                        min_nah_density=min_density,
                        max_es_ratio=0.14,
                        max_en_ratio=0.12,
                    ):
                        continue
                    key = para.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"madlad400_{stem}_{doc_idx // 25}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=para,
                            tgt_text=None,
                            variant=var,
                            orthography=Orthography.MIXED,
                            domain=doc_dom,
                            source=f"madlad400_{stem}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 2. Glot500 Arrow IPC Full Subset (ngu_Latn; research_all)
# ---------------------------------------------------------------------------


def parse_glot500_arrow_dir(
    glot_dir: Path,
    *,
    variant: NahuatlVariant = NahuatlVariant.NGU,
    include_religious: bool = True,
) -> list[DatasetRecord]:
    """Parse ``cis-lmu/glot500-c`` Arrow IPC files into cleanly domain-tagged records."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = "CIS-LMU — Glot500-c Nahuatl subset (research only)."

    for arrow_path in sorted(glot_dir.rglob("*.arrow")):
        with arrow_path.open("rb") as fh:
            tbl = pa_ipc.open_stream(fh).read_all()
        for idx, row in enumerate(tbl.to_pylist()):
            para = normalize_text(_WS_RE.sub(" ", str(row.get("text") or "").strip()))
            if not _is_strict_nahuatl(para, min_words=6, min_nah_density=0.25):
                continue
            dom = _domain_for_web_text(para)
            if not include_religious and dom == Domain.RELIGIOUS:
                continue
            key = para.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"glot500_{variant.value}_{idx // 50}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=para,
                    tgt_text=None,
                    variant=variant,
                    orthography=Orthography.TRADITIONAL,
                    domain=dom,
                    source=f"glot500_{variant.value}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 3. Sigroy/NawaCoLex — 9 Pipil/Nawat (ppl) Lexicons & Parallel Examples
# ---------------------------------------------------------------------------


def parse_nawacolex_json(json_path: Path) -> list[DatasetRecord]:
    """Parse ``Sigroy/NawaCoLex`` ``raw_lexicon.json`` (9 Pipil/Nawat ``ppl`` sources).

    Extracts:
    - Headword ``lx`` -> Spanish gloss ``gn`` / ``dn`` (``LEXICAL_MORPH``, ``ppl -> ES``)
    - Headword ``lx`` -> English gloss ``ge`` (``LEXICAL_MORPH``, ``ppl -> EN``)
    - Vernacular example ``xv`` -> Spanish translation ``xn`` (``PARALLEL_GOLD``, ``ppl -> ES``)
    - Vernacular example ``xv`` -> English translation ``xe`` (``PARALLEL_GOLD``, ``ppl -> EN``)
    - Standalone vernacular examples ``xv`` (``CPT_MONO``, ``ppl``)
    """
    if not json_path.exists():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    src_meta = {s["id"]: s.get("name", s["id"]) for s in data.get("sources", [])}
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str, str]] = set()
    seen_par: set[tuple[str, str, str]] = set()
    seen_mono: set[str] = set()

    for lex in data.get("lexicons", []):
        sid = str(lex.get("source_id", "nawacolex"))
        sname = src_meta.get(sid, sid)
        attr = f"NawaCoLex / {sname} — Pipil/Nawat (ppl) Lexicon & Corpus (research only)."
        dom_ex = Domain.RELIGIOUS if "nt_" in sid else Domain.LITERARY

        for r_idx, rec in enumerate(lex.get("records", [])):
            fields: dict[str, list[str]] = rec.get("fields") or {}
            hw = normalize_text(
                _WS_RE.sub(" ", str(rec.get("headword") or (fields.get("lx") or [""])[0]).strip())
            )
            bucket = hw[0].lower() if hw and hw[0].isalpha() else "x"

            # 1. Lexical glosses (ES from gn/dn, EN from ge)
            if hw and len(hw) >= 2 and not has_ocr_garble(hw):
                for es_raw in [*(fields.get("gn") or []), *(fields.get("dn") or [])]:
                    es = normalize_text(_WS_RE.sub(" ", str(es_raw).strip()))
                    if len(es) < 2 or has_ocr_garble(es):
                        continue
                    key = (hw.lower(), es.lower(), "es")
                    if key in seen_lex:
                        continue
                    seen_lex.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"nawacolex_{sid}_{bucket}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=hw,
                            tgt_text=es,
                            variant=NahuatlVariant.PPL,
                            orthography=Orthography.SEP,
                            domain=Domain.DICTIONARY,
                            source=f"nawacolex_{sid}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attr,
                        )
                    )
                for en_raw in fields.get("ge") or []:
                    en = normalize_text(_WS_RE.sub(" ", str(en_raw).strip()))
                    if len(en) < 2 or has_ocr_garble(en):
                        continue
                    key = (hw.lower(), en.lower(), "en")
                    if key in seen_lex:
                        continue
                    seen_lex.add(key)
                    records.append(
                        DatasetRecord(
                            doc_group=f"nawacolex_{sid}_{bucket}",
                            tier=Tier.LEXICAL_MORPH,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.EN,
                            src_text=hw,
                            tgt_text=en,
                            variant=NahuatlVariant.PPL,
                            orthography=Orthography.SEP,
                            domain=Domain.DICTIONARY,
                            source=f"nawacolex_{sid}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attr,
                        )
                    )

            # 2. Parallel example sentences (xv paired with xn [ES] / xe [EN])
            xvs = [
                normalize_text(_WS_RE.sub(" ", str(x).strip())) for x in (fields.get("xv") or [])
            ]
            xns = [
                normalize_text(_WS_RE.sub(" ", str(x).strip())) for x in (fields.get("xn") or [])
            ]
            xes = [
                normalize_text(_WS_RE.sub(" ", str(x).strip())) for x in (fields.get("xe") or [])
            ]
            for i, xv in enumerate(xvs):
                if len(xv.split()) < 3 or has_ocr_garble(xv):
                    continue
                paired = False
                if i < len(xns) and len(xns[i].split()) >= 3 and not has_ocr_garble(xns[i]):
                    pk = (xv.lower(), xns[i].lower(), "es")
                    if pk not in seen_par:
                        seen_par.add(pk)
                        records.append(
                            DatasetRecord(
                                doc_group=f"nawacolex_{sid}_ex_{r_idx // 25}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=LanguageCode.ES,
                                src_text=xv,
                                tgt_text=xns[i],
                                variant=NahuatlVariant.PPL,
                                orthography=Orthography.SEP,
                                domain=dom_ex,
                                source=f"nawacolex_{sid}_examples",
                                license=SpdxLicense.UNKNOWN,
                                attribution=attr,
                            )
                        )
                    paired = True
                if i < len(xes) and len(xes[i].split()) >= 3 and not has_ocr_garble(xes[i]):
                    pk = (xv.lower(), xes[i].lower(), "en")
                    if pk not in seen_par:
                        seen_par.add(pk)
                        records.append(
                            DatasetRecord(
                                doc_group=f"nawacolex_{sid}_ex_{r_idx // 25}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=LanguageCode.EN,
                                src_text=xv,
                                tgt_text=xes[i],
                                variant=NahuatlVariant.PPL,
                                orthography=Orthography.SEP,
                                domain=dom_ex,
                                source=f"nawacolex_{sid}_examples",
                                license=SpdxLicense.UNKNOWN,
                                attribution=attr,
                            )
                        )
                    paired = True
                if not paired and len(xv.split()) >= 5:
                    mk = xv.lower()
                    if mk not in seen_mono:
                        seen_mono.add(mk)
                        records.append(
                            DatasetRecord(
                                doc_group=f"nawacolex_{sid}_mono_{r_idx // 25}",
                                tier=Tier.CPT_MONO,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=None,
                                src_text=xv,
                                tgt_text=None,
                                variant=NahuatlVariant.PPL,
                                orthography=Orthography.SEP,
                                domain=dom_ex,
                                source=f"nawacolex_{sid}_mono",
                                license=SpdxLicense.UNKNOWN,
                                attribution=attr,
                            )
                        )
    return records


# ---------------------------------------------------------------------------
# 4. CONALITEG SEP 2025/2026 Born-Digital Indigenous Textbooks (.txt.json)
# ---------------------------------------------------------------------------


def parse_conaliteg_txt_json_dir(
    conaliteg_dir: Path,
    *,
    variant: NahuatlVariant = NahuatlVariant.NLV,
) -> list[DatasetRecord]:
    """Parse CONALITEG SEP 2025/2026 born-digital ``.txt.json`` Nahuatl textbooks."""
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "SEP / CONALITEG México (2025–2026) — Libros de Texto Gratuitos de Educación Indígena "
        "(Nawatl Central de Veracruz, nlv; research only)."
    )
    for jp in sorted(conaliteg_dir.glob("*.txt.json")):
        book_code = jp.name.replace(".txt.json", "")
        obj = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
        for p_idx, page_text in enumerate(obj.get("p") or []):
            raw = str(page_text or "").strip()
            if not raw:
                continue
            # Strip leading/trailing page numbers and normalize whitespace
            raw = re.sub(r"^\s*\d{1,3}\s+", "", raw)
            cleaned = normalize_text(_WS_RE.sub(" ", raw).strip())
            if len(cleaned.split()) < 10 or has_ocr_garble(cleaned):
                continue
            if (
                _stopword_ratio(cleaned, _ES_STOPWORDS) > 0.22
                or _stopword_ratio(cleaned, _EN_STOPWORDS) > 0.20
            ):
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            records.append(
                DatasetRecord(
                    doc_group=f"conaliteg_2026_{book_code}_p{p_idx // 8}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=cleaned,
                    tgt_text=None,
                    variant=variant,
                    orthography=Orthography.INALI,
                    domain=Domain.EDUCATIONAL,
                    source=f"conaliteg_2026_{book_code}",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records
