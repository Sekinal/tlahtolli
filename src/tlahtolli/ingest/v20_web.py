"""Deterministic parsers for Tlahtolli v2.0 live web corpora.

Covers:
1. Getty Digital Florentine Codex (all 12 books, 2,427 folios: Anderson & Dibble ``nci <-> EN``,
   López Austin & García Quintana ``nci <-> ES``, Lockhart 1993 Book 12 ``nci <-> EN/ES``,
   and Eduardo de la Cruz Cruz 2023 Eastern Huasteca ``nhe <-> ES/EN``).
2. Kaikki 2026 pre-parsed Wiktionary JSONL dumps (``CC-BY-SA-4.0``: 6 Spanish Wiktionary
   Nahuan variants + French Wiktionary ``Nahuatl classique``).
3. Early Nahuatl Library (``enl.wired-humanities.org``, 3-column trilingual ``nci <-> EN <-> ES``
   colonial manuscript tables).
4. University of Warsaw *Revitalizing Endangered Languages* trilingual Nahuatl literature.
5. ``jw.org`` 5-dialect living Nahuatl (``ncx``, ``ncj``, ``nch``, ``ngu``, ``nhk``) with
   1:1 ``id="pN"`` paragraph-aligned parallel Spanish (``NAH <-> ES``) and transparent
   ``Domain.RELIGIOUS`` vs ``Domain.NEWS`` tagging.
"""

from __future__ import annotations

import html as hmod
import json
import re
from pathlib import Path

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
_MD_FOOTNOTE_DEF_RE = re.compile(r"^\[\^\d+\]:.*$", re.M)
_MD_FOOTNOTE_REF_RE = re.compile(r"\[\^\d+\]")
_MD_SYNTAX_RE = re.compile(r"(?:^#+\s*|[*_`])", re.M)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_RELIGIOUS_RE = re.compile(
    r"\b(?:Jesús|Jesucristo|Cristo|Dios|Toteco|Toteotsin|Biblia|Evangelio|Mateo|Marcos|"
    r"Lucas|Corintios|Efesios|Génesis|Salmos|Jehová|Apóstol|Tlaixpantijkauan|Hechos|"
    r"Moisés|Testamento|Jerusalén|reino de dios|oración|biblia|teotlak|tlajtoltemakauaj)\b",
    re.I,
)


def _clean_getty_md(text: str) -> str:
    """Clean Getty Florentine Codex markdown (strip footnote defs/refs, entities, formatting)."""
    # Drop everything starting from the first footnote definition block ("[^1]: ...")
    fn_match = _MD_FOOTNOTE_DEF_RE.search(text)
    if fn_match:
        text = text[: fn_match.start()]
    text = _MD_FOOTNOTE_REF_RE.sub("", text)
    text = hmod.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MD_SYNTAX_RE.sub("", text)
    return normalize_text(_WS_RE.sub(" ", text).strip())


# ---------------------------------------------------------------------------
# 1. Getty Digital Florentine Codex (all 12 books, 2,427 folios)
# ---------------------------------------------------------------------------


def parse_getty_florentine_codex_jsonl(folios_path: Path) -> list[DatasetRecord]:
    """Parse Getty Digital Florentine Codex ``folios.jsonl`` across all 12 books."""
    if not folios_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    attr_base = (
        "Getty Research Institute — Digital Florentine Codex (Anderson & Dibble 1953–1982; "
        "López Austin & García Quintana 2000; Lockhart 1993; Alcántara Rojas & Navarrete "
        "Linares 2023; Cruz Cruz 2023; research only)."
    )

    for line in folios_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        book = int(obj.get("book") or 0)
        folio = str(obj.get("folio") or "")
        texts = obj.get("texts") or {}
        nah_items = texts.get("nahuatl_col") or []
        spa_items = texts.get("spanish_col") or []

        def _pick(items: list[dict[str, str]], substr: str) -> str:
            for it in items:
                if substr.lower() in str(it.get("choice") or "").lower():
                    return _clean_getty_md(str(it.get("markdown") or ""))
            return ""

        ad_nci = _pick(nah_items, "Nahuatl by Anderson & Dibble")
        ad_en = _pick(nah_items, "Nahuatl-to-English by Anderson & Dibble")
        la_es = _pick(spa_items, "Spanish by López Austin")
        lock_nci = _pick(nah_items, "Nahuatl by Lockhart 1993")
        lock_en = _pick(nah_items, "Nahuatl-to-English by Lockhart 1993")
        alc_es = _pick(nah_items, "Nahuatl-to-Spanish by Alcántara")
        cruz_nhe = _pick(nah_items, "Eastern Huasteca Nahuatl by Cruz Cruz")

        doc_grp = f"getty_florentine_b{book:02d}_{folio[:2]}"

        def _emit(
            src_txt: str,
            tgt_txt: str,
            tgt_lang: LanguageCode,
            variant: NahuatlVariant,
            ortho: Orthography,
            source_tag: str,
            grp: str = doc_grp,
        ) -> None:
            if (
                len(src_txt.split()) < 8
                or len(tgt_txt.split()) < 8
                or has_ocr_garble(src_txt)
                or has_ocr_garble(tgt_txt)
            ):
                return
            key = (src_txt.lower(), tgt_txt.lower(), tgt_lang.value)
            if key in seen_pairs:
                return
            seen_pairs.add(key)
            records.append(
                DatasetRecord(
                    doc_group=grp,
                    tier=Tier.PARALLEL_GOLD,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=tgt_lang,
                    src_text=src_txt,
                    tgt_text=tgt_txt,
                    variant=variant,
                    orthography=ortho,
                    domain=Domain.HISTORICAL,
                    source=source_tag,
                    license=SpdxLicense.UNKNOWN,
                    attribution=attr_base,
                )
            )

        if ad_nci:
            if ad_en:
                _emit(
                    ad_nci,
                    ad_en,
                    LanguageCode.EN,
                    NahuatlVariant.NCI,
                    Orthography.TRADITIONAL,
                    f"getty_florentine_b{book:02d}_da_en_nci",
                )
            if la_es:
                _emit(
                    ad_nci,
                    la_es,
                    LanguageCode.ES,
                    NahuatlVariant.NCI,
                    Orthography.TRADITIONAL,
                    f"getty_florentine_b{book:02d}_la_es_nci",
                )
        if lock_nci:
            if lock_en:
                _emit(
                    lock_nci,
                    lock_en,
                    LanguageCode.EN,
                    NahuatlVariant.NCI,
                    Orthography.TRADITIONAL,
                    "getty_florentine_b12_lockhart_en_nci",
                )
            if alc_es:
                _emit(
                    lock_nci,
                    alc_es,
                    LanguageCode.ES,
                    NahuatlVariant.NCI,
                    Orthography.TRADITIONAL,
                    "getty_florentine_b12_alcantara_es_nci",
                )
        if cruz_nhe:
            if alc_es or la_es:
                _emit(
                    cruz_nhe,
                    alc_es or la_es,
                    LanguageCode.ES,
                    NahuatlVariant.NHE,
                    Orthography.ACK,
                    "getty_florentine_b12_cruz_es_nhe",
                )
            if lock_en or ad_en:
                _emit(
                    cruz_nhe,
                    lock_en or ad_en,
                    LanguageCode.EN,
                    NahuatlVariant.NHE,
                    Orthography.ACK,
                    "getty_florentine_b12_cruz_en_nhe",
                )
    return records


# ---------------------------------------------------------------------------
# 2. Kaikki 2026 eswiktionary & frwiktionary (CC-BY-SA-4.0)
# ---------------------------------------------------------------------------


def _variant_for_kaikki_filename(name: str) -> NahuatlVariant:
    low = name.lower()
    if "clásico" in low or "classique" in low:
        return NahuatlVariant.NCI
    if "huastecacentral" in low:
        return NahuatlVariant.NCH
    if "huastecaoccidental" in low:
        return NahuatlVariant.NHW
    if "huastecaoriental" in low:
        return NahuatlVariant.NHE
    if "central" in low:
        return NahuatlVariant.NHN
    return NahuatlVariant.UNKNOWN


def parse_kaikki_2026_dir(kaikki_dir: Path) -> list[DatasetRecord]:
    """Parse Kaikki 2026 ``es_`` and ``fr_`` Wiktionary JSONL dumps (``CC-BY-SA-4.0``)."""
    if not kaikki_dir.is_dir():
        return []
    records: list[DatasetRecord] = []
    seen_lex: set[tuple[str, str, str, str]] = set()
    seen_ex: set[tuple[str, str, str]] = set()

    for jp in sorted(kaikki_dir.glob("*.jsonl")):
        is_fr = jp.name.startswith("fr_")
        tgt_lang = LanguageCode.FR if is_fr else LanguageCode.ES
        ed_label = "frwiktionary" if is_fr else "eswiktionary"
        var = _variant_for_kaikki_filename(jp.name)
        ortho = Orthography.ACK if "normalizada" in jp.name.lower() else Orthography.TRADITIONAL
        attr = f"Wiktionary contributors via Kaikki.org ({ed_label} 2026, CC-BY-SA-4.0)."

        for line in jp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            word = normalize_text(_WS_RE.sub(" ", str(obj.get("word") or "").strip()))
            if len(word) < 2 or has_ocr_garble(word):
                continue
            bucket = word.lstrip("-")[0].lower() if word.lstrip("-") else "x"

            for sense in obj.get("senses") or []:
                for gloss_raw in sense.get("glosses") or []:
                    gloss = normalize_text(_WS_RE.sub(" ", str(gloss_raw).strip()))
                    if len(gloss) < 2 or len(gloss) > 280 or has_ocr_garble(gloss):
                        continue
                    lk = (word.lower(), gloss.lower(), tgt_lang.value, var.value)
                    if lk not in seen_lex:
                        seen_lex.add(lk)
                        records.append(
                            DatasetRecord(
                                doc_group=f"kaikki26_{ed_label}_{var.value}_{bucket}",
                                tier=Tier.LEXICAL_MORPH,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=tgt_lang,
                                src_text=word,
                                tgt_text=gloss,
                                variant=var,
                                orthography=ortho,
                                domain=Domain.DICTIONARY,
                                source=f"kaikki_2026_{ed_label}_{var.value}",
                                license=SpdxLicense.CC_BY_SA_4_0,
                                attribution=attr,
                            )
                        )
                for ex in sense.get("examples") or []:
                    ex_nah = normalize_text(_WS_RE.sub(" ", str(ex.get("text") or "").strip()))
                    ex_tr = normalize_text(
                        _WS_RE.sub(" ", str(ex.get("translation") or "").strip())
                    )
                    if (
                        len(ex_nah.split()) >= 3
                        and len(ex_tr.split()) >= 3
                        and not has_ocr_garble(ex_nah)
                        and not has_ocr_garble(ex_tr)
                    ):
                        ek = (ex_nah.lower(), ex_tr.lower(), tgt_lang.value)
                        if ek not in seen_ex:
                            seen_ex.add(ek)
                            records.append(
                                DatasetRecord(
                                    doc_group=f"kaikki26_{ed_label}_{var.value}_ex_{bucket}",
                                    tier=Tier.PARALLEL_GOLD,
                                    src_lang=LanguageCode.NAH,
                                    tgt_lang=tgt_lang,
                                    src_text=ex_nah,
                                    tgt_text=ex_tr,
                                    variant=var,
                                    orthography=ortho,
                                    domain=Domain.DICTIONARY,
                                    source=f"kaikki_2026_{ed_label}_{var.value}_examples",
                                    license=SpdxLicense.CC_BY_SA_4_0,
                                    attribution=attr,
                                )
                            )
    return records


# ---------------------------------------------------------------------------
# 3. Early Nahuatl Library (enl.wired-humanities.org, 3-column tables)
# ---------------------------------------------------------------------------


def parse_enl_oregon_manuscripts(jsonl_path: Path) -> list[DatasetRecord]:
    """Parse Early Nahuatl Library HTML manuscripts (``nci <-> EN`` and ``nci <-> ES``)."""
    if not jsonl_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()
    attribution = (
        "University of Oregon Wired Humanities — Early Nahuatl Library "
        "(enl.wired-humanities.org; research only)."
    )

    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        slug = str(obj.get("slug") or "doc").strip("/")
        raw_html = str(obj.get("html") or "")
        for tr_html in re.findall(r"<tr[^>]*>(.*?)</tr>", raw_html, re.S | re.I):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", tr_html, re.S | re.I)
            if len(tds) < 2:
                continue
            cells = [
                normalize_text(_WS_RE.sub(" ", hmod.unescape(_HTML_TAG_RE.sub(" ", td))).strip())
                for td in tds
            ]
            # Drupal ENL tables often have a leading empty thumbnail/folio column (4 cells)
            if len(cells) >= 4 and not cells[0]:
                cells = cells[1:]
            editorial_re = re.compile(
                r"\[(?:Transcription|Translation) of the Nahuatl[^\]]+\]\s*", re.I
            )
            nah = editorial_re.sub("", cells[0]).strip()
            en = editorial_re.sub("", cells[1]).strip() if len(cells) >= 2 else ""
            es = editorial_re.sub("", cells[2]).strip() if len(cells) >= 3 else ""
            if (
                len(nah.split()) < 6
                or has_ocr_garble(nah)
                or not _is_strict_nahuatl(
                    nah, min_words=6, min_nah_density=0.18, max_en_ratio=0.16, max_es_ratio=0.28
                )
            ):
                continue

            emitted = False
            for tr_txt, tgt_lang in ((en, LanguageCode.EN), (es, LanguageCode.ES)):
                if len(tr_txt.split()) >= 5 and not has_ocr_garble(tr_txt):
                    k = (nah.lower(), tr_txt.lower(), tgt_lang.value)
                    if k not in seen:
                        seen.add(k)
                        records.append(
                            DatasetRecord(
                                doc_group=f"enl_oregon_{slug}",
                                tier=Tier.PARALLEL_GOLD,
                                src_lang=LanguageCode.NAH,
                                tgt_lang=tgt_lang,
                                src_text=nah,
                                tgt_text=tr_txt,
                                variant=NahuatlVariant.NCI,
                                orthography=Orthography.TRADITIONAL,
                                domain=Domain.HISTORICAL,
                                source="enl_wired_humanities_nci",
                                license=SpdxLicense.UNKNOWN,
                                attribution=attribution,
                            )
                        )
                    emitted = True
            if not emitted:
                k = (nah.lower(), "", "mono")
                if k not in seen:
                    seen.add(k)
                    records.append(
                        DatasetRecord(
                            doc_group=f"enl_oregon_{slug}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=nah,
                            tgt_text=None,
                            variant=NahuatlVariant.NCI,
                            orthography=Orthography.TRADITIONAL,
                            domain=Domain.HISTORICAL,
                            source="enl_wired_humanities_nci",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attribution,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 4. University of Warsaw Revitalizing Endangered Languages (UW Literature)
# ---------------------------------------------------------------------------


def parse_uw_revitalization_articles(jsonl_path: Path) -> list[DatasetRecord]:
    """Parse trilingual Nahuatl literature & essays from ``revitalization.al.uw.edu.pl``."""
    if not jsonl_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    attribution = (
        "University of Warsaw / IDIEZ — Revitalizing Endangered Languages Nahuatl Portal "
        "(revitalization.al.uw.edu.pl; research only)."
    )

    for idx, line in enumerate(
        jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        if not line.strip():
            continue
        obj = json.loads(line)
        slug = str(obj.get("path") or f"art_{idx}").strip("/").split("/")[-1][:32]
        nah = normalize_text(_WS_RE.sub(" ", hmod.unescape(str(obj.get("nah") or ""))).strip())
        es = normalize_text(_WS_RE.sub(" ", hmod.unescape(str(obj.get("esp") or ""))).strip())
        en = normalize_text(_WS_RE.sub(" ", hmod.unescape(str(obj.get("eng") or ""))).strip())

        if (
            len(nah.split()) < 15
            or has_ocr_garble(nah)
            or not _is_strict_nahuatl(
                nah, min_words=15, min_nah_density=0.22, max_es_ratio=0.16, max_en_ratio=0.14
            )
        ):
            continue
        k = nah.lower()
        if k in seen:
            continue
        seen.add(k)

        emitted = False
        for tr_txt, tgt_lang, stop_set in (
            (es, LanguageCode.ES, _ES_STOPWORDS),
            (en, LanguageCode.EN, _EN_STOPWORDS),
        ):
            if (
                len(tr_txt.split()) >= 15
                and not has_ocr_garble(tr_txt)
                and tr_txt.lower() != k
                and _stopword_ratio(tr_txt, stop_set) >= 0.16
            ):
                records.append(
                    DatasetRecord(
                        doc_group=f"uw_revitalization_{slug}",
                        tier=Tier.PARALLEL_GOLD,
                        src_lang=LanguageCode.NAH,
                        tgt_lang=tgt_lang,
                        src_text=nah,
                        tgt_text=tr_txt,
                        variant=NahuatlVariant.NHE,
                        orthography=Orthography.ACK,
                        domain=Domain.LITERARY,
                        source="uw_revitalization_idiez_nhe",
                        license=SpdxLicense.UNKNOWN,
                        attribution=attribution,
                    )
                )
                emitted = True
        if not emitted:
            records.append(
                DatasetRecord(
                    doc_group=f"uw_revitalization_{slug}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=nah,
                    tgt_text=None,
                    variant=NahuatlVariant.NHE,
                    orthography=Orthography.ACK,
                    domain=Domain.LITERARY,
                    source="uw_revitalization_idiez_nhe",
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 5. jw.org 5-Dialect Living Nahuatl + 1:1 Paragraph-Aligned Parallel Spanish
# ---------------------------------------------------------------------------


def parse_jw_5dialects_dir(
    jw_dir: Path,
    *,
    es_cache_path: Path | None = None,
) -> list[DatasetRecord]:
    """Parse ``jw_{nhk,ngu,nch,ncx,ncj}.jsonl`` aligned 1:1 by ``id="pN"`` with Spanish cache."""
    if not jw_dir.is_dir():
        return []
    es_map: dict[str, dict[str, str]] = {}
    if es_cache_path and es_cache_path.exists():
        for line in es_cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("url") and obj.get("pids"):
                es_map[str(obj["url"])] = obj["pids"]

    code_to_var = {
        "ncx": NahuatlVariant.NCX,
        "ncj": NahuatlVariant.NCJ,
        "nch": NahuatlVariant.NCH,
        "ngu": NahuatlVariant.NGU,
        "nhk": NahuatlVariant.NHK,
    }
    records: list[DatasetRecord] = []
    seen: set[tuple[str, str, str]] = set()

    for code, var in code_to_var.items():
        jp = jw_dir / f"jw_{code}.jsonl"
        if not jp.exists():
            continue
        attr = f"JW.org living Nahuatl corpus ({code} / {var.value}; research only)."
        for doc_idx, line in enumerate(
            jp.read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            if not line.strip():
                continue
            obj = json.loads(line)
            pids: dict[str, str] = obj.get("pids") or {}
            if not pids:
                continue
            es_url = str(obj.get("es_url") or "")
            es_pids = es_map.get(es_url, {})
            full_doc = " ".join(pids.values())
            dom = Domain.RELIGIOUS if len(_RELIGIOUS_RE.findall(full_doc)) >= 2 else Domain.NEWS

            for pid, raw_nah in pids.items():
                if "%%" in raw_nah:
                    continue
                nah = normalize_text(_WS_RE.sub(" ", raw_nah).strip())
                # Isthmus-Cosoleacaque (nhk) is a Gulf t-dialect (using t/iga/wan/underbar vowels
                # instead of Central tl/hu/qu markers), so relax tl-density while still strictly
                # rejecting Spanish/English fallback paragraphs.
                min_dens = 0.04 if code == "nhk" else 0.22
                max_es = 0.22 if code == "nhk" else 0.16
                if not _is_strict_nahuatl(
                    nah,
                    min_words=5,
                    min_nah_density=min_dens,
                    max_es_ratio=max_es,
                    max_en_ratio=0.12,
                ):
                    continue
                raw_es = es_pids.get(pid, "")
                es = normalize_text(_WS_RE.sub(" ", raw_es).strip()) if raw_es else ""
                if (
                    es
                    and "%%" not in es
                    and len(es.split()) >= 4
                    and not has_ocr_garble(es)
                    and _stopword_ratio(es, _ES_STOPWORDS) >= 0.14
                ):
                    k = (var.value, nah.lower(), es.lower())
                    if k in seen:
                        continue
                    seen.add(k)
                    records.append(
                        DatasetRecord(
                            doc_group=f"jw_{code}_{doc_idx // 5}",
                            tier=Tier.PARALLEL_GOLD,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=LanguageCode.ES,
                            src_text=nah,
                            tgt_text=es,
                            variant=var,
                            orthography=Orthography.SEP,
                            domain=dom,
                            source=f"jw_org_{code}_es",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attr,
                        )
                    )
                else:
                    k = (var.value, nah.lower(), "")
                    if k in seen:
                        continue
                    seen.add(k)
                    records.append(
                        DatasetRecord(
                            doc_group=f"jw_{code}_{doc_idx // 5}",
                            tier=Tier.CPT_MONO,
                            src_lang=LanguageCode.NAH,
                            tgt_lang=None,
                            src_text=nah,
                            tgt_text=None,
                            variant=var,
                            orthography=Orthography.SEP,
                            domain=dom,
                            source=f"jw_org_{code}",
                            license=SpdxLicense.UNKNOWN,
                            attribution=attr,
                        )
                    )
    return records


# ---------------------------------------------------------------------------
# 6. Modern Living Nahuatl Portals (Circulo de Poesia + nahuatl.org.mx)
# ---------------------------------------------------------------------------


def parse_wp_nahuatl_posts_jsonl(
    jsonl_path: Path,
    *,
    source_name: str,
    domain: Domain,
    attribution: str,
    min_words: int = 5,
) -> list[DatasetRecord]:
    """Parse WordPress REST API post dumps into verified modern Nahuatl records."""
    if not jsonl_path.exists():
        return []
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        obj = json.loads(line)
        pid = obj.get("id", "0")
        content = str(obj.get("content") or "")
        for raw_p in re.findall(r"<(?:p|li|td)[^>]*>(.*?)</(?:p|li|td)>", content, re.S | re.I):
            txt = normalize_text(
                _WS_RE.sub(" ", hmod.unescape(_HTML_TAG_RE.sub(" ", raw_p))).strip()
            )
            if not _is_strict_nahuatl(
                txt,
                min_words=min_words,
                min_nah_density=0.24,
                max_es_ratio=0.14,
                max_en_ratio=0.12,
            ):
                continue
            k = txt.lower()
            if k in seen:
                continue
            seen.add(k)
            records.append(
                DatasetRecord(
                    doc_group=f"{source_name}_{pid}",
                    tier=Tier.CPT_MONO,
                    src_lang=LanguageCode.NAH,
                    tgt_lang=None,
                    src_text=txt,
                    tgt_text=None,
                    variant=NahuatlVariant.UNKNOWN,
                    orthography=Orthography.MIXED,
                    domain=domain,
                    source=source_name,
                    license=SpdxLicense.UNKNOWN,
                    attribution=attribution,
                )
            )
    return records
