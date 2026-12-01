"""Curated registry of Nahuatl corpora with explicit SPDX license hygiene.

Every upstream source is recorded with its honest license status so release builds
under `--profile apache2` never accidentally redistribute Share-Alike, Non-Commercial,
or unverified third-party texts.
"""

from __future__ import annotations

from dataclasses import dataclass

from tlahtolli.schema import (
    Domain,
    LicenseCompatibility,
    NahuatlVariant,
    Orthography,
    ReleaseProfile,
    SpdxLicense,
    Tier,
    is_allowed_in_profile,
    license_compatibility,
)


@dataclass(frozen=True, slots=True)
class CorpusSource:
    """Metadata describing an upstream Nahuatl text or parallel corpus."""

    slug: str
    name: str
    tier: Tier
    default_variant: NahuatlVariant
    default_orthography: Orthography
    domain: Domain
    license: SpdxLicense
    attribution: str
    url: str
    hf_dataset_id: str | None = None
    notes: str = ""

    @property
    def compatibility(self) -> LicenseCompatibility:
        return license_compatibility(self.license)

    def allowed_in(self, profile: ReleaseProfile) -> bool:
        return is_allowed_in_profile(self.license, profile)


CORPUS_REGISTRY: tuple[CorpusSource, ...] = (
    CorpusSource(
        slug="tlahtolli_gold",
        name="Tlahtolli Native-Verified Gold Corpus",
        tier=Tier.PARALLEL_GOLD,
        default_variant=NahuatlVariant.NHE,
        default_orthography=Orthography.INALI,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.APACHE_2_0,
        attribution="Tlahtolli Contributors (Apache-2.0)",
        url="https://github.com/tlahtolli",
        notes=(
            "Original curated gold translations (conversational, idioms, morphology, modern) "
            "authored and verified for Tlahtolli under Apache-2.0."
        ),
    ),
    CorpusSource(
        slug="tlahtolli_eval",
        name="Tlahtolli Held-Out Multi-Variant Benchmark",
        tier=Tier.EVAL_HOLDOUT,
        default_variant=NahuatlVariant.NHE,
        default_orthography=Orthography.INALI,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.APACHE_2_0,
        attribution="Tlahtolli Contributors (Apache-2.0)",
        url="https://github.com/tlahtolli",
        notes="Strictly held-out evaluation split; never used for training or tuning.",
    ),
    CorpusSource(
        slug="udhr_un_nhn",
        name="UN Universal Declaration of Human Rights — Central Nahuatl (nhn <-> es/en)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NHN,
        default_orthography=Orthography.SEP,
        domain=Domain.CIVIC,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="UN OHCHR (UDHR Public Domain text via unicode-org/udhr)",
        url="https://github.com/unicode-org/udhr",
        notes="Clean 1:1 article-aligned trilingual (nhn/es/en) civic corpus; Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="mx_constitucion_nah_2010",
        name="Constitución Política de los Estados Unidos Mexicanos en Náhuatl (Senado 2010)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NHE,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.CIVIC,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Senado de la República (2010); Natalio Hernández Hernández & Zósimo Hernández "
            "Ramírez. Official statutory translation (LFDA Art. 14 VIII, Public Domain)."
        ),
        url="https://dili.inpi.gob.mx/wp-content/uploads/2022/04/constitucion_politca_estados_unidos_mexicanos_nahuatl.pdf",
        notes="Statutory articles 1-136 only (prefaces pp. 1-14 excluded); Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="escazu_agreement_nah",
        name="Acuerdo Regional de Escazú (Versión en Náhuatl, INPI)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.AZZ,
        default_orthography=Orthography.SEP,
        domain=Domain.CIVIC,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Acuerdo Regional de Escazú (INPI / UN CEPAL; LFDA Art. 14 VIII, Public Domain)."
        ),
        url="https://dili.inpi.gob.mx/wp-content/uploads/2022/06/nahuatl-acuerdo-de-escazu-inpi.pdf",
        notes=(
            "Official international treaty text in Highland Puebla Nahuatl "
            "(azz <-> es/en); Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="undrip_istmo_nhx",
        name="UN Declaration on the Rights of Indigenous Peoples — Isthmus-Mecayapan Nahuatl (nhx)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NHX,
        default_orthography=Orthography.SEP,
        domain=Domain.CIVIC,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "UN Declaration on the Rights of Indigenous Peoples (A/RES/61/295, Public Domain); "
            "Isthmus-Mecayapan Nahuatl (nhx) translation by Otilio Valencia de la Cruz."
        ),
        url="https://documents.un.org/api/symbol/access?s=A/RES/61/295&l=es&t=pdf",
        notes=(
            "1:1 aligned Articles 1-46 (nhx <-> es/en; editorial prologue pp. 1-4 excluded); "
            "Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="rig_veda_americanus_1890",
        name="Rig Veda Americanus — Sacred Songs of the Ancient Mexicans (Brinton 1890)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.HISTORICAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Daniel G. Brinton (1890), Public Domain (Project Gutenberg #14993 / Archive.org)."
        ),
        url="https://archive.org/details/rigvedaamericanu00brin",
        notes=(
            "Classical Nahuatl hymns with Nahuatl glosses and English translations; "
            "Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="ancient_nahuatl_poetry_1887",
        name="Ancient Nahuatl Poetry — XXVII Ancient Mexican Poems & Vocabulary (Brinton 1887)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.LITERARY,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Daniel G. Brinton (1887), Public Domain (Project Gutenberg #12219 / Archive.org)."
        ),
        url="https://archive.org/details/ancientnahuatlpo12219gut",
        notes=(
            "27 Classical Nahuatl poems with English translations plus vocabulary/etymologies; "
            "Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="molina_1571_vocabulario",
        name="Vocabulario en lengua castellana y mexicana (Fray Alonso de Molina, 1571)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Fray Alonso de Molina (1571), Public Domain (Internet Archive vocabularioenlen00moli)."
        ),
        url="https://archive.org/details/vocabularioenlen00moli",
        notes=(
            "Foundational 16th-century Spanish<->Classical Nahuatl lexicon; VLM OCR traces "
            "persisted in data/ocr_traces/molina_1571/ for future Nahuatl OCR training."
        ),
    ),
    CorpusSource(
        slug="chimalpopoca_1869_epitome",
        name="Epítome ó modo fácil de aprender el idioma Nahuatl (Chimalpopoca, 1869)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "Faustino Galicia Chimalpopoca (1869), Public Domain "
            "(Internet Archive eptomemodof00chim)."
        ),
        url="https://archive.org/details/eptomemodof00chim",
        notes=(
            "19th-century Nahua-authored grammar & bilingual dialogues; VLM OCR traces "
            "persisted in data/ocr_traces/chimalpopoca_1869/."
        ),
    ),
    CorpusSource(
        slug="lexibank_davletshin_aztecan",
        name="Lexibank Davletshin Proto-Aztecan / Nahuan Comparative Lexicon (CC-BY-4.0)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_4_0,
        attribution="Albert Davletshin (2012) via Lexibank/CLDF (CC-BY-4.0).",
        url="https://github.com/lexibank/davletshinaztecan",
        notes="Multi-dialect CLDF lexicon covering nci, ncj, nhx, nhg, nhc; Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="lexibank_utoaztecan",
        name="Lexibank Uto-Aztecan Nahuan Subset (nci/nhg/azz, CC-BY-4.0)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_4_0,
        attribution="Greenhill et al. (2023) Uto-Aztecan CLDF via Lexibank (CC-BY-4.0).",
        url="https://github.com/lexibank/utoaztecan",
        notes="Nahuan subset (nci, nhg, azz) from Uto-Aztecan CLDF; Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="lexibank_ids_azz",
        name="Intercontinental Dictionary Series — Sierra de Zacapoaxtla Nahuatl (azz, CC-BY-4.0)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.AZZ,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_4_0,
        attribution=(
            "Intercontinental Dictionary Series (IDS) — Sierra de Zacapoaxtla Nahuatl "
            "(Key & Key; CC-BY-4.0)."
        ),
        url="https://github.com/intercontinental-dictionary-series/ids",
        notes="1,418 morphologically segmented azz concepts in CLDF format; Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="google_smol_gatitos_nhe",
        name="Google Research SMOL / GATITOS Eastern Huasteca Nahuatl Lexicon (CC-BY-4.0)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.NHE,
        default_orthography=Orthography.SEP,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_4_0,
        attribution=(
            "Google Research SMOL / GATITOS (Jones et al., 2023; Caswell et al., 2025; CC-BY-4.0)."
        ),
        url="https://huggingface.co/datasets/google/smol",
        hf_dataset_id="google/smol",
        notes=(
            "High-coverage human-curated EN <-> nhe bilingual lexicon (~7k pairs); "
            "CC-BY-4.0, Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="undrip_huasteca_nch",
        name="UN Declaration on the Rights of Indigenous Peoples — Huasteca Hidalguense (nch)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NCH,
        default_orthography=Orthography.SEP,
        domain=Domain.CIVIC,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution=(
            "UN Declaration on the Rights of Indigenous Peoples (A/RES/61/295, Public Domain); "
            "Huasteca Hidalguense Nahuatl (nch) official statutory translation (LFDA Art. 14 VIII)."
        ),
        url="https://dili.inpi.gob.mx/wp-content/uploads/2022/04/declaracion_onu_pueblos_indigenas_nahuatl_huasteca.pdf",
        notes=(
            "1:1 aligned Articles 1-46 (nch <-> es/en; editorial prologue pp. 1-14 excluded); "
            "Apache-2.0 safe."
        ),
    ),
    CorpusSource(
        slug="opus_translatewiki",
        name="OPUS translatewiki Software Localization (nah <-> es/en, CC-BY-3.0)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_3_0,
        attribution="translatewiki.net Contributors via OPUS v2025-01-01 (CC-BY-3.0).",
        url="https://opus.nlpl.eu/translatewiki-v2025-01-01.php",
        notes="Modern software/web UI parallel corpus (~4.4k pairs); CC-BY-3.0, Apache-2.0 safe.",
    ),
    CorpusSource(
        slug="opus_mozilla_l10n",
        name="OPUS Mozilla-I10n Highland Puebla Nahuatl (azz <-> es/en, MPL-2.0)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.AZZ,
        default_orthography=Orthography.SEP,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.MPL_2_0,
        attribution="Mozilla Localization Contributors via OPUS Mozilla-I10n v1 (MPL-2.0).",
        url="https://opus.nlpl.eu/Mozilla-I10n-v1.php",
        notes=(
            "Modern Firefox/tech UI parallel pairs in azz (~1.6k pairs); "
            "MPL-2.0 (open_share_alike)."
        ),
    ),
    CorpusSource(
        slug="opus_wikimedia",
        name="OPUS Wikimedia Parallel Corpus (nah <-> es/en, CC-BY-SA-4.0)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.ENCYCLOPEDIC,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Wikimedia Parallel Corpus via OPUS v20260327 (CC-BY-SA-4.0).",
        url="https://opus.nlpl.eu/wikimedia-v20260327.php",
        notes="Wikipedia aligned sentence pairs; CC-BY-SA-4.0 (open_share_alike).",
    ),
    CorpusSource(
        slug="common_voice_ncx",
        name="Mozilla Common Voice Scripted Speech — Central Puebla Nahuatl (ncx)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NCX,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC0_1_0,
        attribution="Mozilla Common Voice Contributors (CC0-1.0)",
        url="https://mozilladatacollective.com/datasets/cmu61xf6600mznq07i6cn4vhg",
        notes=(
            "Clean CC0-1.0 modern Nahuatl sentences (CV 27.0, 231.9 MB on Mozilla Data "
            "Collective; sign-in required). Apache-2.0 safe for CPT & back-translation."
        ),
    ),
    CorpusSource(
        slug="common_voice_nhi",
        name="Mozilla Common Voice Scripted Speech — Western Sierra Puebla Nahuatl (nhi)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NHI,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC0_1_0,
        attribution="Mozilla Common Voice Contributors (CC0-1.0)",
        url="https://mozilladatacollective.com/datasets/cmu61xf6600mznq07i6cn4vhg",
        notes=(
            "Clean CC0-1.0 modern Nahuatl sentences (CV 27.0, 231.9 MB on Mozilla Data "
            "Collective; sign-in required). Apache-2.0 safe for CPT & back-translation."
        ),
    ),
    CorpusSource(
        slug="tatoeba_nah",
        name="Tatoeba Parallel Sentences (nah/nci/nhe <-> es/en)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_2_0_FR,
        attribution="Tatoeba Contributors (CC-BY-2.0-FR)",
        url="https://tatoeba.org/en/downloads",
        notes=(
            "Per-sentence attribution available; requires variant/orthography tagging "
            "(mixes Classical and modern contributions)."
        ),
    ),
    CorpusSource(
        slug="classical_pd_codices",
        name="Public-Domain 16th-17th Century Classical Nahuatl Texts (nci)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.HISTORICAL,
        license=SpdxLicense.PUBLIC_DOMAIN,
        attribution="Historical Public Domain (16th-17th c. Nahuatl manuscripts / PD editions)",
        url="https://nahuatl.wired-humanities.org/",
        notes=(
            "Historical texts out of copyright (e.g., Molina 1571, Carochi 1645, colonial annals). "
            "Verify that specific digital transcriptions carry PD/CC0/CC-BY terms before ingestion."
        ),
    ),
    CorpusSource(
        slug="ud_azz_itml",
        name="Universal Dependencies Highland Puebla Nahuatl-ITML (azz <-> es + morph)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.AZZ,
        default_orthography=Orthography.SEP,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution=(
            "Universal Dependencies Highland Puebla Nahuatl-ITML Contributors (CC-BY-SA-4.0)"
        ),
        url="https://github.com/UniversalDependencies/UD_Highland_Puebla_Nahuatl-ITML",
        notes=(
            "CC-BY-SA-4.0: morphologically annotated + Spanish-translated modern Highland Puebla "
            "Nahuatl. Included in `open_share_alike`, excluded from strict `apache2`."
        ),
    ),
    CorpusSource(
        slug="ud_nhi_mesotree",
        name="Universal Dependencies Western Sierra Puebla Nahuatl-MesoTree (nhi <-> es + morph)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NHI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution=(
            "Universal Dependencies Western Sierra Puebla Nahuatl-MesoTree Contributors "
            "(CC-BY-SA-4.0)"
        ),
        url="https://github.com/UniversalDependencies/UD_Western_Sierra_Puebla_Nahuatl-MesoTree",
        notes=(
            "CC-BY-SA-4.0: morphologically annotated + Spanish-translated modern Western Sierra "
            "Puebla Nahuatl. Included in `open_share_alike`, excluded from strict `apache2`."
        ),
    ),
    CorpusSource(
        slug="wikipedia_nah",
        name="Nahuatl Wikipedia (nah.wikipedia.org)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.ENCYCLOPEDIC,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Wikipedia Contributors (CC-BY-SA-4.0)",
        url="https://dumps.wikimedia.org/nahwiki/",
        notes=(
            "CC-BY-SA-4.0: excluded from strict Apache-2.0 releases; allowed in "
            "`open_share_alike` or local CPT. Needs aggressive stub/bot/Spanish filtering."
        ),
    ),
    CorpusSource(
        slug="wiktionary_nah",
        name="Wiktionary Nahuatl Lexical Entries",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Wiktionary Contributors (CC-BY-SA-4.0)",
        url="https://dumps.wikimedia.org/",
        notes="Rich etymologies, morphological roots, and lemma pairs; CC-BY-SA-4.0.",
    ),
    CorpusSource(
        slug="eswiktionary_nah",
        name="Spanish Wiktionary Multi-Variant Nahuatl Entries (25+ ISO 639-3 variants)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Spanish Wiktionary Contributors via Kaikki.org / Wiktextract (CC-BY-SA-4.0)",
        url="https://kaikki.org/eswiktionary/",
        notes="~9.4k Spanish-glossed entries across 25+ Nahuan variants; CC-BY-SA-4.0.",
    ),
    CorpusSource(
        slug="nahwiktionary_nah",
        name="Nahuatl Wiktionary (`nah.wiktionary.org`, CC-BY-SA-4.0)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Nahuatl Wiktionary Contributors (nah.wiktionary.org, CC-BY-SA-4.0)",
        url="https://dumps.wikimedia.org/nahwiktionary/",
        notes="Bidirectional ES/EN <-> NAH dictionary entries; CC-BY-SA-4.0.",
    ),
    CorpusSource(
        slug="wikimedia_incubator_nah",
        name="Wikimedia Incubator Multi-Variant Nahuatl Wikis (nhn/nch/nci/ngu/nhe/nlv)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.ENCYCLOPEDIC,
        license=SpdxLicense.CC_BY_SA_4_0,
        attribution="Wikimedia Incubator Contributors (incubator.wikimedia.org, CC-BY-SA-4.0)",
        url="https://dumps.wikimedia.org/incubatorwiki/",
        notes="482 variant-tagged encyclopedic pages across 6 living/historical Nahuan wikis.",
    ),
    CorpusSource(
        slug="axolotl_unam",
        name="Axolotl Spanish-Nahuatl Parallel Corpus (UNAM / Elotl)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.MIXED,
        domain=Domain.LITERARY,
        license=SpdxLicense.UNKNOWN,
        attribution="UNAM / Comunidad Elotl (verify per-document source license)",
        url="https://axolotl-corpus.mx/",
        hf_dataset_id="somosnlp-hackathon-2022/Axolotl-Spanish-Nahuatl",
        notes=(
            "Mixes ~45% Classical and ~54% modern Nahuatl across multiple books with varying "
            "upstream copyrights. Held at NOASSERTION until PD/CC-BY documents are split."
        ),
    ),
    CorpusSource(
        slug="americasnlp_nah",
        name="AmericasNLP Shared Task Nahuatl-Spanish Train Split",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.LITERARY,
        license=SpdxLicense.UNKNOWN,
        attribution="AmericasNLP Organizers (check task release license before redistribution)",
        url="https://github.com/AmericasNLP/americasnlp2021",
        notes=(
            "NEVER ingest official dev/test splits into training; keep dev/test strictly "
            "isolated for benchmarking."
        ),
    ),
    CorpusSource(
        slug="openslr_147_nlv",
        name="OpenSLR 147 / Tequila Zongolica (Orizaba) Nahuatl Audio (nlv)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NLV,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_ND_4_0,
        attribution="Jonathan D. Amith & Native Speaker Collaborators (OpenSLR 147, CC-BY-ND-4.0)",
        url="https://mozilladatacollective.com/datasets/cmpo51atc000mnu07idjb21pw",
        notes=(
            "Verified CC-BY-ND-4.0 (No Derivatives, 52.6 GB on Mozilla Data Collective) -> "
            "research_only; excluded from Apache-2.0 and open_share_alike releases."
        ),
    ),
    CorpusSource(
        slug="openslr_148_nhi",
        name="OpenSLR 148 / Zacatlán-Tepetzintla Nahuatl Audio (nhi)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NHI,
        default_orthography=Orthography.UNKNOWN,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_ND_4_0,
        attribution="Jonathan D. Amith & Native Speaker Collaborators (OpenSLR 148, CC-BY-ND-4.0)",
        url="https://mozilladatacollective.com/datasets/cmlcqxjwl01t8mm07wz7c08bz",
        notes=(
            "Verified CC-BY-ND-4.0 (No Derivatives, 50.2 GB on Mozilla Data Collective) -> "
            "research_only; excluded from Apache-2.0 and open_share_alike releases."
        ),
    ),
    CorpusSource(
        slug="ebible_nah_variants",
        name="eBible Multi-Variant Parallel Corpora (nhe/nhw/ngu/azz/ncj/ncx/...)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.RELIGIOUS,
        license=SpdxLicense.CC_BY_NC_ND_4_0,
        attribution="eBible.org / Respective Translators (varies per translation)",
        url="https://ebible.org/",
        notes=(
            "Most translations carry CC-BY-NC-ND or copyrighted terms -> research_only by default. "
            "Only specific verified CC-BY / Public Domain editions may be promoted."
        ),
    ),
    CorpusSource(
        slug="openslr92_highland_puebla_eaf",
        name="OpenSLR #92 Sierra Nororiental de Puebla Spoken ELAN Corpus (azz <-> es)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.AZZ,
        default_orthography=Orthography.SEP,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_NC_SA_4_0,
        attribution=(
            "Jonathan D. Amith & Native Speaker Collaborators (OpenSLR #92, CC-BY-NC-SA 3.0)."
        ),
        url="https://www.openslr.org/92/",
        notes=(
            "~41k authentic spoken ethnobotanical/conversational azz <-> es pairs from 275 ELAN "
            ".eaf transcripts; CC-BY-NC-SA -> research_all only."
        ),
    ),
    CorpusSource(
        slug="ud_nci_floco",
        name="Florentine Codex (Sahagún 1577) Morphologically Analyzed CoNLL-U (nci)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.HISTORICAL,
        license=SpdxLicense.UNKNOWN,
        attribution=(
            "Francis Tyers et al., UD_Classical_Nahuatl-FloCo (Books 1-12; research only)."
        ),
        url="https://github.com/ftyers/UD_Classical_Nahuatl-FloCo",
        notes=(
            "12 books (~9.1k sentences, ~317k tokens) with normalized Classical Nahuatl and "
            "token-level morphological glosses; hosted in not-to-release -> research_all only."
        ),
    ),
    CorpusSource(
        slug="aulex_dict_es_nah",
        name="Aulex Diccionario Náhuatl-Español (research only)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.UNKNOWN,
        default_orthography=Orthography.SEP,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.UNKNOWN,
        attribution="Aulex Diccionario Náhuatl-Español (aulex.ohui.net; research only).",
        url="https://github.com/abcsds/nahuatl",
        notes="Bidirectional Spanish <-> Nahuatl lexicon dump; no explicit SPDX -> research_all.",
    ),
    CorpusSource(
        slug="idiez_warsaw_nahuatl_books",
        name="IDIEZ / University of Warsaw Contemporary Nahuatl Dictionaries & Books",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NHE,
        default_orthography=Orthography.ACK,
        domain=Domain.LITERARY,
        license=SpdxLicense.UNKNOWN,
        attribution="© IDIEZ / University of Warsaw (research only; never redistributed).",
        url="https://idiez.org.mx/",
        notes=(
            "Contemporary native-authored literature and Chicontepec dictionaries across "
            "nhe, ngu, and nhn; strictly quarantined to local research_all."
        ),
    ),
    CorpusSource(
        slug="unam_thouvenot_molina_nci",
        name="UNAM IIH Marc Thouvenot — Diccionario náhuatl-español normalizado (nci)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.CC_BY_NC_ND_4_0,
        attribution=(
            "Marc Thouvenot & Javier Manríquez (2014), UNAM IIH (non-commercial research only)."
        ),
        url="https://historicas.unam.mx/publicaciones/publicadigital/libros/diccionario/nahuatl.html",
        notes="484-page normalized Classical Nahuatl <-> modernized Spanish dictionary.",
    ),
    CorpusSource(
        slug="sil_wolgemuth_dict_nhx",
        name="SIL Mexico Carl Wolgemuth — Diccionario Náhuatl de Mecayapan (nhx)",
        tier=Tier.LEXICAL_MORPH,
        default_variant=NahuatlVariant.NHX,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.DICTIONARY,
        license=SpdxLicense.UNKNOWN,
        attribution="Joseph Carl Wolgemuth Walters et al. (2002), SIL Mexico (research only).",
        url="https://www.totajtol.com/nhx/diccionario",
        notes="288-page Isthmus-Mecayapan lexicon + bilingual conversational example sentences.",
    ),
    CorpusSource(
        slug="unam_porfirio_zapata_nhn",
        name="UNAM IIH Doña Luz Jiménez / Horcasitas — De Porfirio Díaz a Zapata (nhn <-> es)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NHN,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.CONVERSATIONAL,
        license=SpdxLicense.CC_BY_NC_ND_4_0,
        attribution=(
            "Doña Luz Jiménez & Fernando Horcasitas, De Porfirio Díaz a Zapata "
            "(UNAM IIH; non-commercial research only)."
        ),
        url="https://historicas.unam.mx/publicaciones/publicadigital/libros/116b/porfirio_zapata.html",
        notes="1:1 numbered facing-page living Milpa Alta Nahuatl oral history.",
    ),
    CorpusSource(
        slug="unam_cantares_mexicanos_nci",
        name="UNAM IIH Miguel León-Portilla — Cantares Mexicanos Vols. II-III (nci <-> es)",
        tier=Tier.PARALLEL_SILVER,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.LITERARY,
        license=SpdxLicense.CC_BY_NC_ND_4_0,
        attribution=(
            "Miguel León-Portilla & Librado Silva Galeana, Cantares Mexicanos "
            "(UNAM IIH; non-commercial research only)."
        ),
        url="https://historicas.unam.mx/publicaciones/publicadigital/libros/cantares/cm02.html",
        notes="1:1 stanza-aligned Classical Nahuatl songs + Vol. III Aesop's Fables.",
    ),
    CorpusSource(
        slug="unam_chimalpahin_nci",
        name="UNAM IIH Domingo Chimalpahin — 3a Relación & Memorial de Culhuacán (nci)",
        tier=Tier.CPT_MONO,
        default_variant=NahuatlVariant.NCI,
        default_orthography=Orthography.TRADITIONAL,
        domain=Domain.HISTORICAL,
        license=SpdxLicense.CC_BY_NC_ND_4_0,
        attribution=(
            "Domingo Chimalpahin / Víctor M. Castillo F. (UNAM IIH; non-commercial research only)."
        ),
        url="https://historicas.unam.mx/publicaciones/publicadigital/libros/329/amoxtli.html",
        notes="Facing-page Classical Nahuatl colonial historical chronicles.",
    ),
)

_REGISTRY_BY_SLUG: dict[str, CorpusSource] = {src.slug: src for src in CORPUS_REGISTRY}


def get_source(slug: str) -> CorpusSource:
    """Fetch a registered corpus source by slug."""
    if slug not in _REGISTRY_BY_SLUG:
        known = ", ".join(sorted(_REGISTRY_BY_SLUG))
        msg = f"Unknown source slug {slug!r}. Known sources: {known}"
        raise KeyError(msg)
    return _REGISTRY_BY_SLUG[slug]


def list_sources(profile: ReleaseProfile | None = None) -> list[CorpusSource]:
    """List registered corpus sources, optionally filtered by release profile."""
    if profile is None:
        return list(CORPUS_REGISTRY)
    return [src for src in CORPUS_REGISTRY if src.allowed_in(profile)]
