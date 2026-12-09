"""
tests/test_cross_reference.py

Unit tests for cross_reference_GL_DB.py.

Test dataset design (VAF_TH = 0.02)
-------------------------------------
Four samples (A, B, C, D) and four variants (V1-V4).
The dataset is intentionally comprehensive: it covers low-VAF variants that
cross into other samples at high VAF (the core contamination signal), variants
above the threshold that must be excluded from the reference set, variants
private to a single sample, and an empty sample as an edge-case guard.

  Variant  | GENOMIC_CHANGE  | A (complete) | B (complete) | C (complete) | D
  V1 chr1  | 1:g.100A>T      | 0.010 *      | 0.600        |  —           | —
  V2 chr2  | 2:g.200G>A      | 0.500        | 0.030        |  —           | —
  V3 chr3  | 3:g.300C>G      | 0.015 *      |  —           | 0.400        | —
  V4 chr12 | 12:g.1200T>C    |  —           | 0.018 *      | 0.800        | —

  * = passed VAF_th=0.02 (included in filtered set)

Derived expectations
--------------------
  Filtered sets:
    A : {V1, V3}   (V2 at 0.50 excluded)
    B : {V4}       (V1 at 0.60, V2 at 0.03 excluded)
    C : {}         (no variant passes 0.02)
    D : {}         (empty sample)

  Cross-reference table (3 rows, sorted chr-numerically):
    V1 → ref=A, query=B, AF_TUMOR=0.60   (low in A, high in B)
    V3 → ref=A, query=C, AF_TUMOR=0.40   (low in A, high in C)
    V4 → ref=B, query=C, AF_TUMOR=0.80   (low in B, high in C)

  Intersection matrix:
         A  B  C  D
    A  [ 2, 1, 1, 0 ]
    B  [ 0, 1, 1, 0 ]
    C  [ 0, 0, 0, 0 ]
    D  [ 0, 0, 0, 0 ]

  Relevant overlap variants (VAF matrix): {V1, V3, V4}
    V2 excluded — above VAF_th in A, never in any filtered set

  VAF values per variant (from complete data):
    V1: A=0.010, B=0.600, C=0.0,   D=0.0
    V3: A=0.015, B=0.0,   C=0.400, D=0.0
    V4: A=0.0,   B=0.018, C=0.800, D=0.0

  Filtered cells (passed VAF_th per sample):
    {(V1, A), (V3, A), (V4, B)}
"""

import sys
from pathlib import Path

import polars as pl
import pytest

# Allow import from the project root (no package install required)
sys.path.insert(0, str(Path(__file__).parent.parent))

from cross_reference_GL_DB import (
    _VARIANT_COLS,
    _XREF_COLS,
    build_anonymisation_map,
    build_cross_reference_table,
    build_intersection_matrix,
    build_overlap_vaf_matrix,
    build_rna_reference_set,
    cluster_vaf_matrix,
    discover_pcgr_files,
    load_complete_gl_db_data,
    load_gl_db_variants,
    main,
    plot_intersection_heatmap,
    plot_variant_sample_heatmap,
    tsv_has_rna_columns,
    with_anonymised_sample_id,
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset construction helpers
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA = {
    "TAL":            pl.Utf8,
    "AF_TUMOR":       pl.Float64,
    "GENOMIC_CHANGE": pl.Utf8,
    "SYMBOL":         pl.Utf8,
    "VCF_SAMPLE_ID":  pl.Utf8,
}


def _make_df(rows: list[tuple[str, float, str, str]]) -> pl.DataFrame:
    """
    Build a DataFrame matching _SCHEMA.

    Parameters
    ----------
    rows : list of (GENOMIC_CHANGE, AF_TUMOR, SYMBOL, VCF_SAMPLE_ID)
        TAL is always 'GL_DB'.  Pass an empty list for an empty sample.
    """
    if not rows:
        return pl.DataFrame(schema=_SCHEMA)
    return pl.DataFrame({
        "TAL":            ["GL_DB"] * len(rows),
        "AF_TUMOR":       [r[1] for r in rows],
        "GENOMIC_CHANGE": [r[0] for r in rows],
        "SYMBOL":         [r[2] for r in rows],
        "VCF_SAMPLE_ID":  [r[3] for r in rows],
    })


_TSV_COLUMNS = [
    "TAL", "AF_TUMOR", "GENOMIC_CHANGE", "GLOBAL_AF_1KG", "SYMBOL",
    "VCF_SAMPLE_ID", "RDP", "RVAF",
]


def _variant(genomic_change: str, af_tumor: str, tal: str = "GL_DB",
             symbol: str = "GENE", kg_af: str = "0.001",
             rdp: str = "NA", rvaf: str = "NA") -> dict[str, str]:
    """One row of a synthetic PCGR tiers TSV (all values string-encoded)."""
    return {
        "TAL":            tal,
        "AF_TUMOR":       af_tumor,
        "GENOMIC_CHANGE": genomic_change,
        "GLOBAL_AF_1KG":  kg_af,
        "SYMBOL":         symbol,
        "RDP":            rdp,
        "RVAF":           rvaf,
    }


def _write_tiers_tsv(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write a minimal PCGR tiers TSV; PCGR encodes missing values as 'NA'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(_TSV_COLUMNS)]
    for row in rows:
        lines.append("\t".join(row.get(col, "NA") for col in _TSV_COLUMNS))
    path.write_text("\n".join(lines) + "\n")
    return path


def _pcgr_path(sample_dir: Path, sample_id: str) -> Path:
    return (sample_dir / f"{sample_id}_PCGR_1.0.0_all"
            / f"{sample_id}.pcgr_acmg.grch37.snvs_indels.tiers.tsv")


def _make_run_folder(root: Path, samples: dict[str, list[dict[str, str]]]) -> Path:
    """Create a TSOPPI-like run folder from {sample_id: [variant rows]}."""
    for sample_id, rows in samples.items():
        _write_tiers_tsv(_pcgr_path(root / sample_id, sample_id), rows)
    return root


def _dataset_as_run_folder(root: Path) -> Path:
    """Materialise the shared COMPLETE dataset as a DNA-only TSOPPI run folder."""
    for sample_id, df in COMPLETE.items():
        path = _pcgr_path(root / sample_id, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.with_columns(pl.lit("0.001").alias("GLOBAL_AF_1KG")).write_csv(
            path, separator="\t"
        )
    return root


def _rna_dataset_as_run_folder(root: Path) -> Path:
    """
    Run folder carrying DNA (AF_TUMOR) and RNA (RDP/RVAF) values for every variant.

    Mirrors the in-memory RNA constants: sample A includes a below-depth row
    (RDP 50) that must be dropped, and V3 in A has RDP 120 with RVAF 0.0, so the
    region is covered but the variant is not — that row must be discarded and
    must never surface as a zero in the RNA outputs.
    """
    return _make_run_folder(root, {
        "A": [
            _variant("1:g.100A>T",   "0.010", rdp="500", rvaf="0.02"),
            _variant("2:g.200G>A",   "0.500", rdp="900", rvaf="0.50"),
            _variant("3:g.300C>G",   "0.015", rdp="120", rvaf="0.0"),
            _variant("3:g.300C>G",   "0.015", rdp="50",  rvaf="0.90"),  # below RDP_th
        ],
        "B": [
            _variant("1:g.100A>T",   "0.600", rdp="200", rvaf="0.45"),
            _variant("2:g.200G>A",   "0.030", rdp="150", rvaf="0.20"),
            _variant("12:g.1200T>C", "0.018", rdp="300", rvaf="0.01"),
        ],
        "C": [
            _variant("3:g.300C>G",   "0.400", rdp="400", rvaf="0.30"),
            _variant("12:g.1200T>C", "0.800", rdp="150", rvaf="0.60"),
        ],
        "D": [],
    })



# ─────────────────────────────────────────────────────────────────────────────
# Shared test data (module-level constants — pure, immutable)
# ─────────────────────────────────────────────────────────────────────────────

# All GL_DB variants per sample, regardless of VAF (query set)
COMPLETE: dict[str, pl.DataFrame] = {
    "A": _make_df([
        ("1:g.100A>T",   0.010, "GENE1", "A"),
        ("2:g.200G>A",   0.500, "GENE2", "A"),
        ("3:g.300C>G",   0.015, "GENE3", "A"),
    ]),
    "B": _make_df([
        ("1:g.100A>T",   0.600, "GENE1", "B"),
        ("2:g.200G>A",   0.030, "GENE2", "B"),
        ("12:g.1200T>C", 0.018, "GENE4", "B"),
    ]),
    "C": _make_df([
        ("3:g.300C>G",   0.400, "GENE3", "C"),
        ("12:g.1200T>C", 0.800, "GENE4", "C"),
    ]),
    "D": _make_df([]),  # empty sample
}

# Variants that passed VAF_th=0.02 per sample (reference set)
FILTERED: dict[str, pl.DataFrame] = {
    "A": _make_df([
        ("1:g.100A>T",   0.010, "GENE1", "A"),  # 0.010 ≤ 0.02
        ("3:g.300C>G",   0.015, "GENE3", "A"),  # 0.015 ≤ 0.02
        # V2 (0.50) excluded
    ]),
    "B": _make_df([
        ("12:g.1200T>C", 0.018, "GENE4", "B"),  # 0.018 ≤ 0.02
        # V1 (0.60) and V2 (0.03) excluded
    ]),
    "C": _make_df([]),  # no variants pass threshold
    "D": _make_df([]),  # empty sample
}

# RNA observable set: AF_TUMOR holds RVAF, restricted to RDP >= 100 and RVAF > 0.
# V3 in A is covered (RDP 120) but shows no alternate reads (RVAF 0.0): the
# region is covered, the variant is not, so the row is discarded rather than
# shown as a zero.
RNA_OBSERVED: dict[str, pl.DataFrame] = {
    "A": _make_df([
        ("1:g.100A>T",   0.02, "GENE1", "A"),
        ("2:g.200G>A",   0.50, "GENE2", "A"),  # DNA-common, not a reference
    ]),
    "B": _make_df([
        ("12:g.1200T>C", 0.01, "GENE4", "B"),
        ("1:g.100A>T",   0.45, "GENE1", "B"),
        ("2:g.200G>A",   0.20, "GENE2", "B"),
    ]),
    "C": _make_df([
        ("3:g.300C>G",   0.30, "GENE3", "C"),
        ("12:g.1200T>C", 0.60, "GENE4", "C"),
    ]),
    "D": _make_df([]),
}

# RNA reference set: DNA-rare variants that are RNA-observed in the same sample.
# V3 is absent here: DNA-rare in A, but its RNA observation has RVAF = 0.
RNA_REFERENCE: dict[str, pl.DataFrame] = {
    "A": _make_df([("1:g.100A>T", 0.02, "GENE1", "A")]),
    "B": _make_df([("12:g.1200T>C", 0.01, "GENE4", "B")]),
    "C": _make_df([]),
    "D": _make_df([]),
}


# ─────────────────────────────────────────────────────────────────────────────
# Module-scoped fixtures — each function is computed once per test session
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def xref_table() -> pl.DataFrame:
    return build_cross_reference_table(FILTERED, COMPLETE)


@pytest.fixture(scope="module")
def intersection_matrix() -> pl.DataFrame:
    return build_intersection_matrix(FILTERED, COMPLETE)


@pytest.fixture(scope="module")
def overlap_vaf() -> tuple:
    """Returns (variant_ids, sample_ids, vaf_data, filtered_cells)."""
    return build_overlap_vaf_matrix(FILTERED, COMPLETE)


@pytest.fixture(scope="module")
def rna_matrix() -> pl.DataFrame:
    return build_intersection_matrix(RNA_REFERENCE, RNA_OBSERVED)


@pytest.fixture(scope="module")
def rna_overlap() -> tuple:
    """Returns (variant_ids, sample_ids, rvaf_data, filtered_cells) for RNA."""
    return build_overlap_vaf_matrix(RNA_REFERENCE, RNA_OBSERVED)


# ─────────────────────────────────────────────────────────────────────────────
# build_cross_reference_table
# ─────────────────────────────────────────────────────────────────────────────

def test_xref_row_count(xref_table: pl.DataFrame) -> None:
    """Three unique (ref, query, variant) combinations are expected."""
    assert xref_table.height == 3


@pytest.mark.parametrize("variant,ref,query,expected_af", [
    ("1:g.100A>T",   "A", "B", 0.600),  # V1: low in A, found at high VAF in B
    ("3:g.300C>G",   "A", "C", 0.400),  # V3: low in A, found at high VAF in C
    ("12:g.1200T>C", "B", "C", 0.800),  # V4: low in B, found at high VAF in C
])
def test_xref_specific_rows(
    xref_table: pl.DataFrame, variant: str, ref: str, query: str, expected_af: float
) -> None:
    """Each expected cross-reference row must exist with the correct query-side VAF."""
    row = xref_table.filter(
        (pl.col("GENOMIC_CHANGE") == variant)
        & (pl.col("sampleID_reference") == ref)
        & (pl.col("sampleID_query") == query)
    )
    assert row.height == 1, f"Expected exactly 1 row for ({variant}, ref={ref}, query={query})"
    assert row["AF_TUMOR"][0] == pytest.approx(expected_af)


@pytest.mark.parametrize("variant,ref", [
    ("2:g.200G>A", "A"),  # V2 above VAF_th in A — must not appear as a reference entry
])
def test_xref_above_threshold_excluded(
    xref_table: pl.DataFrame, variant: str, ref: str
) -> None:
    """Variants above VAF_th are excluded from the reference set and must not appear as ref."""
    assert xref_table.filter(
        (pl.col("GENOMIC_CHANGE") == variant) & (pl.col("sampleID_reference") == ref)
    ).is_empty()


@pytest.mark.parametrize("ref_sample", ["C", "D"])
def test_xref_empty_reference_produces_no_rows(
    xref_table: pl.DataFrame, ref_sample: str
) -> None:
    """Samples with no filtered variants must contribute no rows as reference."""
    assert xref_table.filter(pl.col("sampleID_reference") == ref_sample).is_empty()


def test_xref_chromosome_sort_order(xref_table: pl.DataFrame) -> None:
    """
    Rows must be chromosome-numerically ordered: chr1 < chr3 < chr12.
    Lexicographic order would place chr12 before chr3; numeric must prevail.
    """
    gc = xref_table["GENOMIC_CHANGE"].to_list()
    # Build first-appearance order
    seen: dict[str, int] = {}
    for i, v in enumerate(gc):
        if v not in seen:
            seen[v] = i
    assert seen["1:g.100A>T"] < seen["3:g.300C>G"] < seen["12:g.1200T>C"]


# ─────────────────────────────────────────────────────────────────────────────
# build_intersection_matrix
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ref,query,expected", [
    # Diagonal (self-overlap): ref's filtered variants in its own complete data
    ("A", "A", 2),  # A filtered={V1,V3}; both in complete_A
    ("B", "B", 1),  # B filtered={V4};    V4 in complete_B
    ("C", "C", 0),  # C has no filtered variants
    ("D", "D", 0),  # D is empty
    # Off-diagonal: ref's filtered variants found in query's complete data
    ("A", "B", 1),  # V1 shared between filtered_A and complete_B
    ("A", "C", 1),  # V3 shared between filtered_A and complete_C
    ("A", "D", 0),  # D is empty — no variants
    ("B", "A", 0),  # V4 not present in complete_A
    ("B", "C", 1),  # V4 shared between filtered_B and complete_C
    ("B", "D", 0),  # D is empty
    ("C", "A", 0),  # C has no filtered variants
    ("C", "B", 0),  # C has no filtered variants
    ("D", "B", 0),  # D has no filtered variants
])
def test_intersection_matrix_cell(
    intersection_matrix: pl.DataFrame, ref: str, query: str, expected: int
) -> None:
    val = intersection_matrix.filter(pl.col("sample") == ref).select(query).item()
    assert val == expected, f"matrix[{ref},{query}]: expected {expected}, got {val}"


# ─────────────────────────────────────────────────────────────────────────────
# build_overlap_vaf_matrix
# ─────────────────────────────────────────────────────────────────────────────

def test_overlap_relevant_variant_set(overlap_vaf: tuple) -> None:
    """Only variants that are cross-sample (filtered in ≥1, present in another) are included."""
    variant_ids, _, _, _ = overlap_vaf
    assert set(variant_ids) == {"1:g.100A>T", "3:g.300C>G", "12:g.1200T>C"}


def test_overlap_all_samples_present(overlap_vaf: tuple) -> None:
    _, sample_ids, _, _ = overlap_vaf
    assert set(sample_ids) == set(COMPLETE.keys())


@pytest.mark.parametrize("variant,sample,expected_vaf", [
    # V1: low in A (contamination source), high in B (contamination target)
    ("1:g.100A>T",   "A", 0.010),
    ("1:g.100A>T",   "B", 0.600),
    ("1:g.100A>T",   "C", 0.0),    # V1 absent from C
    # V3: low in A, high in C
    ("3:g.300C>G",   "A", 0.015),
    ("3:g.300C>G",   "C", 0.400),
    ("3:g.300C>G",   "B", 0.0),    # V3 absent from B
    # V4: low in B, high in C
    ("12:g.1200T>C", "B", 0.018),
    ("12:g.1200T>C", "C", 0.800),
    ("12:g.1200T>C", "A", 0.0),    # V4 absent from A
])
def test_overlap_vaf_values(
    overlap_vaf: tuple, variant: str, sample: str, expected_vaf: float
) -> None:
    _, _, vaf_data, _ = overlap_vaf
    assert vaf_data[variant][sample] == pytest.approx(expected_vaf)


@pytest.mark.parametrize("variant,sample,expected", [
    ("1:g.100A>T",   "A", True),   # V1 passed VAF_th in A
    ("3:g.300C>G",   "A", True),   # V3 passed VAF_th in A
    ("12:g.1200T>C", "B", True),   # V4 passed VAF_th in B
    ("1:g.100A>T",   "B", False),  # V1 present in B at 0.60, did NOT pass threshold
    ("3:g.300C>G",   "C", False),  # V3 in C complete but C has no filtered variants
    ("12:g.1200T>C", "A", False),  # V4 absent from A entirely
    ("12:g.1200T>C", "C", False),  # V4 in C complete but C has no filtered variants
])
def test_overlap_filtered_cells(
    overlap_vaf: tuple, variant: str, sample: str, expected: bool
) -> None:
    _, _, _, filtered_cells = overlap_vaf
    assert ((variant, sample) in filtered_cells) == expected


# ─────────────────────────────────────────────────────────────────────────────
# cluster_vaf_matrix
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n_variants,n_samples", [
    (3, 4),   # standard case matching the real dataset
    (2, 2),   # minimum size for which clustering is possible
    (1, 4),   # single variant: dendrogram falls back to [0]
    (3, 1),   # single sample: dendrogram falls back to [0]
    (5, 10),  # larger matrix for robustness
])
def test_cluster_returns_valid_permutation(n_variants: int, n_samples: int) -> None:
    """
    cluster_vaf_matrix must return permutations (sorted == range) of the
    correct length for any valid matrix dimension.
    """
    variants = [f"V{i}" for i in range(n_variants)]
    samples  = [f"S{i}" for i in range(n_samples)]
    # Deterministic but varied values to avoid degenerate all-zero matrices
    vaf_data = {
        v: {s: ((i * 7 + j * 3) % 100) / 100.0
            for j, s in enumerate(samples)}
        for i, v in enumerate(variants)
    }

    variant_order, sample_order = cluster_vaf_matrix(vaf_data, variants, samples)

    assert sorted(variant_order) == list(range(n_variants))
    assert sorted(sample_order)  == list(range(n_samples))


def test_cluster_is_deterministic(overlap_vaf: tuple) -> None:
    """Repeated clustering of identical input must yield identical leaf order."""
    variant_ids, sample_ids, vaf_data, _ = overlap_vaf
    first  = cluster_vaf_matrix(vaf_data, variant_ids, sample_ids)
    second = cluster_vaf_matrix(vaf_data, variant_ids, sample_ids)
    assert first == second


# ─────────────────────────────────────────────────────────────────────────────
# Output schema contract
# ─────────────────────────────────────────────────────────────────────────────

def test_xref_column_order(xref_table: pl.DataFrame) -> None:
    """Column order is part of the TSV contract consumed downstream."""
    assert xref_table.columns == _XREF_COLS


def test_xref_no_self_pairs(xref_table: pl.DataFrame) -> None:
    """A sample must never be cross-referenced against itself."""
    assert xref_table.filter(
        pl.col("sampleID_reference") == pl.col("sampleID_query")
    ).is_empty()


def test_intersection_matrix_sample_order(intersection_matrix: pl.DataFrame) -> None:
    """Row order and column order both follow the sample ordering."""
    samples = intersection_matrix["sample"].to_list()
    assert samples == list(FILTERED.keys())
    assert [c for c in intersection_matrix.columns if c != "sample"] == samples


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases: empty and degenerate inputs
# ─────────────────────────────────────────────────────────────────────────────

def test_xref_empty_inputs_return_empty_frame() -> None:
    """No samples at all must still return a frame with the full schema."""
    result = build_cross_reference_table({}, {})
    assert result.is_empty()
    assert result.columns == _XREF_COLS


def test_xref_without_complete_data_returns_empty() -> None:
    """A reference set with no query data yields no rows rather than an error."""
    result = build_cross_reference_table(FILTERED, {})
    assert result.is_empty()
    assert result.columns == _XREF_COLS


def test_intersection_matrix_all_empty_samples() -> None:
    """Two samples with no variants produce an all-zero matrix of correct shape."""
    empty_filtered = {"S1": _make_df([]), "S2": _make_df([])}
    empty_complete = {"S1": _make_df([]), "S2": _make_df([])}

    matrix = build_intersection_matrix(empty_filtered, empty_complete)

    assert matrix.shape == (2, 3)
    for sample in ("S1", "S2"):
        assert matrix.select(sample).to_series().sum() == 0


def test_intersection_matrix_is_asymmetric(
    intersection_matrix: pl.DataFrame,
) -> None:
    """
    The matrix must not be symmetrised: A→B and B→A answer different questions.
    Here A's rare variant V1 is found in B, but B's rare variant V4 is not in A.
    """
    forward = intersection_matrix.filter(pl.col("sample") == "A").select("B").item()
    reverse = intersection_matrix.filter(pl.col("sample") == "B").select("A").item()
    assert (forward, reverse) == (1, 0)


def test_overlap_without_cross_sample_sharing() -> None:
    """Variants private to each sample must yield an empty overlap set."""
    filtered = {"S1": _make_df([("1:g.1A>T", 0.01, "G1", "S1")])}
    complete = {
        "S1": _make_df([("1:g.1A>T", 0.01, "G1", "S1")]),
        "S2": _make_df([("2:g.2C>G", 0.50, "G2", "S2")]),
    }

    variant_ids, sample_ids, vaf_data, filtered_cells = build_overlap_vaf_matrix(
        filtered, complete
    )

    assert variant_ids == []
    assert vaf_data == {}
    assert filtered_cells == set()
    # All samples remain in the matrix axes even when there is nothing to show
    assert sample_ids == ["S1", "S2"]


def test_overlap_duplicate_variant_rows_use_max_af() -> None:
    """
    PCGR can report the same GENOMIC_CHANGE more than once (e.g. several
    transcripts). The VAF matrix must collapse duplicates to the maximum
    AF_TUMOR rather than keeping an arbitrary value or the first row.
    """
    filtered = {"A": _make_df([("1:g.100A>T", 0.010, "GENE1", "A")])}
    complete = {
        "A": _make_df([
            ("1:g.100A>T", 0.010, "GENE1", "A"),
            ("1:g.100A>T", 0.300, "GENE1", "A"),   # duplicate row, higher VAF
        ]),
        "B": _make_df([("1:g.100A>T", 0.400, "GENE1", "B")]),
    }

    variant_ids, _, vaf_data, filtered_cells = build_overlap_vaf_matrix(filtered, complete)

    assert variant_ids == ["1:g.100A>T"]
    assert vaf_data["1:g.100A>T"]["A"] == pytest.approx(0.300)
    assert vaf_data["1:g.100A>T"]["B"] == pytest.approx(0.400)
    assert filtered_cells == {("1:g.100A>T", "A")}


# ─────────────────────────────────────────────────────────────────────────────
# Plot smoke tests — catch matplotlib regressions in either figure
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sample_counts() -> dict[str, int]:
    return {sample_id: df.height for sample_id, df in FILTERED.items()}


def test_plot_intersection_heatmap_writes_pdf(
    intersection_matrix: pl.DataFrame, sample_counts: dict[str, int], tmp_path: Path
) -> None:
    out = tmp_path / "intersection.pdf"
    plot_intersection_heatmap(
        intersection_matrix, sample_counts, out, vaf_th=0.02, alias="unit-test"
    )
    assert out.exists()
    assert out.stat().st_size > 1000  # non-trivial PDF, not an empty shell


@pytest.mark.parametrize("with_filtered_cells", [True, False])
def test_plot_variant_sample_heatmap_writes_pdf(
    overlap_vaf: tuple, tmp_path: Path, with_filtered_cells: bool
) -> None:
    variant_ids, sample_ids, vaf_data, filtered_cells = overlap_vaf
    variant_order, sample_order = cluster_vaf_matrix(vaf_data, variant_ids, sample_ids)

    out = tmp_path / f"vaf_{with_filtered_cells}.pdf"
    plot_variant_sample_heatmap(
        vaf_data, variant_ids, sample_ids, variant_order, sample_order,
        out, "unit-test", filtered_cells if with_filtered_cells else None,
    )
    assert out.exists()
    assert out.stat().st_size > 1000


# ─────────────────────────────────────────────────────────────────────────────
# discover_pcgr_files
# ─────────────────────────────────────────────────────────────────────────────

def test_discover_finds_pcgr_tiers(tmp_path: Path) -> None:
    run = _make_run_folder(tmp_path / "run", {
        "S1": [_variant("1:g.1A>T", "0.010")],
        "S2": [_variant("1:g.2C>G", "0.020")],
    })

    found = discover_pcgr_files(run)

    assert sorted(found) == ["S1", "S2"]
    for sample_id, path in found.items():
        assert path.is_file()
        assert path.name == f"{sample_id}.pcgr_acmg.grch37.snvs_indels.tiers.tsv"


def test_discover_skips_metrics_plots(tmp_path: Path) -> None:
    run = _make_run_folder(tmp_path / "run", {"S1": [_variant("1:g.1A>T", "0.01")]})
    # The metrics directory holds files but must never be treated as a sample
    metrics_dir = run / "S1_metrics_plots"
    metrics_dir.mkdir()
    _write_tiers_tsv(metrics_dir / "S1.pcgr_acmg.grch37.snvs_indels.tiers.tsv",
                     [_variant("1:g.9A>T", "0.01")])

    assert list(discover_pcgr_files(run)) == ["S1"]


def test_discover_warns_on_directory_without_tsv(tmp_path: Path, capsys) -> None:
    run = _make_run_folder(tmp_path / "run", {"S1": [_variant("1:g.1A>T", "0.01")]})
    (run / "S2").mkdir()  # sample directory with no PCGR output

    found = discover_pcgr_files(run)

    assert list(found) == ["S1"]
    assert "No PCGR tiers TSV found" in capsys.readouterr().err


def test_discover_ignores_plain_files(tmp_path: Path) -> None:
    run = _make_run_folder(tmp_path / "run", {"S1": [_variant("1:g.1A>T", "0.01")]})
    (run / "sample_list.tsv").write_text("sample\nS1\n")

    assert list(discover_pcgr_files(run)) == ["S1"]


def test_discover_prefers_first_pcgr_version(tmp_path: Path, capsys) -> None:
    run = _make_run_folder(tmp_path / "run", {"S1": [_variant("1:g.1A>T", "0.01")]})
    newer = run / "S1" / "S1_PCGR_2.0.0_all"
    _write_tiers_tsv(newer / "S1.pcgr_acmg.grch37.snvs_indels.tiers.tsv",
                     [_variant("1:g.9A>T", "0.01")])

    found = discover_pcgr_files(run)

    assert "1.0.0" in found["S1"].as_posix()
    assert "Multiple PCGR tiers TSVs" in capsys.readouterr().err


def test_discover_empty_folder(tmp_path: Path) -> None:
    assert discover_pcgr_files(tmp_path) == {}


# ─────────────────────────────────────────────────────────────────────────────
# load_gl_db_variants
# ─────────────────────────────────────────────────────────────────────────────

def test_load_excludes_non_gl_db_tiers(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", tal="GL_DB"),
        _variant("1:g.2A>T", "0.010", tal="Tier I"),
    ])

    df = load_gl_db_variants(path, vaf_th=0.02)

    assert df["GENOMIC_CHANGE"].to_list() == ["1:g.1A>T"]


def test_load_excludes_missing_af(tmp_path: Path) -> None:
    """PCGR encodes absent AF_TUMOR as 'NA'; those rows cannot be assessed."""
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010"),
        _variant("1:g.2A>T", "NA"),
    ])

    df = load_gl_db_variants(path, vaf_th=0.02)

    assert df["GENOMIC_CHANGE"].to_list() == ["1:g.1A>T"]


@pytest.mark.parametrize("af,expected_kept", [
    ("0.000",  True),   # VAF of zero is still a valid observation
    ("0.020",  True),   # boundary is inclusive (matches the documented <=)
    ("0.0201", False),  # just above the threshold
    ("0.500",  False),
])
def test_load_threshold_is_inclusive(tmp_path: Path, af: str, expected_kept: bool) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [_variant("1:g.1A>T", af)])

    df = load_gl_db_variants(path, vaf_th=0.02)

    assert (df.height == 1) is expected_kept


def test_load_without_threshold_keeps_all_gl_db(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010"),
        _variant("1:g.2A>T", "0.900"),
    ])

    df = load_gl_db_variants(path, vaf_th=None)

    assert df.height == 2


def test_load_returns_expected_columns_and_dtypes(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [_variant("1:g.1A>T", "0.010")])

    df = load_gl_db_variants(path, vaf_th=0.02)

    assert df.columns == _VARIANT_COLS
    assert df.schema["AF_TUMOR"] == pl.Float64


def test_load_header_only_file_is_empty(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [])

    df = load_gl_db_variants(path, vaf_th=0.02)

    assert df.is_empty()
    assert df.columns == _VARIANT_COLS


def test_load_complete_data_applies_no_threshold(tmp_path: Path) -> None:
    run = _make_run_folder(tmp_path / "run", {
        "S1": [_variant("1:g.1A>T", "0.010"), _variant("1:g.2A>T", "0.900")],
        "S2": [_variant("2:g.3C>G", "0.500")],
    })

    complete = load_complete_gl_db_data(discover_pcgr_files(run))

    assert sorted(complete) == ["S1", "S2"]
    assert complete["S1"].height == 2
    assert complete["S2"].height == 1


# ─────────────────────────────────────────────────────────────────────────────
# RNA arm — build_rna_reference_set
# ─────────────────────────────────────────────────────────────────────────────

def test_rna_reference_is_dna_rare_intersect_observed() -> None:
    """The RNA reference set is the DNA-rare set restricted to RNA-observed variants."""
    reference = build_rna_reference_set(FILTERED, RNA_OBSERVED)

    for sample_id in RNA_REFERENCE:
        assert reference[sample_id].sort("GENOMIC_CHANGE").equals(
            RNA_REFERENCE[sample_id].sort("GENOMIC_CHANGE")
        ), f"RNA reference mismatch for sample {sample_id}"


def test_rna_reference_excludes_samples_without_dna_rare_variants() -> None:
    """Samples with an empty DNA reference set contribute no RNA reference variants."""
    reference = build_rna_reference_set(FILTERED, RNA_OBSERVED)

    assert reference["C"].is_empty()
    assert reference["D"].is_empty()
    # Schema is preserved so downstream functions can rely on it
    assert reference["C"].columns == _VARIANT_COLS


def test_rna_reference_handles_sample_missing_from_dna() -> None:
    """A sample present only in the RNA data must not raise a KeyError."""
    reference = build_rna_reference_set({}, {"S1": RNA_OBSERVED["A"]})

    assert reference["S1"].is_empty()
    assert reference["S1"].columns == _VARIANT_COLS


# ─────────────────────────────────────────────────────────────────────────────
# RNA arm — cross-reference and VAF matrix
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ref,query,expected", [
    ("A", "A", 1),  # diag: reference size (V1 only; V3's RNA has RVAF 0)
    ("A", "B", 1),  # V1 found in B's RNA
    ("A", "C", 0),  # V1 absent from C's RNA
    ("A", "D", 0),
    ("B", "A", 0),  # V4 absent from A's RNA
    ("B", "B", 1),
    ("B", "C", 1),  # V4 found in C's RNA
    ("C", "B", 0),  # C has no DNA-rare variants
    ("D", "C", 0),
])
def test_rna_intersection_matrix_cell(
    rna_matrix: pl.DataFrame, ref: str, query: str, expected: int
) -> None:
    assert rna_matrix.filter(pl.col("sample") == ref).select(query).item() == expected


@pytest.mark.parametrize("reference,complete", [
    (FILTERED, COMPLETE),
    (RNA_REFERENCE, RNA_OBSERVED),
], ids=["dna", "rna"])
def test_intersection_diagonal_matches_reference_size(
    reference: dict[str, pl.DataFrame], complete: dict[str, pl.DataFrame]
) -> None:
    """
    The diagonal is the reference-set size, so it must always equal the bar count
    in the barplot.
    """
    matrix = build_intersection_matrix(reference, complete)

    for sample_id, df in reference.items():
        diagonal = matrix.filter(pl.col("sample") == sample_id).select(sample_id).item()
        assert diagonal == df.height, sample_id


def test_rna_xref_rows() -> None:
    """The RNA cross-reference mirrors the DNA logic, using RVAF in the query sample."""
    xref = build_cross_reference_table(RNA_REFERENCE, RNA_OBSERVED)

    assert xref.height == 2
    assert xref.columns == _XREF_COLS
    assert xref.filter(pl.col("sampleID_reference") == "A").height == 1
    assert xref.filter(pl.col("sampleID_reference") == "B").height == 1


@pytest.mark.parametrize("variant,ref,query,expected_rvaf", [
    ("1:g.100A>T",   "A", "B", 0.45),
    ("12:g.1200T>C", "B", "C", 0.60),
])
def test_rna_xref_carries_query_rvaf(
    variant: str, ref: str, query: str, expected_rvaf: float
) -> None:
    xref = build_cross_reference_table(RNA_REFERENCE, RNA_OBSERVED)
    row = xref.filter(
        (pl.col("GENOMIC_CHANGE") == variant)
        & (pl.col("sampleID_reference") == ref)
        & (pl.col("sampleID_query") == query)
    )
    assert row.height == 1
    assert row["AF_TUMOR"][0] == pytest.approx(expected_rvaf)


def test_rna_overlap_variants(rna_overlap: tuple) -> None:
    """Only variants observable in RNA and DNA-rare somewhere are relevant."""
    variant_ids, sample_ids, rvaf_data, _ = rna_overlap

    assert set(variant_ids) == {"1:g.100A>T", "12:g.1200T>C"}
    assert set(sample_ids) == set(RNA_OBSERVED.keys())
    assert len(rvaf_data) == 2


@pytest.mark.parametrize("variant,sample,expected_rvaf", [
    ("1:g.100A>T",   "A", 0.02),
    ("1:g.100A>T",   "B", 0.45),
    ("12:g.1200T>C", "B", 0.01),
    ("12:g.1200T>C", "C", 0.60),
    ("1:g.100A>T",   "D", 0.0),
])
def test_rna_vaf_values(
    rna_overlap: tuple, variant: str, sample: str, expected_rvaf: float
) -> None:
    _, _, rvaf_data, _ = rna_overlap
    assert rvaf_data[variant][sample] == pytest.approx(expected_rvaf)


def test_rna_filtered_cells(rna_overlap: tuple) -> None:
    """Star cells mark DNA-rare, RNA-observed variants in the same sample."""
    _, _, _, filtered_cells = rna_overlap

    assert filtered_cells == {("1:g.100A>T", "A"), ("12:g.1200T>C", "B")}


# ─────────────────────────────────────────────────────────────────────────────
# RNA loading: value column, depth threshold, detection filter
# ─────────────────────────────────────────────────────────────────────────────

def test_load_rna_renames_rvaf_to_value_column(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", rdp="200", rvaf="0.125"),
    ])

    df = load_gl_db_variants(path, value_col="RVAF")

    assert df.columns == _VARIANT_COLS
    assert df["AF_TUMOR"][0] == pytest.approx(0.125)


@pytest.mark.parametrize("rdp,expected_kept", [
    ("100",  True),   # boundary is inclusive
    ("101",  True),
    ("99",   False),
    ("NA",   False),  # no depth recorded
])
def test_load_rna_depth_threshold(tmp_path: Path, rdp: str, expected_kept: bool) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", rdp=rdp, rvaf="0.05"),
    ])

    df = load_gl_db_variants(path, value_col="RVAF", min_depth=100)

    assert (df.height == 1) is expected_kept


def test_rna_zero_rvaf_is_discarded(tmp_path: Path) -> None:
    """
    A variant covered in RNA (RDP >= threshold) with RVAF = 0 has no signal for
    the variant itself, so it must never enter the RNA reference set.
    """
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", rdp="500", rvaf="0.0"),
        _variant("1:g.2A>T", "0.010", rdp="500", rvaf="0.20"),
    ])
    dna_filtered = {"S1": _make_df([
        ("1:g.1A>T", 0.01, "G1", "S1"),
        ("1:g.2A>T", 0.01, "G2", "S1"),
    ])}
    rna_observed = {"S1": load_gl_db_variants(
        path, value_col="RVAF", min_depth=100, require_positive=True
    )}

    reference = build_rna_reference_set(dna_filtered, rna_observed)

    assert reference["S1"]["GENOMIC_CHANGE"].to_list() == ["1:g.2A>T"]


def test_load_rna_drops_missing_rvaf(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", rdp="500", rvaf="NA"),
    ])

    df = load_gl_db_variants(path, value_col="RVAF", min_depth=100)

    assert df.is_empty()


def test_load_require_positive_drops_zero_values(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [
        _variant("1:g.1A>T", "0.010", rdp="500", rvaf="0.0"),
        _variant("1:g.2A>T", "0.010", rdp="500", rvaf="0.20"),
    ])

    df = load_gl_db_variants(path, value_col="RVAF", min_depth=100, require_positive=True)

    assert df["GENOMIC_CHANGE"].to_list() == ["1:g.2A>T"]


# ─────────────────────────────────────────────────────────────────────────────
# tsv_has_rna_columns
# ─────────────────────────────────────────────────────────────────────────────

def test_tsv_has_rna_columns_true(tmp_path: Path) -> None:
    path = _write_tiers_tsv(tmp_path / "tiers.tsv", [])
    assert tsv_has_rna_columns(path) is True


def test_tsv_has_rna_columns_false(tmp_path: Path) -> None:
    path = tmp_path / "dna_only.tsv"
    path.write_text("TAL\tAF_TUMOR\tGENOMIC_CHANGE\nGL_DB\t0.01\t1:g.1A>T\n")

    assert tsv_has_rna_columns(path) is False


def test_tsv_has_rna_columns_ignores_unparseable_values(tmp_path: Path) -> None:
    """
    Header detection must not parse the body: PCGR writes 'NA' into integer
    columns such as ENTREZ_ID, which would abort a schema-inferring read.
    """
    path = tmp_path / "tiers.tsv"
    path.write_text(
        "TAL\tAF_TUMOR\tGENOMIC_CHANGE\tENTREZ_ID\tRDP\tRVAF\n"
        "GL_DB\t0.01\t1:g.1A>T\tNA\t123\t0.05\n"
    )

    assert tsv_has_rna_columns(path) is True


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end CLI run
# ─────────────────────────────────────────────────────────────────────────────

def _run_cli(monkeypatch, run_folder: Path, output_dir: Path, *extra: str) -> None:
    monkeypatch.setattr(sys, "argv", [
        "cross_reference_GL_DB.py",
        "--TSOPPI_folder", str(run_folder),
        "--alias", "E2E",
        "--output_dir", str(output_dir),
        *extra,
    ])
    main()


def test_main_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    """DNA-only run folder: four DNA outputs, no RNA outputs, clear skip message."""
    run = _dataset_as_run_folder(tmp_path / "run")
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out, "--tmp")

    assert (out / "E2E_GL_DB_cross_reference_table.tsv").is_file()
    assert (out / "E2E_GL_DB_intersection_matrix.tsv").is_file()
    assert (out / "E2E_GL_DB_intersection_heatmap.pdf").is_file()
    assert (out / "E2E_GL_DB_variant_sample_heatmap.pdf").is_file()
    for sample_id in COMPLETE:
        assert (out / f"{sample_id}_GL_DB_filtered_variants.tsv").is_file()

    # The on-disk table must match the in-process computation
    written = pl.read_csv(out / "E2E_GL_DB_cross_reference_table.tsv", separator="\t")
    assert written.height == 3
    assert written.columns == _XREF_COLS

    # No --RNA flag: the RNA arm must not run even though the folder is DNA-only
    assert not (out / "E2E_GL_DB_RNA_intersection_heatmap.pdf").exists()
    assert "RNA analysis not requested" in capsys.readouterr().out


def test_main_without_rna_flag_skips_rna_even_when_columns_exist(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The RNA arm is opt-in: RNA columns alone must not trigger it."""
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out)

    assert list(out.glob("*_RNA_*")) == []
    assert "RNA analysis not requested" in capsys.readouterr().out


def test_main_rna_flag_without_columns_reports_and_skips(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = _dataset_as_run_folder(tmp_path / "run")  # DNA-only TSVs
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out, "--RNA")

    assert list(out.glob("*_RNA_*")) == []
    assert "RDP/RVAF columns are missing" in capsys.readouterr().out


def test_main_end_to_end_with_rna(tmp_path: Path, monkeypatch) -> None:
    """Run folder with RDP/RVAF produces the four RNA outputs alongside the DNA ones."""
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out, "--RNA")

    for name in (
        "E2E_GL_DB_RNA_cross_reference_table.tsv",
        "E2E_GL_DB_RNA_intersection_matrix.tsv",
        "E2E_GL_DB_RNA_intersection_heatmap.pdf",
        "E2E_GL_DB_RNA_variant_sample_heatmap.pdf",
    ):
        assert (out / name).is_file(), name

    rna_matrix = pl.read_csv(out / "E2E_GL_DB_RNA_intersection_matrix.tsv", separator="\t")
    assert rna_matrix.columns[1:] == ["A", "B", "C", "D"]
    assert rna_matrix.filter(pl.col("sample") == "A").select("B").item() == 1
    assert rna_matrix.filter(pl.col("sample") == "B").select("C").item() == 1
    assert rna_matrix.filter(pl.col("sample") == "C").select("A").item() == 0

    rna_xref = pl.read_csv(out / "E2E_GL_DB_RNA_cross_reference_table.tsv", separator="\t")
    # A's V3 is covered in RNA but has RVAF 0, so it is discarded, not reported
    assert rna_xref.height == 2
    assert "3:g.300C>G" not in rna_xref["GENOMIC_CHANGE"].to_list()

    # RVAF of the query sample is 0.45 for V1 in B — not the DNA AF of 0.60
    row = rna_xref.filter(
        (pl.col("GENOMIC_CHANGE") == "1:g.100A>T")
        & (pl.col("sampleID_reference") == "A")
        & (pl.col("sampleID_query") == "B")
    )
    assert row["AF_TUMOR"][0] == pytest.approx(0.45)


def test_main_rna_depth_threshold_can_empty_the_reference_set(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """An RDP threshold above every observed depth leaves a zero RNA matrix."""
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out, "--RNA", "--RDP_th", "100000")

    rna_matrix = pl.read_csv(out / "E2E_GL_DB_RNA_intersection_matrix.tsv", separator="\t")
    assert rna_matrix.select(["A", "B", "C", "D"]).to_numpy().sum() == 0
    # The intersection figure still renders; only the VAF heatmap is skipped
    assert (out / "E2E_GL_DB_RNA_intersection_heatmap.pdf").is_file()
    assert not (out / "E2E_GL_DB_RNA_variant_sample_heatmap.pdf").exists()
    assert "minimum 2 required" in capsys.readouterr().out


def test_main_skips_vaf_heatmap_with_too_few_variants(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Fewer than two overlap variants: the intersection figure is still written."""
    run = _make_run_folder(tmp_path / "run", {
        "S1": [_variant("1:g.1A>T", "0.010")],
        "S2": [_variant("1:g.1A>T", "0.400")],
    })
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out)

    assert (out / "E2E_GL_DB_intersection_heatmap.pdf").is_file()
    assert not (out / "E2E_GL_DB_variant_sample_heatmap.pdf").exists()
    assert "minimum 2 required" in capsys.readouterr().out


def test_main_exits_on_missing_run_folder(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, tmp_path / "does_not_exist", tmp_path / "out")


def test_main_exits_without_pcgr_files(tmp_path: Path, monkeypatch) -> None:
    empty_run = tmp_path / "run"
    empty_run.mkdir()

    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, empty_run, tmp_path / "out")


# ─────────────────────────────────────────────────────────────────────────────
# Anonymisation
# ─────────────────────────────────────────────────────────────────────────────

_SAMPLES = [f"S{index:02d}" for index in range(20)]


def test_anonymisation_map_is_a_bijection() -> None:
    mapping = build_anonymisation_map(["S2", "S1", "S10"], seed=1)

    assert set(mapping) == {"S1", "S2", "S10"}
    assert sorted(mapping.values()) == ["ID01", "ID02", "ID03"]


def test_anonymisation_map_ignores_input_order() -> None:
    """Samples are sorted before shuffling, so dict order cannot change the result."""
    assert build_anonymisation_map(["B", "A", "C"], seed=7) == \
           build_anonymisation_map(["C", "A", "B"], seed=7)


def test_anonymisation_map_is_reproducible_with_seed() -> None:
    assert build_anonymisation_map(_SAMPLES, seed=42) == \
           build_anonymisation_map(_SAMPLES, seed=42)


def test_anonymisation_map_varies_with_seed() -> None:
    assert build_anonymisation_map(_SAMPLES, seed=1) != \
           build_anonymisation_map(_SAMPLES, seed=2)


def test_anonymisation_map_is_random_without_seed() -> None:
    """Two unseeded calls must differ (collision odds are 1 in 20!)."""
    assert build_anonymisation_map(_SAMPLES) != build_anonymisation_map(_SAMPLES)


def test_anonymisation_map_does_not_follow_alphabetical_order() -> None:
    """Sorted assignment would let anyone with the cohort list rebuild the map."""
    mapping = build_anonymisation_map(_SAMPLES, seed=3)
    by_pseudonym = [sample for sample, _ in sorted(mapping.items(), key=lambda kv: kv[1])]

    assert by_pseudonym != sorted(_SAMPLES)


def test_with_anonymised_sample_id_replaces_column() -> None:
    df = _make_df([("1:g.1A>T", 0.01, "G1", "REAL_SAMPLE")])

    renamed = with_anonymised_sample_id(df, "ID07")

    assert renamed["VCF_SAMPLE_ID"].to_list() == ["ID07"]
    assert "REAL_SAMPLE" not in renamed["VCF_SAMPLE_ID"].to_list()


def test_main_anonym_writes_key_and_hides_real_ids(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out = tmp_path / "out"

    _run_cli(monkeypatch, run, out, "--anonym", "--tmp", "--RNA", "--seed", "11")

    # Key table maps the four real IDs to sequential pseudonyms, ordered by pseudonym
    key = pl.read_csv(out / "E2E_sample_id_key.tsv", separator="\t")
    assert key.columns == ["sample_id", "anonymised_id"]
    assert sorted(key["sample_id"].to_list()) == ["A", "B", "C", "D"]
    assert key["anonymised_id"].to_list() == ["ID01", "ID02", "ID03", "ID04"]

    # Tables and file names expose pseudonyms only
    xref = pl.read_csv(out / "E2E_GL_DB_cross_reference_table.tsv", separator="\t")
    assert set(xref["sampleID_reference"].to_list()) <= {"ID01", "ID02", "ID03", "ID04"}

    matrix = pl.read_csv(out / "E2E_GL_DB_intersection_matrix.tsv", separator="\t")
    assert matrix["sample"].to_list() == ["ID01", "ID02", "ID03", "ID04"]
    assert matrix.columns[1:] == ["ID01", "ID02", "ID03", "ID04"]

    # --tmp tables are named and tagged after the pseudonym
    pseudonym = key["anonymised_id"][0]
    tmp_table = pl.read_csv(out / f"{pseudonym}_GL_DB_filtered_variants.tsv", separator="\t")
    assert set(tmp_table["VCF_SAMPLE_ID"].to_list()) == {pseudonym}

    # No real sample ID may survive in any shared artefact (the key is private)
    for path in out.iterdir():
        if path.suffix == ".tsv" and "key" not in path.name:
            text = path.read_text()
            for real_id in ("A", "B", "C", "D"):
                assert f"\t{real_id}\t" not in text, path.name
                assert f"\t{real_id}\n" not in text, path.name
    # Per-sample output files are named after the pseudonym, never the real ID
    per_sample = sorted(p.name for p in out.glob("*_GL_DB_filtered_variants.tsv"))
    assert per_sample == [f"ID{index:02d}_GL_DB_filtered_variants.tsv" for index in range(1, 5)]

    assert "Keep" in capsys.readouterr().out


def test_main_anonym_is_reproducible_with_seed(tmp_path: Path, monkeypatch) -> None:
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out_a, out_b = tmp_path / "a", tmp_path / "b"

    _run_cli(monkeypatch, run, out_a, "--anonym", "--seed", "5")
    _run_cli(monkeypatch, run, out_b, "--anonym", "--seed", "5")

    key_a = pl.read_csv(out_a / "E2E_sample_id_key.tsv", separator="\t")
    key_b = pl.read_csv(out_b / "E2E_sample_id_key.tsv", separator="\t")
    assert key_a.equals(key_b)


def test_main_anonym_changes_mapping_with_different_seed(
    tmp_path: Path, monkeypatch
) -> None:
    run = _rna_dataset_as_run_folder(tmp_path / "run")
    out_a, out_b = tmp_path / "a", tmp_path / "b"

    _run_cli(monkeypatch, run, out_a, "--anonym", "--seed", "1")
    _run_cli(monkeypatch, run, out_b, "--anonym", "--seed", "2")

    key_a = pl.read_csv(out_a / "E2E_sample_id_key.tsv", separator="\t")
    key_b = pl.read_csv(out_b / "E2E_sample_id_key.tsv", separator="\t")
    assert not key_a.equals(key_b)


def test_main_anonym_without_seed_reports_the_seed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = _rna_dataset_as_run_folder(tmp_path / "run")

    _run_cli(monkeypatch, run, tmp_path / "out", "--anonym")

    assert "using seed" in capsys.readouterr().out


def test_main_seed_without_anonym_is_ignored(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = _make_run_folder(tmp_path / "run", {
        "S1": [_variant("1:g.1A>T", "0.010")],
        "S2": [_variant("1:g.1A>T", "0.400")],
    })

    _run_cli(monkeypatch, run, tmp_path / "out", "--seed", "5")

    assert not (tmp_path / "out" / "E2E_sample_id_key.tsv").exists()
    assert "--seed only applies to --anonym" in capsys.readouterr().out

