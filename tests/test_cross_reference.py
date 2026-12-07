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
from matplotlib import colors as mcolors

# Allow import from the project root (no package install required)
sys.path.insert(0, str(Path(__file__).parent.parent))

from cross_reference_GL_DB import (
    _SEQUENTIAL_BLUES,
    _VARIANT_COLS,
    _XREF_COLS,
    _blue_ramp_zero_white,
    build_cross_reference_table,
    build_intersection_matrix,
    build_overlap_vaf_matrix,
    cluster_vaf_matrix,
    discover_pcgr_files,
    load_complete_gl_db_data,
    load_gl_db_variants,
    main,
    plot_intersection_heatmap,
    plot_variant_sample_heatmap,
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


_TSV_COLUMNS = ["TAL", "AF_TUMOR", "GENOMIC_CHANGE", "GLOBAL_AF_1KG", "SYMBOL", "VCF_SAMPLE_ID"]


def _variant(genomic_change: str, af_tumor: str, tal: str = "GL_DB",
             symbol: str = "GENE", kg_af: str = "0.001") -> dict[str, str]:
    """One row of a synthetic PCGR tiers TSV (all values string-encoded)."""
    return {
        "TAL":            tal,
        "AF_TUMOR":       af_tumor,
        "GENOMIC_CHANGE": genomic_change,
        "GLOBAL_AF_1KG":  kg_af,
        "SYMBOL":         symbol,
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
    """Materialise the shared COMPLETE dataset as a TSOPPI run folder on disk."""
    for sample_id, df in COMPLETE.items():
        path = _pcgr_path(root / sample_id, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.with_columns(pl.lit("0.001").alias("GLOBAL_AF_1KG")).write_csv(
            path, separator="\t"
        )
    return root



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


# ─────────────────────────────────────────────────────────────────────────────
# build_cross_reference_table
# ─────────────────────────────────────────────────────────────────────────────

def test_xref_row_count(xref_table: pl.DataFrame) -> None:
    """Three unique (ref, query, variant) combinations are expected."""
    assert xref_table.height == 3


def test_xref_output_columns(xref_table: pl.DataFrame) -> None:
    expected = {"AF_TUMOR", "GENOMIC_CHANGE", "SYMBOL", "sampleID_reference", "sampleID_query"}
    assert set(xref_table.columns) == expected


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

def test_intersection_matrix_shape(intersection_matrix: pl.DataFrame) -> None:
    n = len(FILTERED)
    assert intersection_matrix.height == n
    assert len(intersection_matrix.columns) == n + 1  # +1 for "sample" column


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


def test_overlap_v2_excluded(overlap_vaf: tuple) -> None:
    """V2 is above VAF_th in the only sample that has it (A); it must be absent."""
    variant_ids, _, _, _ = overlap_vaf
    assert "2:g.200G>A" not in variant_ids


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


def test_cluster_with_real_dataset(overlap_vaf: tuple) -> None:
    """Clustering on the full test dataset returns valid permutations."""
    variant_ids, sample_ids, vaf_data, _ = overlap_vaf
    variant_order, sample_order = cluster_vaf_matrix(vaf_data, variant_ids, sample_ids)

    assert sorted(variant_order) == list(range(len(variant_ids)))
    assert sorted(sample_order)  == list(range(len(sample_ids)))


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
# Colour ramp — locks in the "0 is pure white, darkest is #2171b5" contract
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def blue_ramp():
    return _blue_ramp_zero_white()


def test_colormap_zero_is_pure_white(blue_ramp) -> None:
    assert mcolors.to_hex(blue_ramp(0.0)) == "#ffffff"


def test_colormap_max_is_palette_end(blue_ramp) -> None:
    assert mcolors.to_hex(blue_ramp(1.0)).lower() == _SEQUENTIAL_BLUES[-1]


@pytest.mark.parametrize("index,expected_hex", list(enumerate(_SEQUENTIAL_BLUES, start=1)))
def test_colormap_nodes_match_palette(blue_ramp, index: int, expected_hex: str) -> None:
    """Each palette tone sits at an evenly spaced node: white plus six tones."""
    position = index / len(_SEQUENTIAL_BLUES)
    assert blue_ramp(position)[:3] == pytest.approx(mcolors.to_rgb(expected_hex), abs=1e-2)


def test_colormap_darkens_monotonically(blue_ramp) -> None:
    """Brightness must never increase as the value grows."""
    luminances = [
        sum(blue_ramp(v)[:3]) for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    assert luminances == sorted(luminances, reverse=True)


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


def test_main_end_to_end(tmp_path: Path, monkeypatch) -> None:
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

