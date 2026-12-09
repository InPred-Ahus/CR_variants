#!/usr/bin/env python3
"""
cross_reference_GL_DB.py

Identify rare GL_DB germline-database variants in a TSOPPI run and detect
cross-sample contamination by comparing low-VAF variants in each sample against
all GL_DB variants in every other sample.

Algorithm
---------
1. Per-sample: retain GL_DB variants with AF_TUMOR <= VAF_th  (reference set)
2. Per-sample: load all GL_DB variants regardless of VAF       (query set)
3. Cross-reference: for each (ref, query) pair, look up ref's filtered variants
   in query's complete data — no second VAF filter is applied on lookup
4. Report intersection counts and visualise as heatmap + VAF matrix

This design exposes cases where a variant is rare in one sample (low VAF) but
present at any frequency in another, which is the contamination signal of interest.

Usage
-----
    uv run cross_reference_GL_DB.py \\
        --TSOPPI_folder PATH        \\
        [--alias NAME]              \\
        [--VAF_th 0.02]             \\
        [--RNA] [--RDP_th 100]      \\
        [--anonym]                  \\
        [--output_dir PATH]         \\
        [--tmp]

Outputs (written to output_dir, default: TSOPPI_folder)
-------------------------------------------------------
    {alias}_GL_DB_cross_reference_table.tsv   long-format shared-variant table
    {alias}_GL_DB_intersection_matrix.tsv     N x N count matrix
    {alias}_GL_DB_intersection_heatmap.pdf    barplot + intersection heatmap
    {alias}_GL_DB_variant_sample_heatmap.pdf  VAF heatmap (overlap variants only)
    {sample}_GL_DB_filtered_variants.tsv      per-sample filtered tables (--tmp)

With --RNA, four more outputs are written with an _RNA infix (cross-reference
table, intersection matrix, intersection heatmap, variant-sample RVAF heatmap).

With --anonym, sample IDs are replaced by ID01, ID02, ... everywhere and
{alias}_sample_id_key.tsv maps pseudonyms back to the real IDs (keep it private).
"""
import argparse
import secrets
import sys
from pathlib import Path

import polars as pl

# Columns retained throughout the analysis
_VARIANT_COLS = ["TAL", "AF_TUMOR", "GENOMIC_CHANGE", "SYMBOL", "VCF_SAMPLE_ID"]
_XREF_COLS    = ["AF_TUMOR", "GENOMIC_CHANGE", "SYMBOL", "sampleID_reference", "sampleID_query"]


# ----------------------------- #
# Command-line argument parsing # 
# ----------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-reference rare GL_DB variants across samples in a TSOPPI run folder."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--alias",
        type=str,
        default="cross-ref_GL_DB",
        metavar="STR",
        help="Alias/name for this analysis run. Used in plot title and output file names.",
    )
    parser.add_argument(
        "--VAF_th",
        type=float,
        default=0.02,
        metavar="FLOAT",
        help="Maximum AF_TUMOR threshold for variant selection. "
             "Variants with missing AF_TUMOR are excluded.",
    )
    parser.add_argument(
        "--RDP_th",
        type=int,
        default=100,
        metavar="INT",
        help="Minimum RNA read depth (RDP) for a variant to be assessed in the "
             "RNA analysis. Only used with --RNA.",
    )
    parser.add_argument(
        "--RNA",
        action="store_true",
        default=False,
        help="Also run the RNA analysis (RVAF). Requires the PCGR TSVs to carry "
             "the RDP and RVAF columns; skipped with a message otherwise.",
    )
    parser.add_argument(
        "--anonym",
        action="store_true",
        default=False,
        help="Replace sample IDs with pseudonyms (ID01, ID02, ...) in every "
             "output, and write a sample_id <-> anonymised_id key table.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="INT",
        help="Seed for the anonymisation order (only used with --anonym). "
             "Makes the pseudonym assignment reproducible; without it a random "
             "seed is chosen and reported.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory for all output files. Created if absent. "
             "Defaults to TSOPPI_folder.",
    )
    parser.add_argument(
        "--tmp",
        action="store_true",
        default=False,
        help="Also export per-sample filtered variant tables as TSV files.",
    )
    parser.add_argument(
        "--TSOPPI_folder",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to the TSOPPI run folder containing per-sample subdirectories.",
    )
    return parser.parse_args()


# -------------- #
# File discovery # 
# -------------- #

def discover_pcgr_files(run_folder: Path) -> dict[str, Path]:
    """
    Walk immediate subdirectories of run_folder and locate the PCGR tiers TSV
    for each sample.  Directories ending with '_metrics_plots' are ignored.

    Returns
    -------
    dict mapping sample_id -> absolute Path of the tiers TSV.
    """
    pcgr_files: dict[str, Path] = {}

    for sample_dir in sorted(run_folder.iterdir()):
        if not sample_dir.is_dir():
            continue
        if sample_dir.name.endswith("_metrics_plots"):
            continue

        sample_id = sample_dir.name
        # Glob is robust to PCGR version differences in the folder name.
        matches = sorted(
            sample_dir.glob(
                f"{sample_id}_PCGR_*_all/{sample_id}.pcgr_acmg.grch37.snvs_indels.tiers.tsv"
            )
        )

        if not matches:
            print(
                f"[WARNING] No PCGR tiers TSV found for sample '{sample_id}' — skipping.",
                file=sys.stderr,
            )
            continue

        if len(matches) > 1:
            print(
                f"[WARNING] Multiple PCGR tiers TSVs for '{sample_id}'; using: {matches[0]}",
                file=sys.stderr,
            )

        pcgr_files[sample_id] = matches[0]

    return pcgr_files


# --------- #
# Filtering # 
# --------- #

def load_gl_db_variants(tsv_path         : Path,
                        vaf_th           : float | None = None,
                        value_col        : str = "AF_TUMOR",
                        min_depth        : float | None = None,
                        depth_col        : str = "RDP",
                        require_positive : bool = False) -> pl.DataFrame:
    """
    Load GL_DB variants from a PCGR tiers TSV.

    Always filters by TAL == "GL_DB" and by the requested value column being
    present. Optionally applies a minimum read depth and a VAF threshold.

    The selected value column is renamed to the canonical ``AF_TUMOR`` in the
    returned frame, so every downstream function works unchanged whether the
    values are DNA (AF_TUMOR) or RNA (RVAF) frequencies.

    Parameters
    ----------
    tsv_path : Path
        Path to the PCGR tiers TSV file.
    vaf_th : float | None
        If provided, filter to value <= vaf_th.
        If None, return all GL_DB variants with the value present.
    value_col : str
        Column holding the frequency to analyse: "AF_TUMOR" for DNA (default),
        "RVAF" for RNA.
    min_depth : float | None
        If provided, keep only variants with ``depth_col`` >= min_depth. RNA
        frequencies are meaningless without sufficient RNA read support.
    depth_col : str
        Column holding sequencing depth; "RDP" (RNA depth) by default.
    require_positive : bool
        If True, drop variants with a value of 0. Used for the RNA query set,
        where "present" must mean "alt reads were actually observed".

    Returns
    -------
    DataFrame with selected columns (_VARIANT_COLS)
    """
    df = pl.read_csv(tsv_path, separator="\t", infer_schema_length=0)

    # String-encoded "NA" → null; then cast to float for numeric comparison.
    # Rename to the canonical value column so downstream code stays modality-agnostic.
    df = df.with_columns(
        pl.col(value_col).replace("NA", None).cast(pl.Float64).alias("AF_TUMOR"),
    )

    # Optional depth filter (RNA only): low-depth calls cannot be assessed
    if min_depth is not None:
        df = df.with_columns(
            pl.col(depth_col).replace("NA", None).cast(pl.Float64).alias("_DEPTH")
        ).filter(pl.col("_DEPTH") >= min_depth)

    # Base filter: TAL == GL_DB AND value is present
    df = df.filter(
        (pl.col("TAL") == "GL_DB")
        & pl.col("AF_TUMOR").is_not_null()
    )

    if require_positive:
        df = df.filter(pl.col("AF_TUMOR") > 0)

    # Optional VAF threshold
    if vaf_th is not None:
        df = df.filter(pl.col("AF_TUMOR") <= vaf_th)

    return df.select(_VARIANT_COLS)


def build_anonymisation_map(sample_ids: list[str], seed: int | None = None) -> dict[str, str]:
    """
    Map real sample IDs to pseudonyms (ID01, ID02, ...) in shuffled order.

    The assignment order is shuffled so the pseudonyms do not follow the
    alphabetical order of the real IDs (which would let anyone holding the
    cohort list reconstruct the mapping). Pass ``seed`` to make the shuffle
    reproducible; without it a fresh random order is generated per run, and the
    key table becomes the only way back to the real IDs.

    Parameters
    ----------
    sample_ids : list[str]
        Real sample identifiers (folder names).
    seed : int | None
        Seed for the shuffle. Same seed + same samples → same mapping.

    Returns
    -------
    dict mapping real sample ID → anonymised ID
    """
    import random

    ordered = sorted(sample_ids)
    random.Random(seed).shuffle(ordered)
    return {
        sample_id: f"ID{index:02d}"
        for index, sample_id in enumerate(ordered, start=1)
    }


def with_anonymised_sample_id(df: pl.DataFrame, sample_id: str) -> pl.DataFrame:
    """
    Overwrite VCF_SAMPLE_ID with the output-facing (possibly pseudonymous) ID.

    The column is exported in the per-sample `--tmp` tables, so leaving it
    untouched would leak the real sample name into an otherwise anonymised run.
    """
    return df.with_columns(pl.lit(sample_id).alias("VCF_SAMPLE_ID"))


# --------------- #
# Cross-reference # 
# --------------- #

def load_complete_gl_db_data(pcgr_files: dict[str, Path]) -> dict[str, pl.DataFrame]:
    """
    Load complete GL_DB variants from all samples without VAF threshold filtering.
    
    Returns
    -------
    dict[sample_id] → DataFrame with all GL_DB variants (TAL=="GL_DB", AF_TUMOR present)
    """
    complete_data: dict[str, pl.DataFrame] = {}
    
    for sample_id, tsv_path in pcgr_files.items():
        complete_data[sample_id] = load_gl_db_variants(tsv_path, vaf_th=None)
    
    return complete_data


def tsv_has_rna_columns(tsv_path: Path) -> bool:
    """
    True if the PCGR tiers TSV carries the RNA columns RDP and RVAF.

    Reads only the header line: letting polars parse the file here would trip
    over non-numeric markers such as 'NA' in unrelated columns.
    """
    with tsv_path.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
    return {"RDP", "RVAF"}.issubset(header)


def build_rna_reference_set(dna_filtered   : dict[str, pl.DataFrame],
                            rna_assessable : dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """
    RNA reference set: per sample, the variants that are DNA-rare in that same
    sample and had enough RNA depth to be assessed.

    The DNA reference set answers "which variants look rare in this sample?".
    Restricting it to RNA-assessable variants keeps the RNA arm focused: only
    variants that were actually covered in the sample's own RNA can be checked
    for cross-sample sharing on the RNA side.

    Parameters
    ----------
    dna_filtered : dict[sample_id] → DataFrame of DNA variants passing VAF_th
    rna_assessable : dict[sample_id] → DataFrame of RNA variants with
        RDP >= RDP_th and RVAF > 0 (covered and detected)

    Returns
    -------
    dict[sample_id] → DataFrame with the RNA rows of that sample's DNA-rare variants
    """
    reference: dict[str, pl.DataFrame] = {}

    for sample_id, rna_df in rna_assessable.items():
        dna_df = dna_filtered.get(sample_id)
        if dna_df is None or dna_df.is_empty():
            reference[sample_id] = rna_df.clear()
            continue

        rare_variants = set(dna_df["GENOMIC_CHANGE"].to_list())
        reference[sample_id] = rna_df.filter(
            pl.col("GENOMIC_CHANGE").is_in(rare_variants)
        )

    return reference


def build_cross_reference_table(filtered : dict[str, pl.DataFrame],
                                complete : dict[str, pl.DataFrame]) -> pl.DataFrame:
    """
    For every (reference, query) pair where reference != query, find variants
    from the reference sample's FILTERED set (VAF <= threshold) in the query
    sample's COMPLETE data (all GL_DB variants, no threshold).

    The resulting long-format table replaces VCF_SAMPLE_ID with two columns:
    sampleID_reference and sampleID_query.  Variant-level data (AF_TUMOR, etc.)
    reflects the query sample's observation.
    """
    rows: list[pl.DataFrame] = []

    for ref_id, ref_df in filtered.items():

        # Skip empty reference samples (no filtered variants)
        if ref_df.is_empty():
            continue

        ref_variants = set(ref_df["GENOMIC_CHANGE"].to_list())

        for query_id, query_df in complete.items():

            # Skip self-comparison and empty query samples (no GL_DB variants)
            if query_id == ref_id or query_df.is_empty():
                continue

            # Find shared variants between reference's filtered set and query's complete set
            shared = query_df.filter(pl.col("GENOMIC_CHANGE").is_in(ref_variants))
            if shared.is_empty():
                continue

            rows.append(
                shared
                .drop("VCF_SAMPLE_ID")
                .with_columns(
                    pl.lit(ref_id).alias("sampleID_reference"),
                    pl.lit(query_id).alias("sampleID_query"),
                )
                .select(_XREF_COLS)
            )

    if not rows:
        return pl.DataFrame(
            schema={
                "AF_TUMOR":           pl.Float64,
                "GENOMIC_CHANGE":     pl.Utf8,
                "SYMBOL":             pl.Utf8,
                "sampleID_reference": pl.Utf8,
                "sampleID_query":     pl.Utf8,
            }
        )

    result = pl.concat(rows)

    # Sort by chromosome (numeric) then by full GENOMIC_CHANGE for natural ordering
    result = result.with_columns(
        pl.col("GENOMIC_CHANGE").str.extract(r'^(\d+)', 1).cast(pl.Int64).alias("_chrom_num")
    ).sort(["_chrom_num", "GENOMIC_CHANGE"]).drop("_chrom_num")
    return result


def build_intersection_matrix(filtered: dict[str, pl.DataFrame],
                              complete: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """
    Build a sample × sample integer matrix of variant presence counts.

    Reference set (rows): variants from filtered data (threshold applied)
    Query set (columns): variants from complete data

    Diagonal: size of that sample's reference set, so the diagonal always
    matches the corresponding bar in the barplot. Off-diagonal
    [ref, query]: how many of ref's reference variants are present in query's
    complete data.

    The diagonal is reported from the reference set rather than recomputed as an
    intersection. For DNA the two are identical (the reference set is a subset
    of that sample's complete data), but for RNA the query set only holds
    variants detected in RNA (RVAF > 0), so a reference variant covered at
    RVAF = 0 would otherwise make the diagonal smaller than the bar.

    Parameters
    ----------
    filtered : dict[sample_id] → DataFrame with variants passing the threshold
    complete : dict[sample_id] → DataFrame with the query set for that sample
    """
    sample_ids = list(filtered.keys())

    reference_sets = {
        sample_id: set(df["GENOMIC_CHANGE"].to_list()) if not df.is_empty() else set()
        for sample_id, df in filtered.items()
    }
    query_sets = {
        sample_id: set(complete[sample_id]["GENOMIC_CHANGE"].to_list())
                    if not complete[sample_id].is_empty() else set()
        for sample_id in sample_ids
    }

    data: dict[str, list[int]] = {"sample": sample_ids}

    for query_id in sample_ids:
        counts: list[int] = []
        for ref_id in sample_ids:
            if ref_id == query_id:
                # Self-count = reference-set size (see docstring)
                counts.append(len(reference_sets[ref_id]))
            else:
                counts.append(len(reference_sets[ref_id] & query_sets[query_id]))
        data[query_id] = counts

    return pl.DataFrame(data)


def build_overlap_vaf_matrix(filtered: dict[str, pl.DataFrame],
                             complete: dict[str, pl.DataFrame]) -> tuple[list[str], list[str], dict[str, dict[str, float]], set[tuple[str, str]]]:
    """
    Build a VAF matrix restricted to variants that are relevant overlaps:
    variants that passed VAF_th in at least one reference sample AND appear
    in at least one other sample's complete GL_DB data.

    Returns
    -------
    variant_ids    : sorted list of GENOMIC_CHANGE strings
    sample_ids     : sorted list of sample identifiers
    vaf_data       : dict[variant_id][sample_id] = VAF (0.0 if absent in that sample)
    filtered_cells : set of (variant_id, sample_id) tuples that passed VAF_th
    """

    # Collect variants that passed VAF_th in any sample AND appear in another
    # This ensures we only include variants that are relevant for cross-sample contamination analysis.
    relevant: set[str] = set()
    for ref_id, ref_df in filtered.items():
        if ref_df.is_empty():
            continue
        ref_variants = set(ref_df["GENOMIC_CHANGE"].to_list())
        for query_id, query_df in complete.items():
            if query_id == ref_id or query_df.is_empty():
                continue
            relevant.update(ref_variants & set(query_df["GENOMIC_CHANGE"].to_list()))

    variant_ids = sorted(relevant)
    sample_ids = sorted(complete.keys())

    vaf_data: dict[str, dict[str, float]] = {v: {s: 0.0 for s in sample_ids} for v in variant_ids}

    # Track which cells passed VAF_th (for star annotation in heatmap)
    filtered_cells: set[tuple[str, str]] = set()
    for sample_id, df in filtered.items():
        if df.is_empty():
            continue
        filtered_vars = set(df["GENOMIC_CHANGE"].to_list())
        for variant in filtered_vars:
            if variant in relevant:
                filtered_cells.add((variant, sample_id))

    for sample_id, df in complete.items():
        if df.is_empty() or not relevant:
            continue
        per_variant = (
            df.filter(pl.col("GENOMIC_CHANGE").is_in(relevant))
            .select(["GENOMIC_CHANGE", "AF_TUMOR"])
            .group_by("GENOMIC_CHANGE")
            .agg(pl.col("AF_TUMOR").max())
        )
        for row in per_variant.iter_rows(named=True):
            if row["AF_TUMOR"] is not None:
                vaf_data[row["GENOMIC_CHANGE"]][sample_id] = float(row["AF_TUMOR"])

    return variant_ids, sample_ids, vaf_data, filtered_cells


def cluster_vaf_matrix(vaf_data    : dict[str, dict[str, float]],
                       variant_ids : list[str],
                       sample_ids  : list[str]) -> tuple[list[int], list[int]]:
    """
    Hierarchically cluster both axes of a VAF matrix (Ward linkage, Euclidean distance).

    Returns
    -------
    variant_order : leaf indices to reorder variants
    sample_order  : leaf indices to reorder samples
    """
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist

    matrix = np.array(
        [[vaf_data[v][s] for s in sample_ids] for v in variant_ids],
        dtype=float,
    )

    def _leaf_order(data: np.ndarray) -> list[int]:
        if data.shape[0] <= 1:
            return [0]
        return list(dendrogram(linkage(pdist(data, metric="euclidean"), method="ward"), no_plot=True)["leaves"])

    return _leaf_order(matrix), _leaf_order(matrix.T)


# ------------- #
# Visualisation #
# ------------- #

# Sequential blue ramp (ColorBrewer "Blues", 6 classes). The darkest tone is
# deliberately capped at #2171b5 so high values stay readable instead of
# saturating to near-black.
_SEQUENTIAL_BLUES: tuple[str, ...] = (
    "#eff3ff",
    "#c6dbef",
    "#9ecae1",
    "#6baed6",
    "#4292c6",
    "#2171b5",
)

# Sequential red ramp (ColorBrewer "Reds", 7 classes) for the RNA figures. It
# runs lighter and wider than the blue ramp so RNA frequencies with different
# dynamic ranges still separate visually; 0 is anchored at pure white.
_SEQUENTIAL_REDS: tuple[str, ...] = (
    "#fee5d9",
    "#fcbba1",
    "#fc9272",
    "#fb6a4a",
    "#ef3b2c",
    "#cb181d",
)


def _contrasting_text_colour(cmap, position: float) -> str:
    """
    Pick black or white text for the fill colour at ``position`` (0–1 of the scale).

    Uses WCAG relative luminance so the choice follows the actual palette rather
    than a hard-coded threshold: light fills get charcoal text, dark fills get
    white. Keeps annotations legible for both the blue DNA and red RNA ramps.
    """
    r, g, b = cmap(position)[:3]

    def _linearise(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    luminance = 0.2126 * _linearise(r) + 0.7152 * _linearise(g) + 0.0722 * _linearise(b)
    # Contrast against black is (L + 0.05) / 0.05; against white 1.05 / (L + 0.05).
    # The two cross at L ≈ 0.18, where both reach ≈ 4.6:1.
    return "white" if luminance < 0.18 else "#1a1a1a"


def _ramp_zero_white(tones: tuple[str, ...], name: str):
    """
    Build a sequential colormap with pure white at 0 and ``tones[-1]`` at the max.

    Prepend white to the palette so that a value of 0 (absent / no signal) is
    strictly white, then step through the supplied tones up to the maximum.

    Parameters
    ----------
    tones : tuple[str, ...]
        Sequential palette, lightest first.
    name : str
        Registered colormap name.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, ("#ffffff",) + tones, N=256)


def _blue_ramp_zero_white():
    """Blue sequential colormap for DNA allele frequencies; 0 is pure white."""
    return _ramp_zero_white(_SEQUENTIAL_BLUES, "blue_ramp_zero_white")


def _red_ramp_zero_white():
    """Red sequential colormap for RNA allele frequencies; 0 is pure white."""
    return _ramp_zero_white(_SEQUENTIAL_REDS, "red_ramp_zero_white")


def plot_intersection_heatmap(matrix        : pl.DataFrame,
                              sample_counts : dict[str, int],
                              output_path   : Path,
                              vaf_th        : float,
                              alias         : str,
                              cmap          = None,
                              title         : str | None = None,
                              bar_color     : str | None = None) -> None:
    """
    Composite figure: barplot of per-sample rare variant counts (top panel) and
    pairwise intersection heatmap (bottom panel).

    Displays the full asymmetric matrix (rows=reference, columns=query) to show
    contamination flow in both directions. Built with matplotlib for vector PDF output.
    Aesthetics follow plotnine / ggplot2 conventions: white panel background,
    light grid lines, white-to-colour continuous fill scale.

    Parameters
    ----------
    matrix : pl.DataFrame
        Intersection count matrix with a "sample" column plus one column per sample.
    sample_counts : dict[str, int]
        Reference-set size per sample, shown as the top barplot.
    output_path : Path
        Destination PDF.
    vaf_th : float
        Threshold used for the reference set; only used in the default title.
    alias : str
        Run label used in the default title.
    cmap : matplotlib.colors.Colormap | None
        Fill scale. Defaults to the blue DNA ramp; pass ``_red_ramp_zero_white()``
        for the RNA figure.
    title : str | None
        Full figure title. Defaults to "{alias} — GL_DB variants (AF ≤ {vaf_th})".
    bar_color : str | None
        Colour of the top barplot. Defaults to the darkest tone of ``cmap``, so
        the bars match the figure hue (blue for DNA, red for RNA).
    """
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    import numpy as np

    sample_ids = matrix["sample"].to_list()
    n          = len(sample_ids)
    counts     = [sample_counts[s] for s in sample_ids]

    # Numeric matrix (row i = reference sample i, col j = query sample j)
    # This is asymmetric: mat[ref, query] = ref's filtered variants found in query's complete data
    mat = np.array(
        [
            [matrix.filter(pl.col("sample") == ref).select(qry).item()
             for qry in sample_ids]
            for ref in sample_ids
        ],
        dtype=float,
    )

    # Color scale based on all off-diagonal values (asymmetric contamination signals)
    # Diagonal cells are self-counts (filtered variants per sample)
    off_diag_values = mat[~np.eye(mat.shape[0], dtype=bool)]
    off_diag_values = off_diag_values[off_diag_values > 0]  # exclude zeros
    # Use fixed cap of 50 for good color differentiation; values > 50 saturate to darkest blue
    vmax = max(50, off_diag_values.max()) if len(off_diag_values) > 0 else 50

    # Custom sequential ramp anchored at pure white so 0 counts read as no signal
    cmap = cmap if cmap is not None else _blue_ramp_zero_white()

    # ── Figure geometry ──────────────────────────────────────────────────────
    # Panel heights are specified in inches and placed explicitly, so the
    # barplot keeps a fixed, readable height instead of taking a fraction of a
    # figure that grows with the cohort. The matrix absorbs the remaining space.
    bar_h   = 2.2                                  # inches
    heat_h  = max(6.0, n * 0.45)                   # inches
    left_in, right_in   = 1.8, 1.6                 # room for y-label / colourbar
    top_in,  bottom_in  = 1.3, 1.1                 # title / x-label + legend
    gap_in              = 0.4                      # space between the panels

    fig_w = max(8.0, n * 1.1)                      # narrower than before
    fig_h = top_in + bar_h + gap_in + heat_h + bottom_in
    plot_w = fig_w - left_in - right_in

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax_bar = fig.add_axes([
        left_in / fig_w,
        (bottom_in + heat_h + gap_in) / fig_h,
        plot_w / fig_w,
        bar_h / fig_h,
    ])
    ax_heat = fig.add_axes([
        left_in / fig_w,
        bottom_in / fig_h,
        plot_w / fig_w,
        heat_h / fig_h,
    ], sharex=ax_bar)

    # ── Barplot ──────────────────────────────────────────────────────────────
    # Bars follow the figure hue: darkest tone of the ramp (blue DNA / red RNA)
    if bar_color is None:
        bar_color = cmap(1.0)
    x_pos = np.arange(n)
    bars  = ax_bar.bar(x_pos, counts, color=bar_color, alpha=0.85, width=0.65,
                       zorder=3)
    y_nudge = max(counts, default=0) * 0.025
    for bar, count in zip(bars, counts):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            count + y_nudge,
            str(count),
            ha="center", va="bottom", fontsize=8.5, color="#1a1a1a",
        )
    ax_bar.set_xlim(-0.5, n - 0.5)
    ax_bar.set_ylim(0, max(max(counts, default=0), 1) * 1.15)
    ax_bar.set_xticks([])
    ax_bar.tick_params(labelbottom=False)
    ax_bar.set_ylabel("Variant count", fontsize=10)
    # Default title keeps the DNA wording; the RNA figure passes its own title.
    ax_bar.set_title(
        title if title is not None else f"{alias} — GL_DB variants (AF ≤ {vaf_th})",
        fontsize=14, pad=12, loc="center", fontweight="bold",
    )
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.yaxis.grid(True, color="#e0e0e0", linestyle="--", linewidth=0.7,
                      zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.set_facecolor("white")

    # ── Heatmap ───────────────────────────────────────────────────────────────
    # imshow: pixel (j, i) = mat[i, j]; row 0 displayed at top by default.
    # Show full asymmetric matrix to visualize contamination flow in both directions
    im = ax_heat.imshow(
        mat, cmap=cmap, vmin=0, vmax=vmax,
        aspect="auto", interpolation="nearest",
    )
    # Rasterise the colour mesh only: labels and axes stay vector, but the PDF
    # no longer carries one vector object per cell when the matrix is large.
    im.set_rasterized(True)
    # Mark the diagonal (self-counts) with a neutral grey background so it reads
    # as a separate reference. The shading is structural: it is drawn for every
    # diagonal cell, including zeros, so the diagonal never looks like the
    # "0 = white" off-diagonal cells.
    for i in range(n):
        ax_heat.add_patch(
            plt.Rectangle((i - 0.5, i - 0.5), 1, 1,
                          facecolor="#d2cece", edgecolor="none", zorder=1)
        )
    # Cell text with adaptive colour (white on dark cells, charcoal on light)
    # Diagonal cells: bold, larger font (self-counts); off-diagonal: standard adaptive text
    for i in range(n):
        for j in range(n):
            is_diagonal = (i == j)
            
            if is_diagonal:
                # Diagonal: bold, larger text for self-counts
                ax_heat.text(
                    j, i, str(int(mat[i, j])),
                    ha="center", va="center",
                    fontsize=10, fontweight="bold", color="#1a1a1a",
                )
            else:
                # Off-diagonal: adaptive text colour driven by the fill luminance
                position = mat[i, j] / vmax if vmax > 0 else 0.0
                ax_heat.text(
                    j, i, str(int(mat[i, j])),
                    ha="center", va="center", fontsize=8.5,
                    color=_contrasting_text_colour(cmap, position),
                )

    ax_heat.set_xticks(x_pos)
    ax_heat.set_xticklabels(sample_ids, rotation=35, ha="center", fontsize=8)
    # Move x-axis tick labels to top, but keep "Query sample" label at bottom
    ax_heat.xaxis.tick_top()
    ax_heat.xaxis.set_label_position('bottom')
    ax_heat.set_yticks(x_pos)
    ax_heat.set_yticklabels(sample_ids, fontsize=8)
    ax_heat.set_xlabel("Query sample", fontsize=10)
    ax_heat.set_ylabel("Reference sample", fontsize=10)
    ax_heat.tick_params(length=0)
    ax_heat.set_facecolor("white")
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    # Thin grid lines to separate cells
    for pos in np.arange(n) - 0.5:
        ax_heat.axhline(pos, color="white", linewidth=0.8)
        ax_heat.axvline(pos, color="white", linewidth=0.8)

    fig.savefig(output_path, bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Heatmap saved to: {output_path}")


def plot_variant_sample_heatmap(vaf_data       : dict[str, dict[str, float]],
                                variant_ids    : list[str],
                                sample_ids     : list[str],
                                variant_order  : list[int],
                                sample_order   : list[int],
                                output_path    : Path,
                                alias          : str,
                                filtered_cells : set[tuple[str, str]] | None = None,
                                cmap           = None,
                                value_label    : str = "VAF",
                                star_note      : str = "passed VAF threshold") -> None:
    """
    Generate a publication-quality VAF heatmap: samples (rows) × variants (columns).
    
    Displays tumor allele frequencies for GL_DB variants across samples with 
    hierarchical clustering (Ward linkage, Euclidean distance) on both axes.
    Restricted to "relevant" variants (passed VAF_th in ≥1 sample AND appear in 
    another sample). Uses ColorBrewer Blues palette (white=0, dark blue=high VAF).
    Cell text: "{vaf:.2f}*" format (star if filtered_cells), adaptive colour.
    VAF = 0 (variant absent in that sample) renders strictly white. Output:
    vector PDF (dpi=150).

    Parameters
    ----------
    vaf_data : dict[str, dict[str, float]]
        Nested dictionary mapping variant ID → sample ID → VAF value.
        Structure: vaf_data[variant_id][sample_id] = float (VAF, 0.0-1.0).
        Expected to contain only "relevant" variants (shared across samples);
        missing entries default to 0.0 (variant absent in that sample).
        Variant IDs are GENOMIC_CHANGE strings (e.g., "chr2:g.178422076C>T"),
        sample IDs are from TSOPPI folder structure.

    variant_ids : list[str]
        Sorted list of variant identifiers (GENOMIC_CHANGE format).
        These will be displayed as column headers (x-axis) in the heatmap.
        Expected to match keys in vaf_data.

    sample_ids : list[str]
        Sorted list of TSOPPI sample identifiers.
        These will be displayed as row headers (y-axis) in the heatmap.
        Expected to match keys in nested vaf_data dictionaries.

    variant_order : list[int]
        Leaf indices from hierarchical clustering of variants.
        Integer indices into variant_ids array specifying display order
        (left → right in heatmap). Produced by cluster_vaf_matrix().

    sample_order : list[int]
        Leaf indices from hierarchical clustering of samples.
        Integer indices into sample_ids array specifying display order
        (top → bottom in heatmap). Produced by cluster_vaf_matrix().

    output_path : Path
        Absolute or relative filesystem path for PDF output.
        File will be created or overwritten; parent directory must exist.
        Recommended naming: "{alias}_GL_DB_variant_sample_heatmap.pdf"

    alias : str
        User-provided name for this analysis run.
        Used in plot title and for file naming consistency.
        Example: "TSOPPI_Run_20250915" or "contamination_check_final"

    filtered_cells : set[tuple[str, str]] | None, optional
        Set of (variant_id, sample_id) tuples representing cells that
        passed the VAF threshold in their respective sample.
        Used for star (*) annotation: if (variant, sample) is in this set,
        the cell text will be appended with "*".
        Default: None (no star annotations, treated as empty set).

    cmap : matplotlib.colors.Colormap | None, optional
        Cell fill scale. Defaults to the blue DNA ramp; pass
        ``_red_ramp_zero_white()`` for the RNA figure.

    value_label : str, optional
        Name of the encoded quantity, used in the title and colourbar
        ("VAF" for DNA, "RNA VAF" for RNA).

    star_note : str, optional
        Explanation of the "*" marker shown in the title.

    Returns
    -------
    None
        Writes a vector PDF file to output_path. Console output includes
        success message with full file path and summary statistics.

    """
    if filtered_cells is None:
        filtered_cells = set()

    import matplotlib.pyplot as plt
    import numpy as np

    plt.switch_backend("Agg")

    n_variants = len(variant_ids)
    n_samples  = len(sample_ids)

    # Build reordered VAF matrix: samples (rows) × variants (columns)
    reordered_variants = [variant_ids[i] for i in variant_order]
    reordered_samples  = [sample_ids[j]  for j in sample_order]

    vaf_matrix = np.array(
        [[vaf_data[v][s] for v in reordered_variants] for s in reordered_samples],
        dtype=float,
    )

    # Figure geometry — square cells drive the panel size
    cell_in = max(0.5, min(1.2, 12.0 / max(n_variants, 1)))
    heat_h  = n_samples * cell_in

    fig_w = max(12.0, n_variants * cell_in + 5.0)   # 5.0 for y-labels + colorbar
    fig_h = max(4.0,  heat_h + 2.5)                 # 2.5 for title + x-labels

    fig, ax_heat = plt.subplots(figsize=(fig_w, fig_h), facecolor="white",
                                constrained_layout=True)

    # ── Heatmap — aspect="equal" enforces square cells ────────────────────
    # Custom sequential ramp anchored at white: value 0 (variant absent) is white.
    cmap = cmap if cmap is not None else _blue_ramp_zero_white()
    im = ax_heat.imshow(
        vaf_matrix, cmap=cmap, vmin=0, vmax=1,
        aspect="equal", interpolation="nearest",
    )
    # Rasterise the colour mesh only: labels and axes stay vector, but the PDF
    # no longer carries one vector object per cell when the matrix is large.
    im.set_rasterized(True)

    # Cell text: "{vaf:.2f}" with optional "*" suffix; adaptive color
    for i in range(n_samples):
        for j in range(n_variants):
            vaf = vaf_matrix[i, j]
            if vaf > 0.0:
                variant    = reordered_variants[j]
                sample     = reordered_samples[i]
                star       = "*" if (variant, sample) in filtered_cells else ""
                ax_heat.text(j, i, f"{vaf:.2f}{star}", ha="center", va="center",
                             color=_contrasting_text_colour(cmap, vaf),
                             fontsize=6, weight="bold")

    # Axis labels and ticks
    ax_heat.set_xticks(np.arange(n_variants))
    ax_heat.set_yticks(np.arange(n_samples))
    ax_heat.set_xticklabels(reordered_variants, rotation=45, ha="right", fontsize=7)
    ax_heat.set_yticklabels(reordered_samples, fontsize=9)
    ax_heat.set_xlabel("Variant", fontsize=10, fontweight="bold")
    ax_heat.set_ylabel("Sample ID", fontsize=10, fontweight="bold")

    # Minor grid lines for cell delineation
    ax_heat.set_xticks(np.arange(n_variants) - 0.5, minor=True)
    ax_heat.set_yticks(np.arange(n_samples) - 0.5, minor=True)
    ax_heat.grid(which="minor", color="white", linestyle="-", linewidth=0.8)

    ax_heat.spines[["top", "right"]].set_visible(False)
    ax_heat.tick_params(length=0)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, shrink=0.5)
    cbar.set_label(value_label, fontsize=10, fontweight="bold")
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:.2f}"))

    # Title
    title = (
        f"{alias} — GL_DB Variants {value_label} Matrix\n"
        f"Shared variants only (≥2 samples) | * : {star_note}"
    )
    fig.suptitle(title, fontsize=10, fontweight="bold")

    fig.savefig(output_path, bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"; Variant-sample VAF heatmap saved to: {output_path}")


def analyse_rna(pcgr_files   : dict[str, Path],
                dna_filtered : dict[str, pl.DataFrame],
                output_dir   : Path,
                alias        : str,
                vaf_th       : float,
                rdp_th       : int) -> None:
    """
    RNA arm of the analysis: repeat the cross-reference using RVAF instead of
    AF_TUMOR, restricted to variants with sufficient RNA read depth.

    Variant sets
    ------------
    RNA observable : RDP >= rdp_th AND RVAF > 0. A region covered at RVAF = 0
                     holds no signal for the variant itself, so it is discarded
                     rather than shown as a zero.
    RNA reference  : the sample's DNA-rare variants (AF_TUMOR <= vaf_th) that are
                     RNA observable in that same sample
    RNA query      : the same observable set, used as the material to search

    A non-zero off-diagonal cell therefore means: a variant that is rare in the
    reference sample's DNA was detected in the query sample's RNA, which is the
    RNA confirmation of a shared/contaminating haplotype. The diagonal is the
    reference-set size, which for RNA also equals the number of reference
    variants detected in the sample's own RNA (they are all observable).

    Writes the same four outputs as the DNA arm, with an ``_RNA`` infix and a
    red colour ramp.
    """
    print("; RNA cross-reference: DNA-rare variants (AF ≤ "
          f"{vaf_th}, RDP ≥ {rdp_th}, RVAF > 0) found in other samples' RNA")

    rna_observable = {
        sample_id: load_gl_db_variants(
            path, value_col="RVAF", min_depth=rdp_th, require_positive=True
        )
        for sample_id, path in pcgr_files.items()
    }
    rna_reference = build_rna_reference_set(dna_filtered, rna_observable)

    # Tables
    rna_xref = build_cross_reference_table(rna_reference, rna_observable)
    rna_xref_path = output_dir / f"{alias}_GL_DB_RNA_cross_reference_table.tsv"
    rna_xref.write_csv(rna_xref_path, separator="\t")
    print(f"; RNA cross-reference table: {rna_xref_path}")

    rna_matrix = build_intersection_matrix(rna_reference, rna_observable)
    rna_matrix_path = output_dir / f"{alias}_GL_DB_RNA_intersection_matrix.tsv"
    rna_matrix.write_csv(rna_matrix_path, separator="\t")
    print(f"RNA intersection matrix: {rna_matrix_path}")

    # Intersection figure (barplot + asymmetric matrix)
    rna_counts = {sample_id: df.height for sample_id, df in rna_reference.items()}
    plot_intersection_heatmap(
        rna_matrix, rna_counts,
        output_dir / f"{alias}_GL_DB_RNA_intersection_heatmap.pdf",
        vaf_th, alias,
        cmap=_red_ramp_zero_white(),
        # Vivid red for the bars: the darkest ramp tone reads almost black
        bar_color=_SEQUENTIAL_REDS[-2],
        title=(f"{alias} — GL_DB variants in RNA "
               f"(DNA AF ≤ {vaf_th}, RDP ≥ {rdp_th})"),
    )

    # Variant × sample RVAF heatmap
    variant_ids, sample_ids, rvaf_data, filtered_cells = build_overlap_vaf_matrix(
        rna_reference, rna_observable
    )
    print(f"Relevant RNA overlap variants: {len(variant_ids)}")

    if len(variant_ids) < 2:
        print(f"[INFO] Found {len(variant_ids)} relevant RNA variant(s); "
              "minimum 2 required. Skipping RNA VAF heatmap.")
        return

    variant_order, sample_order = cluster_vaf_matrix(rvaf_data, variant_ids, sample_ids)
    plot_variant_sample_heatmap(
        rvaf_data, variant_ids, sample_ids, variant_order, sample_order,
        output_dir / f"{alias}_GL_DB_RNA_variant_sample_heatmap.pdf", alias,
        filtered_cells,
        cmap=_red_ramp_zero_white(),
        value_label="RNA VAF",
        star_note="DNA-rare in this sample (RNA-assessable)",
    )


# ----------- #
# Entry point #
# ----------- #


def main() -> None:
    args = parse_args()

    # Validate TSOPPI run folder
    run_folder = args.TSOPPI_folder.resolve()
    if not run_folder.is_dir():
        print(f"[ERROR] Not a directory: {run_folder}", file=sys.stderr)
        sys.exit(1)

    # Prepare output directory
    output_dir = args.output_dir.resolve() if args.output_dir else run_folder
    output_dir.mkdir(parents=True, exist_ok=True)


    pcgr_files = discover_pcgr_files(run_folder)
    if not pcgr_files:
        print("[ERROR] No PCGR tiers TSV files found under the given folder.", file=sys.stderr)
        sys.exit(1)

    # --------------------------------------------------------------- #
    # Optional pseudonymisation, applied before anything is written    #
    # --------------------------------------------------------------- #
    if args.anonym:
        seed = args.seed
        if seed is None:
            seed = secrets.randbits(32)
            print(f"[INFO] No --seed given; using seed {seed} for the "
                  "anonymisation order. Pass --seed to reproduce this mapping.")

        id_map = build_anonymisation_map(list(pcgr_files), seed=seed)
        # Order samples by pseudonym so matrix rows/columns run ID01, ID02, ...
        pcgr_files = {
            new_id: pcgr_files[real_id]
            for real_id, new_id in sorted(id_map.items(), key=lambda item: item[1])
        }

        key_path = output_dir / f"{args.alias}_sample_id_key.tsv"
        pl.DataFrame({
            "sample_id":     list(id_map),
            "anonymised_id": list(id_map.values()),
        }).sort("anonymised_id").write_csv(key_path, separator="\t")
        print(f"[WARNING] Sample IDs anonymised ({len(id_map)} samples, seed {seed}). "
              f"Keep {key_path.name} private — it is the only link to the real IDs.")
    elif args.seed is not None:
        print("[INFO] --seed only applies to --anonym; ignoring it.")


    # ---------------------------------------------------- #
    # Step 1: Per-sample filtering (VAF threshold applied) #
    # ---------------------------------------------------- #
    filtered: dict[str, pl.DataFrame] = {}
    for sample_id, tsv_path in pcgr_files.items():
        df = load_gl_db_variants(tsv_path, args.VAF_th)
        if args.anonym:
            df = with_anonymised_sample_id(df, sample_id)
        filtered[sample_id] = df
        print(f"; Sample: {sample_id} - Hits: {df.height}")

        # Export per-sample filtered variants if requested
        if args.tmp:
            tmp_path = output_dir / f"{sample_id}_GL_DB_filtered_variants.tsv"
            df.write_csv(tmp_path, separator="\t")


    # ------------------------------------------------------------------
    # Step 2: Complete GL_DB data per sample (no VAF threshold)
    # ------------------------------------------------------------------
    complete = load_complete_gl_db_data(pcgr_files)
    if args.anonym:
        complete = {
            sample_id: with_anonymised_sample_id(df, sample_id)
            for sample_id, df in complete.items()
        }


    # ------------------------------------------------------- #
    # Step 3: Cross-reference (filtered ref → complete query) #
    # ------------------------------------------------------- #
    print("; Cross-reference: filtered variants from ref found in complete query data")
    xref_table = build_cross_reference_table(filtered, complete)
    xref_path = output_dir / f"{args.alias}_GL_DB_cross_reference_table.tsv"
    xref_table.write_csv(xref_path, separator="\t")
    print(f"; Cross-reference table: {xref_path}")


    # --------------------------------- #
    # Step 4: Intersection count matrix #
    # --------------------------------- #
    matrix = build_intersection_matrix(filtered, complete)
    matrix_path = output_dir / f"{args.alias}_GL_DB_intersection_matrix.tsv"
    matrix.write_csv(matrix_path, separator="\t")
    print(f"Intersection matrix  ({len(filtered)} x {len(filtered)} samples): {matrix_path}")


    # ------------------------------------------------------- #
    # Step 5: Intersection heatmap figure (barplot + heatmap) #
    # ------------------------------------------------------- #
    sample_counts = {sid: df.height for sid, df in filtered.items()}
    heatmap_path  = output_dir / f"{args.alias}_GL_DB_intersection_heatmap.pdf"
    plot_intersection_heatmap(matrix, sample_counts, heatmap_path, args.VAF_th, args.alias)

    # ------------------------------------------------------------------
    # Step 6: VAF heatmap — relevant overlaps with actual VAF values
    # ------------------------------------------------------------------
    print("Building VAF heatmap for relevant overlap variants")
    variant_ids, sample_ids, vaf_data, filtered_cells = build_overlap_vaf_matrix(filtered, complete)
    print(f"Relevant overlap variants: {len(variant_ids)}")

    if len(variant_ids) < 2:
        print(f"[INFO] Found {len(variant_ids)} relevant variant(s); minimum 2 required. Skipping VAF heatmap.")
    else:
        print(f"VAF matrix: {len(variant_ids)} variants x {len(sample_ids)} samples")
        variant_order, sample_order = cluster_vaf_matrix(vaf_data, variant_ids, sample_ids)

        vaf_heatmap_path = output_dir / f"{args.alias}_GL_DB_variant_sample_heatmap.pdf"
        plot_variant_sample_heatmap(vaf_data, variant_ids, sample_ids,
                                    variant_order, sample_order,
                                    vaf_heatmap_path, args.alias,
                                    filtered_cells)

    # ------------------------------------------------------------- #
    # Steps 7-9: RNA arm — opt-in via --RNA                          #
    # ------------------------------------------------------------- #
    if not args.RNA:
        print("[INFO] RNA analysis not requested (pass --RNA to enable).")
    else:
        missing_rna = [sid for sid, path in pcgr_files.items()
                       if not tsv_has_rna_columns(path)]
        if missing_rna:
            print(f"[INFO] --RNA requested but RDP/RVAF columns are missing for "
                  f"{', '.join(missing_rna)}; skipping RNA analysis.")
        else:
            analyse_rna(pcgr_files, filtered, output_dir,
                        args.alias, args.VAF_th, args.RDP_th)

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
