# CR_variants

Detect cross-sample contamination in sequencing runs by cross-referencing rare germline-database (GL_DB) variants between samples.

## Why germline variants

Germline variants are good fingerprints to detect contamination events: each individual carries a large set of rare germline variants, and a variant that is rare in one sample but has a higher VAF in another one is direct evidence that material moved between them.

The allele frequency carries the quantitative signal. A contaminating genome usually enters at a low fraction, so its variants appear at low VAF in the contaminated sample and at their normal heterozygous or homozygous frequency in the donor sample. The direction and approximate magnitude of the mixture can therefore be read from the VAF pattern.

## What the tool does

Given a TSOPPI run folder containing per-sample PCGR output:

1. Reads the *GL_DB* variants reported for each sample and its `AF_TUMOR` (VAF).
2. Builds, per sample, a **reference set** of rare GL_DB variants (`AF_TUMOR` ≤ `--VAF_th`) — the candidate contamination signals.
3. Builds, per sample, a **query set** of all GL_DB variants regardless of VAF — the material to search.
4. Looks up every sample's reference set in every other sample's query set and records the VAF at which each variant was found.
5. Summarises the results as a per-sample-pair count matrix, a long-format lookup table, and two PDF figures.

No filtering is applied on the query side, so a variant that is rare in one sample but common in another is still reported — that asymmetry is what makes the contamination signal visible rather than being filtered away.

This asymmetric design is intentional: you are asking "where else do my rare variants appear?" not "where do two samples share the same rare variant?"

The intersection matrix counts how many reference-set variants from each sample appear in each other sample's complete GL_DB data.


## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd CR_variants
uv sync
```

Dependencies: `polars`, `matplotlib`, `numpy`, `scipy`

## Container (for offline / HPC environments)

A self-contained Apptainer image embeds all dependencies and requires no installation at runtime.

```bash
# Build (requires internet; do this outside TSD)
apptainer build cr_variants.sif container/cr_variants.def

# Run
apptainer run                    \
    -B /path/to/tsoppi_run:/data \
    cr_variants.sif              \
    --TSOPPI_folder /data        \
    --output_dir /tmp/output
```

Transfer the resulting `cr_variants.sif` (~200 MB) to offline systems via your institution's import portal.

## Usage

```bash
uv run cross_reference_GL_DB.py \
    --TSOPPI_folder data/TSO500_postprocessing/251211_NB552811_0117_AHTJM2BGYX \
    --alias "Cohort_001" \
    --VAF_th 0.02 \
    --output_dir ./results \
    --tmp
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--TSOPPI_folder` | required | TSOPPI run folder with per-sample subdirectories. Directories ending in `_metrics_plots` are skipped. |
| `--alias` | `CR_GL_DB` | Label used in plot titles. |
| `--VAF_th` | `0.02` | AF_TUMOR threshold for the reference set. Variants above this value are not used as candidate signals, but are still retrieved as query data from other samples. |
| `--output_dir` | (TSOPPI_folder) | Output directory, created if absent. |
| `--tmp` | off | Also write per-sample filtered variant tables. |

## Output files

All written to `--output_dir`.

| File | Description |
|------|-------------|
| `{alias}_GL_DB_cross_reference_table.tsv` | Long-format table: each row is a (ref_sample, query_sample, variant) match with VAF from the query sample |
| `{alias}_GL_DB_intersection_matrix.tsv` | N×N count matrix: row = reference sample, column = query sample, value = number of ref-filtered variants found in query |
| `{alias}_GL_DB_intersection_heatmap.pdf` | Per-sample reference-set size barplot + asymmetric intersection heatmap — see [Plots](#plots) |
| `{alias}_GL_DB_variant_sample_heatmap.pdf` | Per-sample VAF heatmap of overlap variants, clustered by Ward linkage — see [Plots](#plots) |
| `{sample}_GL_DB_filtered_variants.tsv` | Per-sample filtered tables (`--tmp` only) |

## Plots

Two PDF figures are produced. Both describe the same underlying data — reference-set variants looked up in every other sample — at different levels of detail: the first summarises counts per sample pair, the second shows the actual VAF of each shared variant.

### `{alias}_GL_DB_intersection_heatmap.pdf` — cross-reference heatmap

A two-panel figure sharing the sample axis.

**Top panel — reference-set size per sample.** Bar height is the number of GL_DB variants in that sample with AF_TUMOR ≤ `--VAF_th`, i.e. the number of candidate contamination signals the sample contributes. These counts are the row totals of the matrix below.

**Bottom panel — asymmetric intersection matrix.**

| Element | Meaning |
|---------|---------|
| Rows | Reference sample (the sample supplying the rare variants) |
| Columns | Query sample (the sample being searched) |
| Cell `[i, j]` | Number of sample i's reference-set variants also found, at any VAF, in sample j's complete GL_DB data |
| Diagonal (grey) | Self-count; excluded from the colour encoding |

Reading notes:

- The matrix is **not symmetric**. `[A, B]` counts A's rare variants found in B; `[B, A]` counts B's rare variants found in A. In a true contamination pair both are usually non-zero, but the magnitudes can differ with tumour purity and sequencing depth.
- No VAF filter is applied on the query side, so *any* non-zero off-diagonal cell means the variant was detected in that sample at some frequency.
- The colour scale saturates at 50 counts to keep small values visually distinct; the printed count is always exact, so read the number when the colour is at maximum.

### `{alias}_GL_DB_variant_sample_heatmap.pdf` — variant × sample VAF heatmap

A  heatmap of individual variants, showing the VAF of shared variants across samples.

| Element | Meaning |
|---------|---------|
| Rows | Samples |
| Columns | Overlap variants |
| Cell `[i, j]` | AF_TUMOR of variant j in sample i |
| Cell text | VAF to two decimals; trailing `*` marks a cell that passed `--VAF_th` |

Reading notes:

- Only **overlap variants** are shown: variants that passed `--VAF_th` in at least one sample *and* were detected in at least one other sample. Variants confined to a single sample are omitted because they carry no cross-sample signal.
- Both axes are clustered, so blocks of similar colour indicate variants and samples that share a VAF profile. Samples with a contamination relationship tend to cluster together.
- The signature of contamination is a variant with high VAF in one sample (the donor) and clearly lower VAF in another (the contaminated sample).
- White cells are true absences, not missing values.



## Example workflow

```bash
# Run analysis
uv run cross_reference_GL_DB.py \
    --TSOPPI_folder data/TSO500_postprocessing/251211_NB552811_0117_AHTJM2BGYX \
    --alias "Batch_20240101" \
    --output_dir results/
```


