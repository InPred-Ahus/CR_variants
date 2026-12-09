# CR_variants

Detect cross-sample contamination in sequencing runs by cross-referencing rare germline-database (GL_DB) variants between samples.

## Why germline variants

Germline variants are good fingerprints to detect contamination events: each individual carries a large set of rare germline variants, and a variant that is rare in one sample but has a higher VAF in another one is direct evidence that material moved between them.

The allele frequency carries the quantitative signal. A contaminating genome usually enters at a low fraction, so its variants appear at low VAF in the contaminated sample and at their normal heterozygous or homozygous frequency in the donor sample. The direction and approximate magnitude of the mixture can therefore be read from the VAF pattern.

## What the tool does

Given a TSOPPI run folder containing per-sample PCGR output:

1. Reads the *GL_DB* variants reported for each sample and its `AF_TUMOR` (DNA VAF).
2. Builds, per sample, a **reference set** of rare GL_DB variants (`AF_TUMOR` ≤ `--VAF_th`) — the candidate contamination signals.
3. Builds, per sample, a **query set** of all GL_DB variants regardless of VAF — the material to search.
4. Looks up every sample's reference set in every other sample's query set and records the VAF at which each variant was found.
5. Summarises the results as a per-sample-pair count matrix, a long-format lookup table, and two PDF figures — repeated for RNA when those columns are available (see below).

No filtering is applied on the query side, so a variant that is rare in one sample but common in another is still reported — that asymmetry is what makes the contamination signal visible rather than being filtered away.

This asymmetric design is intentional: you are asking "where else do my rare variants appear?" not "where do two samples share the same rare variant?"

The intersection matrix counts how many reference-set variants from each sample appear in each other sample's complete GL_DB data.

### RNA check (optional)

Steps 1–5 describe the DNA analysis and never look at RNA. With `--RNA`, and provided the input files carry the `RDP` and `RVAF` columns, the same cross-reference is repeated on RNA data so you can check whether a DNA contamination signal is also visible at the transcript level:

6. Keeps, per sample, the **RNA-observable** variants: `RDP` ≥ `--RDP_th` **and** `RVAF` > 0. A region covered with `RVAF = 0` is dropped — the region has reads, but the variant itself has no signal, so a zero would be misleading.
7. Builds the **RNA reference set** as the sample's DNA-rare variants that are RNA-observable, and uses the same observable set as the query set.
8. Repeats the cross-reference and writes the same two tables and two figures with an `_RNA` suffix, using `RVAF` in place of `AF_TUMOR`.

A zero off-diagonal RNA cell means the variant was not observed in that sample's RNA. Without `--RNA`, the RNA arm is not run; with `--RNA` on files that lack the RNA columns, the step is skipped with a message.

### Anonymous sample IDs (optional)

With `--anonym`, every sample ID in the shared outputs — figure axes, table columns and per-sample file names — is replaced by a pseudonym (`ID01`, `ID02`, …), and the mapping is written to `{alias}_sample_id_key.tsv`.

- The pseudonyms are assigned in **shuffled** order, so they do not follow the alphabetical order of the real IDs. Someone holding the cohort list cannot rebuild the mapping from the outputs alone.
- `--seed INT` makes the shuffle reproducible: the same seed and sample set always give the same pseudonyms. Without `--seed`, a random seed is chosen and printed, so you can record it and repeat the run later.
- The key table is the only link back to the real IDs and is written into `--output_dir` for convenience. Move it out before sharing the results, and keep it out of git and any published archive.
- Console output and run logs may still contain real IDs (for example, discovery warnings), so share the output directory rather than the log.


## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd CR_variants
uv sync
```

Dependencies: `polars`, `matplotlib`, `numpy`, `scipy`

## Tests

```bash
uv run pytest tests/ -q
```

The suite covers the cross-reference core (reference and query sets, intersection matrix, overlap matrix, clustering), both TSV loaders (threshold boundaries, `NA` handling, RNA depth filter), file discovery, the RNA arm, ID anonymisation, and end-to-end CLI runs. All fixtures are generated in temporary directories, so no external test data is needed.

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
    --alias "Cohort_001"         \
    --RNA                        \
    --output_dir /tmp/output
```

Transfer the resulting `cr_variants.sif` (~200 MB) to offline systems via your institution's import portal.

## Usage

```bash
uv run cross_reference_GL_DB.py \
    --TSOPPI_folder data/TSO500_postprocessing/251211_NB552811_0117_AHTJM2BGYX \
    --alias "Cohort_001" \
    --VAF_th 0.02 \
    --RNA \
    --RDP_th 100 \
    --anonym \
    --seed 42 \
    --output_dir ./results \
    --tmp
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--TSOPPI_folder` | required | TSOPPI run folder with per-sample subdirectories. Directories ending in `_metrics_plots` are skipped. |
| `--alias` | `cross-ref_GL_DB` | Label used in plot titles and output file names. |
| `--VAF_th` | `0.02` | AF_TUMOR threshold for the reference set. Variants above this value are not used as candidate signals, but are still retrieved as query data from other samples. |
| `--RDP_th` | `100` | Minimum RNA read depth (`RDP`) for a variant to be assessed in the RNA analysis. Variants below it are dropped before any `RVAF` value is used. Only used with `--RNA`. |
| `--RNA` | off | Also run the RNA analysis on `RVAF`. Requires the `RDP` and `RVAF` columns; skipped with a message otherwise. |
| `--anonym` | off | Replace sample IDs with pseudonyms (`ID01`, `ID02`, …) in all outputs and write a `sample_id` ↔ `anonymised_id` key table. |
| `--seed` | (random) | Seed for the anonymisation shuffle. Only used with `--anonym`; makes the pseudonym assignment reproducible. |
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
| `{alias}_GL_DB_RNA_cross_reference_table.tsv` | RNA counterpart of the lookup table; the VAF column holds `RVAF` from the query sample |
| `{alias}_GL_DB_RNA_intersection_matrix.tsv` | RNA counterpart of the count matrix (DNA-rare variants with `RDP` ≥ `--RDP_th` and `RVAF` > 0) |
| `{alias}_GL_DB_RNA_intersection_heatmap.pdf` | RNA barplot + intersection heatmap, red colour scale — see [Plots](#plots) |
| `{alias}_GL_DB_RNA_variant_sample_heatmap.pdf` | RNA variant × sample heatmap in `RVAF`, red colour scale — see [Plots](#plots) |
| `{sample}_GL_DB_filtered_variants.tsv` | Per-sample filtered tables (`--tmp` only) |
| `{alias}_sample_id_key.tsv` | `sample_id` ↔ `anonymised_id` key (`--anonym` only). Keep private. |

The four `_RNA` files are only written with `--RNA`, and only when the input files contain the `RDP` and `RVAF` columns. With `--anonym`, `{sample}` in the per-sample file names is the pseudonym.

## Plots

Each analysis produces two PDF figures. Both describe the same underlying data at different levels of detail: the first summarises counts per sample pair, the second shows the actual VAF of each shared variant. DNA figures use a blue scale and RNA figures a red one; in both, 0 is pure white.

### `{alias}_GL_DB_intersection_heatmap.pdf` — cross-reference heatmap

A two-panel figure sharing the sample axis.

**Top panel — reference-set size per sample.** Bar height is the number of GL_DB variants in that sample with AF_TUMOR ≤ `--VAF_th`, i.e. the number of candidate contamination signals the sample contributes. These counts are the row totals of the matrix below.

**Bottom panel — asymmetric intersection matrix.**

| Element | Meaning |
|---------|---------|
| Rows | Reference sample (the sample supplying the rare variants) |
| Columns | Query sample (the sample being searched) |
| Cell `[i, j]` | Number of sample i's reference-set variants also found, at any VAF, in sample j's complete GL_DB data |
| Diagonal (grey) | Size of that sample's reference set, so it always equals the bar above; always shaded grey, including when the value is 0 |

Reading notes:

- The matrix is **not symmetric**. `[A, B]` counts A's rare variants found in B; `[B, A]` counts B's rare variants found in A. In a true contamination pair both are usually non-zero, but the magnitudes can differ with tumour purity and sequencing depth.
- No VAF filter is applied on the query side, so *any* non-zero off-diagonal cell means the variant was detected in that sample at some frequency.
- The colour scale saturates at 50 counts to keep small values visually distinct; the printed count is always exact, so read the number when the colour is at maximum.

### `{alias}_GL_DB_variant_sample_heatmap.pdf` — variant × sample VAF heatmap

A heatmap of individual variants, showing the VAF of shared variants across samples.

| Element | Meaning |
|---------|---------|
| Rows | Samples |
| Columns | Overlap variants |
| Cell `[i, j]` | AF_TUMOR of variant j in sample i |
| Cell text | VAF to two decimals; trailing `*` marks a cell that passed `--VAF_th` |

Reading notes:

- Only **overlap variants** are shown: variants that passed `--VAF_th` in at least one sample *and* were detected in at least one other sample. Variants confined to a single sample are omitted because they carry no cross-sample signal.
- The number of starred cells in a row is therefore at most that row's diagonal value in the intersection matrix: a sample's private rare variants count on the diagonal but never reach this figure.
- Both axes are clustered, so blocks of similar colour indicate variants and samples that share a VAF profile. Samples with a contamination relationship tend to cluster together.
- The signature of contamination is a variant with high VAF in one sample (the donor) and clearly lower VAF in another (the contaminated sample).
- White cells are true absences, not missing values.

### `{alias}_GL_DB_RNA_intersection_heatmap.pdf` — RNA cross-reference heatmap

Same layout as the DNA figure, drawn with the red scale.

- **Top bar**: number of DNA-rare variants in that sample that are RNA-observable (`RDP` ≥ `--RDP_th` and `RVAF` > 0) — the DNA candidate signals that carry an RNA measurement.
- **Diagonal**: that same reference-set size, so bar and diagonal always agree. It is not a count of variants detected in the sample's own RNA.
- **Off-diagonal `[i, j]`**: how many of sample i's DNA-rare, RNA-observable variants were also observed in sample j's RNA.
- Variants covered in RNA but showing `RVAF = 0` are discarded before the analysis: the region has reads, the variant does not, so there is nothing to report.

### `{alias}_GL_DB_RNA_variant_sample_heatmap.pdf` — RNA variant × sample heatmap

Same layout as the DNA variant heatmap, but every cell holds `RVAF`, not `AF_TUMOR`.

| Element | Meaning |
|---------|---------|
| Rows | Samples |
| Columns | RNA overlap variants |
| Cell `[i, j]` | `RVAF` of variant j in sample i, after the `RDP` ≥ `--RDP_th` filter |
| Cell text | RNA VAF to two decimals; trailing `*` marks a cell that is DNA-rare and RNA-observable in that sample |

Reading notes:

- Variants with `RDP` below `--RDP_th`, or with `RVAF = 0`, are discarded before any value is used: a low-depth call or a covered-but-negative region never appears as a cell.
- A `0.00` cell therefore means the variant was not observed in that sample's RNA.
- The RNA expectation for a DNA contamination signal is a low-but-present `RVAF` in the contaminated sample and a substantially higher `RVAF` in the donor, mirroring the DNA pattern.
- If the RNA evidence disagrees with DNA, treat the DNA signal with caution: the variant may not be expressed, or the RNA may come from a different tissue state.


## Contributors

- [Jaime A Castro-Mondragon](https://jaimicore.github.io/) (jamondra@uio.no)