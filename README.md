# GeneField

**Discover spatial regions, gene groups, and expression direction fields in spatial transcriptomics data.**

GeneField identifies groups of genes whose expression changes in a shared direction across a connected tissue region. Each result is a **region–gene group–direction field triplet (R, G, V)**:

- **R — region:** the spatial locations supporting a pattern.
- **G — gene group:** the genes sharing that pattern.
- **V — direction field:** the direction of increasing expression at each location in R.

GeneField reads **standard, spot-based 10x Visium** data directly from Space Ranger output. Visium HD output is not supported.

## How it works

1. **Split.** Spots are divided at random into a discovery half and a held-out half; neighboring spots are paired and one of each pair goes to each half, so both halves cover the whole section.
2. **Discover.** Using the discovery half only, GeneField partitions the tissue into initial spatial domains, fits a shared negative binomial spatial field in each domain to find gene groups, and grows a connected region for each group. This yields candidate triplets.
3. **Confirm.** Using the held-out half only, each candidate is tested for the direction and the amplitude of its group gradient, and each member gene is tested for its direction. A candidate is confirmed when the group test passes Benjamini–Hochberg (BH) correction across all candidates and more than half of its member genes pass BH correction within the candidate.

## Installation

GeneField is a single Python script with no installation step. Download `GeneField.py`, then create an environment and install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 threadpoolctl==3.6.0 h5py==3.15.1
```

Tested with **Python 3.12.12 on macOS (Apple Silicon)**. `h5py` is needed only for H5 input.

## Test the installation

### Test dataset

The repository includes a small simulated Visium dataset in [testdata](testdata) for checking that GeneField is installed correctly and runs. It is not a biological dataset.

```text
testdata/
├── outs/
│   ├── filtered_feature_bc_matrix.h5   # raw counts, 120 genes x 744 spots
│   └── tissue_positions.csv            # 768 array positions, 744 in tissue
├── expected_result.json.gz             # GeneField result for this dataset
├── run_test.py                         # runs GeneField and checks the result
└── make_testdata.py                    # how the dataset was simulated
```

The two files in `outs/` follow the Space Ranger formats described under [Input data](#input-data) and total 150 KB. The simulated section is a 24 × 32 block of spots on the Visium hexagonal array with 100 µm spacing (3.15 × 2.0 mm); 24 positions in one corner are marked off tissue. Counts are Poisson with gene-specific baseline levels, about 6 UMIs per gene per spot on average.

- **Gradient genes, `Grad01`–`Grad30`:** expression increases from left to right by 0.12 log units per 100 µm across the left 1.8 mm of the section and is constant further right.
- **Background genes, `Bkg001`–`Bkg090`:** no spatial pattern.

GeneField should therefore report a region in the left part of the section, a gene group made of `Grad` genes, and a direction field pointing right.

### Run the test

From the repository root, run:

```bash
python testdata/run_test.py
```

The script runs GeneField with default settings, writes `testdata/test_result.json.gz`, and checks that a confirmed triplet recovers the simulated gene group. A correct installation ends with:

```text
Spots: 744; genes: 120
Candidates: 11; confirmed triplets: 5
Largest confirmed group made only of planted genes: 30 of 30
Run time: 10.3 s
TEST PASSED
```

The candidate and triplet counts may differ slightly on other platforms or library versions; the final line is the check. The same dataset can be run from the command line with `python GeneField.py --input testdata/outs --output testdata/test_result.json.gz --overwrite`. [testdata/make_testdata.py](testdata/make_testdata.py) records how the dataset was generated.

### Expected result

The result of this run is provided as [testdata/expected_result.json.gz](testdata/expected_result.json.gz) for comparison with your own `testdata/test_result.json.gz`. It contains 11 candidates, of which 5 are confirmed. All confirmed triplets consist only of `Grad` genes cover the left part of the section that carries the simulated gradient, and have direction fields pointing right:

| Triplet `id` | Spots in R | Genes in G | Simulated gradient genes | Member genes passing BH | `q_group_BH` | `group_field_cosine` |
| --- | --- | --- | --- | --- | --- | --- |
| `5ed9a73374d46fd8` | 437 | 30 | 30 | 30 | 2.2e-12 | 0.951 |
| `23a08ac39784b648` | 422 | 14 | 14 | 14 | 2.2e-12 | 0.951 |
| `836493b96ea51519` | 415 | 14 | 14 | 14 | 2.2e-12 | 0.937 |
| `97105f2feaf6563f` | 402 | 11 | 11 | 11 | 2.2e-12 | 0.951 |
| `99b1062a5d855d71` | 350 | 6 | 6 | 6 | 2.2e-12 | 0.940 |

The first triplet recovers the complete simulated group; the other four are subsets of it over overlapping regions. The six unconfirmed candidates contain only background genes and fail the group test or the member-majority condition. The file can be read with the code under [Read and select confirmed triplets](#read-and-select-confirmed-triplets).

### Run time

Times were measured on an Apple M1 Max laptop (32 GB memory) with default settings and one thread (`threads=1`), including data loading and writing the result.

| Dataset | Spots | Genes | Run time | Peak memory |
| --- | --- | --- | --- | --- |
| Test dataset (`testdata/outs`) | 744 | 120 | about 10 s | 0.25 GB |
| Human liver cancer Visium section (GSE238264, HCC1R) | 3,006 | 36,601 | about 6 min | 10 GB |

Across seven Visium sections from GSE238264 (1,320–3,006 spots, 36,601 genes each), the analysis took about 1 to 8 minutes per section. Run time depends on the number of candidates found as well as on the number of spots and genes, so sections of similar size can differ.

## Input data

Use the `outs/` directory from one Space Ranger sample. It should contain a filtered feature-barcode matrix and its tissue positions:

```text
outs/
├── filtered_feature_bc_matrix.h5
├── filtered_feature_bc_matrix/       # alternative to the H5 file
│   ├── matrix.mtx.gz
│   ├── features.tsv.gz
│   └── barcodes.tsv.gz
└── spatial/
    └── tissue_positions.csv         # or tissue_positions_list.csv
```

GeneField prefers the H5 matrix when both matrix formats are present. The MEX files can be compressed (`.gz`) or uncompressed. It matches positions to matrix columns by barcode, retains spots with `in_tissue=1`, and keeps only **Gene Expression** features. The surviving spots and genes remain in their matrix order. No manual barcode sorting, expression normalization, or highly variable gene selection is needed. Both current positions files with a header and older headerless files are supported; see the [official Space Ranger spatial-output format](https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/spatial-outputs).

By default, each spot's total UMI count is calculated across all retained Gene Expression features. The analysis targets expression proportions relative to those totals. Group direction and amplitude tests use BH across the frozen candidate family; member direction tests use BH separately within each candidate, and more than half of its genes must pass. Both use `q_level=0.05` by default. A retained spot with zero total counts raises an error rather than being silently removed. If you supply a matrix containing only selected genes, the denominator is the total for that selected panel; prefer the full available Gene Expression matrix.

## Run GeneField

### Command line

```bash
python GeneField.py \
    --input /path/to/filtered_feature_bc_matrix.h5 \
    --positions /path/to/tissue_positions.csv \
    --output results/sample.json.gz
```

You can replace the H5 path with `/path/to/filtered_feature_bc_matrix/`, or pass the `outs/` directory itself and omit `--positions`. A legacy positions file with a `.txt` extension is also accepted when its contents use the six-column Space Ranger CSV format.

The output directory is created automatically. Use `.json` for uncompressed output, or `.json.gz` for compressed output. Existing files are protected; add `--overwrite` to replace one. Relative command-line paths use your working directory. Without `--output`, the result is written as `GeneField_result.json.gz` next to the input. Use `python GeneField.py --help` to view the available options.

<details>
<summary><strong>Optional: supply independent exposure measurements</strong></summary>

Ordinary Visium analysis does not require an exposure file. If you have valid independent exposure measurements, use `--exposure exposure.csv` (or `.tsv`). The file must have two columns headed `barcode` and `exposure`, with a positive, finite exposure value for every retained spot; values are aligned by barcode.

The model uses `log(exposure)` as its offset. Do not supply row sums of the same count matrix as independent exposure. Invalid supplied values raise an error; they do not trigger a fallback to UMI totals.

</details>

### Python API

Run the following from the script directory, or add that directory to your Python module search path:

```python
import GeneField as gf

counts, coords, exposure, input_info = gf.load_visium("/path/to/sample/")
trips, info = gf.run(
    counts, coords, total=exposure,
    params={"seed": 1729, "threads": 1},
)

confirmed = [trip for trip in trips if trip["significant"]]
print(f"Confirmed triplets: {len(confirmed)}")
```

`load_visium()` returns a SciPy CSR count matrix shaped `(n_spots, n_genes)`, coordinates shaped `(n_spots, 2)`, optional exposure (`None` when omitted), and the barcode/gene mappings in `input_info`. Use `positions_path=...` or `exposure_path=...` for explicit files. `run()` returns `(trips, info)` in memory; it does not save a file. Its records have the same field meanings as the JSON output, with NumPy arrays used for some array fields. Keep `input_info` alongside the results to recover barcodes and gene names.

### Other platforms: NPZ input

Data that are not in Space Ranger format can be supplied as a NumPy `.npz` file passed to `--input`:

| Array | Shape | Contents |
| --- | --- | --- |
| `counts` | `(n_spots, n_genes)` | Raw integer counts. |
| `coords` | `(n_spots, 2)` | Spot coordinates in µm. |
| `exposure` | `(n_spots,)`, optional | Positive external exposure; when present it is used as the offset instead of count totals. |
| `barcodes`, `gene_ids`, `gene_names` | optional | Labels copied into `metadata.input` of the result. |

The same arrays can be passed directly to `gf.run(counts, coords, total=None)`.

## Key parameters

The default settings can be used for an initial run. To change them, edit `PARAMETERS` near the top of `GeneField.py` for command-line runs, or supply a `params` dictionary to `gf.run()`. Algorithm parameters are not command-line flags.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `min_genes` | `5` | Minimum genes in a candidate group. |
| `min_region` | `40` | Minimum spatial locations in a candidate region. |
| `spacing` | `None` | Location spacing in µm; estimated from nearest-neighbor distances by default. |
| `minimum_log_gradient` | `0.0255` | Minimum average signed projection of the group log-rate gradient along V, per 100 µm. |
| `direction_cos_min` | `0.7` | Required whole-field directional agreement, expressed as a cosine. |
| `q_level` | `0.05` | Threshold for both group BH values and within-candidate member BH values. |
| `seed` | `1729` | Random seed for the discovery/held-out split. |
| `threads` | `1` | Numerical-library threads. |

For example, `params={"min_region": 60, "q_level": 0.05}` changes the minimum region size while retaining the default significance threshold. Every setting is listed with a short description in [GeneField.py](GeneField.py).

Settings marked as fixed in `PARAMETERS` define the confirmation rule and accept only their default value.

## Output

### File structure

A result file is a JSON object with three entries:

| Entry | JSON type | Contents |
| --- | --- | --- |
| `trips` | Array of objects | One object per retained candidate, containing its region, gene group, direction field, and confirmation results. |
| `info` | Object | Run summary, including `n_candidates`, `n_significant`, `seconds`, and the effective `params`. |
| `metadata` | Object | Algorithm version and normalization mode; for Visium, `metadata.input` also records the input mappings and coordinates. |

After `json.load()`, `result` is a Python dictionary, `result["trips"]` is a list, and `result["trips"][0]` is the first candidate dictionary when the list is nonempty. **Not every candidate is confirmed:** use `significant` to select the final results. The list contains all post-discovery candidates, including records that could not be prepared or confirmed, rather than every intermediate proposal generated during discovery.

For Visium input, `result["metadata"]["input"]` contains the information needed to interpret indices without reopening the count matrix:

| Field in `metadata.input` | Contents |
| --- | --- |
| `barcodes` | Spot barcodes in the analyzed row order. |
| `gene_ids`, `gene_names` | Gene Expression feature IDs and names in the analyzed column order. |
| `array_row`, `array_col` | Array indices for each analyzed spot, in barcode order. |
| `pixel_coords_fullres_xy` | Corresponding full-resolution image coordinates, ordered as `(x, y)` in pixels. |
| `coordinate_system`, `coordinate_formula`, `spot_spacing_um` | Description of the array coordinate system used for analysis. |
| `format`, `files` | Input format and source-file paths. |

### What does one trip look like?

The following excerpt comes from a simulated dataset with 2,400 locations and 800 genes, supplied as an NPZ file with external exposure. Its coordinates are simulated, not Visium array coordinates. The complete record contains **505 locations and 30 genes**. All 30 member BH values pass; the required strict majority is 16. Only the first three location rows and first five gene entries are shown here; numerical values are rounded, and other fields are omitted.

```json
{
  "id": "a13db70c5c9d5c4d",
  "R": [5, 6, 7],
  "G": [46, 69, 79, 87, 100],
  "coords_R": [
    [614.625277, -1.766966],
    [1206.220260, -375.953252],
    [2124.483593, -19.873976]
  ],
  "V": [
    [-0.999962, -0.008665],
    [0.988045, 0.154163],
    [0.932450, 0.361298]
  ],
  "significant": true,
  "n_members": 30,
  "required_members": 16,
  "p_member": [1e-12, 5.59392e-11, 1e-12, 5.14239e-10, 3.85638e-12],
  "q_member_BH": [2.43887e-12, 8.83250e-11, 2.43887e-12, 6.42799e-10, 7.23072e-12],
  "n_member_BH_significant": 30,
  "member_BH_majority_pass": true,
  "member_field_cosine": [0.883915, 0.891506, 0.888016, 0.887485, 0.887907],
  "p_direction": 1e-12,
  "p_magnitude": 1e-12,
  "p_test": 1e-12,
  "q_test": 1.484848e-12,
  "q_group_BH": 1.484848e-12,
  "q_test_scope": "group_only_NOT_strict_majority_triplet",
  "group_field_cosine": 0.890153,
  "group_field_rms": 0.127463,
  "rejection_stage": "confirmed_exploratory_member_BH_majority",
  "invalid_reason": null
}
```

### Region, genes, and directions

For a complete candidate, let `m = len(trip["R"])` and `k = len(trip["G"])`.

| Field | Type / shape | How to use it |
| --- | --- | --- |
| `id` | String | Candidate identifier for naming tables and exported files. |
| `R` | Integer array, length `m` | Row indices into the analyzed matrix; for Visium, index `metadata.input.barcodes`. |
| `G` | Integer array, length `k` | Gene column indices in the analyzed matrix; for Visium, index `metadata.input.gene_ids` and `gene_names`. |
| `coords_R` | Numeric array, `(m, 2)` | Coordinates of the region locations, in µm. |
| `V` | Numeric array, `(m, 2)` | Unit direction vector at each region location; for Visium, components follow the array x/y axes. |
| `n_members` | Integer | Number of genes in the group, equal to `k`. |
| `required_members` | Integer | Number of directionally consistent members required by the confirmation test. |

**Location correspondence:** `coords_R[i]` equals `coords[R[i]]`, and `V[i]` describes the direction at that location. For Visium, its barcode is `metadata.input.barcodes[R[i]]`. Thus `R[0] = 5` selects the **sixth analyzed spot**, after tissue filtering and barcode alignment.

**Gene correspondence:** `G[j]` identifies a gene column; `p_member[j]`, `q_member_BH[j]`, and `member_field_cosine[j]` describe that same gene. For Visium, its name is `metadata.input.gene_names[G[j]]`. Thus `G[0] = 46` selects the **47th retained Gene Expression feature**, not a gene named “46”. These indices may differ from positions in the original 10x feature table because non-Gene Expression features have been removed.

All indices are **zero-based**. In the full record, R, coords_R, and V have the same number of rows; G, p_member, q_member_BH, and member_field_cosine have the same number of entries. Regions and gene groups can overlap across different triplets. V encodes direction, not gradient magnitude.

### Confirmation results

| Field | Type | Meaning |
| --- | --- | --- |
| `significant` | Boolean | True when the candidate has a valid held-out fit, its group BH value passes, and a strict majority of its member BH values pass. |
| `q_test`, `q_group_BH` | Number | Group BH-adjusted value, compared with `q_level`; it does not summarize the member-majority condition. |
| `p_test`, `p_group` | Number | Group direction-and-amplitude P value: `max(p_direction, p_magnitude)`. |
| `p_direction` | Number | P value for group-level direction agreement. |
| `p_magnitude` | Number | P value for the mean signed gradient projection exceeding `minimum_log_gradient`. |
| `p_major` | Number | Bonferroni partial-conjunction reference value; not used for the decision. |
| `p_member` | Numeric array, length `k` | Individual member direction P values, in G order; these are not gene-wise adjusted values. |
| `q_member_BH` | Numeric array, length `k` | BH-adjusted member P values computed within this candidate over all its frozen genes. |
| `n_member_BH_significant` | Integer | Number of entries in `q_member_BH` at or below `q_level`. |
| `member_BH_majority_pass` | Boolean | Whether this count is at least `required_members = floor(k/2) + 1`. |
| `family_membership` | Boolean | Whether the candidate's model could be prepared on the discovery half; fixed before held-out fitting. |
| `q_test_scope` | String | Scope label making clear that `q_test` concerns the group test only. |
| `member_field_cosine` | Array, length `k` | Held-out directional agreement for each gene, in G order. |
| `group_field_cosine` | Number | Held-out group-field directional agreement with V. |
| `group_field_rms` | Number | Held-out group gradient RMS, in log rate per 100 µm. |
| `rejection_stage` | String | `"confirmed_exploratory_member_BH_majority"` for confirmed candidates; otherwise the main reason confirmation failed. |
| `invalid_reason` | String or `null` | Model-fitting error, if any. |

Some fitting-dependent fields may be absent or `null` when fitting fails. JSON `null` becomes Python `None`; it should not be treated as zero. Use `.get()` for optional fields. A held-out failure retains P=1 in the frozen group family; a failed member retains P=1 in its full member vector. Members are not removed before BH, and the group family is not filtered using held-out member results.

The final rule intersects a group BH decision with a count of member BH rejections. It is not a calibrated partial-conjunction test, and the final selected triplets do not inherit a demonstrated triplet-level FDR guarantee from these two BH steps. Use `significant` for selection rather than selecting on `q_test` alone.

Without external exposure, log-rate gradients in the output describe log expression proportions relative to the input count totals. The output structure and index mappings are the same in both input modes.

### Read and select confirmed triplets

```python
import gzip
import json
from pathlib import Path

path = Path("results/sample.json.gz")
opener = gzip.open if path.suffix == ".gz" else open
with opener(path, "rt", encoding="utf-8") as handle:
    result = json.load(handle)

trips = result["trips"]
confirmed = [trip for trip in trips if trip["significant"]]
print(f"Retained candidates: {len(trips)}")
print(f"Confirmed triplets: {len(confirmed)}")
```

An empty `confirmed` list is a valid result. For an unconfirmed candidate, inspect `rejection_stage` and `invalid_reason` before changing settings.

### Extract a region, its genes, and its direction field

For a **Visium result**, continue from the example above. All barcode and gene mappings are available in the result file:

```python
import csv
import numpy as np

input_info = result["metadata"]["input"]
if confirmed:
    trip = confirmed[0]
    R = np.asarray(trip["R"], dtype=int)
    G = np.asarray(trip["G"], dtype=int)
    region_coords = np.asarray(trip["coords_R"], dtype=float)  # (m, 2)
    directions = np.asarray(trip["V"], dtype=float)            # (m, 2)
    region_barcodes = np.asarray(input_info["barcodes"])[R]
    group_ids = np.asarray(input_info["gene_ids"])[G]
    group_names = np.asarray(input_info["gene_names"])[G]

    with open(f"{trip['id']}_field.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["location_index", "barcode", "x_um", "y_um", "vx", "vy"])
        for index, barcode, xy, v in zip(R, region_barcodes, region_coords, directions):
            writer.writerow([index, barcode, *xy, *v])

    with open(f"{trip['id']}_genes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_index", "gene_id", "gene_name", "p_member", "q_member_BH", "field_cosine"])
        for j, index in enumerate(G):
            writer.writerow([
                index, group_ids[j], group_names[j],
                trip["p_member"][j], trip["q_member_BH"][j], trip["member_field_cosine"][j],
            ])
```

This exports the first confirmed candidate as a field table with one row per spot and a gene table with one row per member. Use `x_um, y_um` and `vx, vy` together to plot in the array frame. The stored full-resolution image coordinates can support image overlays, but V must also be transformed to that image frame. Gene names may repeat; retain gene IDs when matching to external annotations.

### Export a summary table

The following writes one row per confirmed triplet; an empty result produces a table with headers only:

```python
import csv

with open("confirmed_triplets.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "id", "n_locations", "n_genes", "q_group_BH", "n_member_BH_significant", "required_members",
        "group_field_cosine", "group_field_rms",
    ])
    for trip in confirmed:
        writer.writerow([
            trip["id"], len(trip["R"]), len(trip["G"]), trip["q_group_BH"],
            trip["n_member_BH_significant"], trip["required_members"],
            trip.get("group_field_cosine"), trip.get("group_field_rms"),
        ])
```

