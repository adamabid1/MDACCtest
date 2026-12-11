
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import pearsonr


# ============================================================
# 1. FILE LOCATIONS
# ============================================================

data_dir = Path("./sample_data")
ground_truth_dir = data_dir / "channel_registered"

# Your Nolan prediction CSV
nolan_csv_path = Path(
    r"C:\Users\abida\Documents\shang_lab\HEX\results\nolan48_predictions.csv"
)

output_dir = Path("./nolan_overlap_results")
output_dir.mkdir(exist_ok=True)


# ============================================================
# 2. STANDARD HEX 40-MARKER LIST
#    These names connect channel numbers to biomarkers.
# ============================================================

biomarker_names = {
    1: "DAPI",
    2: "CD8",
    3: "Pan-Cytokeratin",
    4: "CD3e",
    5: "CD163",
    6: "CD20",
    7: "CD4",
    8: "FAP",
    9: "CD138",
    10: "CD11c",
    11: "CD66b",
    12: "aSMA",
    13: "CD68",
    14: "Ki67",
    15: "CD31",
    16: "Collagen IV",
    17: "Granzyme B",
    18: "MMP9",
    19: "PD-1",
    20: "CD44",
    21: "PD-L1",
    22: "E-cadherin",
    23: "LAG3",
    24: "Mac2/Galectin-3",
    25: "FOXP3",
    26: "CD14",
    27: "EpCAM",
    28: "CD21",
    29: "CD45",
    30: "MPO",
    31: "TCF-1",
    32: "ICOS",
    33: "Bcl-2",
    34: "HLA-E",
    35: "CD45RO",
    36: "VISTA",
    37: "HIF1A",
    38: "CD39",
    39: "CD40",
    40: "HLA-DR"
}


# ============================================================
# 3. MATCHING NOLAN MARKER NAMES TO HEX MARKER NAMES
# ============================================================

# Keys = names in Nolan prediction CSV
# Values = names in the standard HEX 40-marker list

marker_mapping = {
    "DAPI": "DAPI",
    "CD8": "CD8",
    "PanCK": "Pan-Cytokeratin",
    "CD163": "CD163",
    "CD20": "CD20",
    "CD4": "CD4",
    "CD138": "CD138",
    "CD11c": "CD11c",
    "aSMA": "aSMA",
    "BCL2": "Bcl-2",
    "Collagen IV": "Collagen IV",
    "PD-1": "PD-1",
    "Granzyme B": "Granzyme B",
    "VISTA": "VISTA",
    "MMP9": "MMP9",
    "FOXP3": "FOXP3",
    "PD-L1": "PD-L1",
    "CD21": "CD21",
    "CD45": "CD45",
    "CD45RO": "CD45RO",
    "CD68": "CD68",
    "CD31": "CD31",
    "HLA-DR": "HLA-DR",
    "Ki67": "Ki67"
}


# ============================================================
# 4. LOAD NOLAN PREDICTIONS
# ============================================================

print("Loading Nolan predictions...")

nolan_df = pd.read_csv(nolan_csv_path)

print(f"Nolan prediction rows: {len(nolan_df)}")

# Check that all expected marker columns exist
available_markers = [
    marker for marker in marker_mapping
    if marker in nolan_df.columns
]

print(f"Overlapping markers found: {len(available_markers)}")

missing_markers = [
    marker for marker in marker_mapping
    if marker not in nolan_df.columns
]

if missing_markers:
    print("Missing Nolan marker columns:", missing_markers)


# ============================================================
# 5. EXTRACT SLIDE ID AND PATCH INDEX FROM IMAGE PATH
# ============================================================

def extract_patch_ids(image_path):
    """
    Example:
    hex/sample_data/he_patches/0/0_1.png

    Returns:
    slide_id = 0
    patch_index = 1
    """

    filename = str(image_path).replace("\\", "/").split("/")[-1]
    stem = Path(filename).stem

    if "_" not in stem:
        raise ValueError(
            f"Could not extract slide and patch index from {image_path}"
        )

    slide_id, patch_index = stem.rsplit("_", 1)

    return str(slide_id), str(patch_index)


nolan_df[["slide_id", "patch_index"]] = nolan_df["image"].apply(
    lambda x: pd.Series(extract_patch_ids(x))
)


# ============================================================
# 6. LOAD GROUND-TRUTH VALUES
# ============================================================

print("\nLoading ground-truth CSV files...")

ground_truth_files = list(ground_truth_dir.glob("*.csv"))

if not ground_truth_files:
    raise FileNotFoundError(
        f"No CSV files found in {ground_truth_dir}"
    )

ground_truth_list = []

for csv_file in ground_truth_files:

    gt = pd.read_csv(csv_file)

    required_columns = [
        "slide",
        "index"
    ] + [
        f"mean_intensity_channel{i}"
        for i in range(1, 41)
    ]

    missing_columns = [
        col for col in required_columns
        if col not in gt.columns
    ]

    if missing_columns:
        print(f"Skipping {csv_file.name}; missing columns: {missing_columns}")
        continue

    gt["slide_id"] = (
        gt["slide"].astype(str).str.replace(r"\.0$", "", regex=True)
    )

    gt["patch_index"] = (
        gt["index"].astype(str).str.replace(r"\.0$", "", regex=True)
    )

    ground_truth_list.append(gt)

if not ground_truth_list:
    raise ValueError("No usable ground-truth CSV files were found.")

ground_truth_df = pd.concat(
    ground_truth_list,
    ignore_index=True
)

print(f"Ground-truth patches loaded: {len(ground_truth_df)}")


# ============================================================
# 7. CONVERT GROUND-TRUTH CHANNELS INTO MARKER NAMES
# ============================================================

channel_to_marker = {
    f"mean_intensity_channel{channel}": marker
    for channel, marker in biomarker_names.items()
}

ground_truth_df = ground_truth_df.rename(
    columns=channel_to_marker
)

# Keep only markers that overlap with Nolan
ground_truth_columns = [
    marker_mapping[nolan_marker]
    for nolan_marker in available_markers
]

ground_truth_columns = list(dict.fromkeys(ground_truth_columns))

ground_truth_df = ground_truth_df[
    ["slide_id", "patch_index"] + ground_truth_columns
]


# ============================================================
# 8. MATCH NOLAN PREDICTIONS WITH GROUND TRUTH
# ============================================================

print("\nMatching Nolan predictions to ground truth...")

# Rename Nolan marker columns to the standard HEX names
# so both datasets use identical marker names.

nolan_for_merge = nolan_df[
    ["image", "slide_id", "patch_index"] + available_markers
].rename(columns=marker_mapping)

# Check for duplicate ground-truth patch identifiers
duplicate_gt = ground_truth_df.duplicated(
    subset=["slide_id", "patch_index"]
)

if duplicate_gt.any():
    raise ValueError(
        "Duplicate slide_id/patch_index combinations found in "
        "ground-truth CSVs. Check for duplicate patch records."
    )

merged_df = pd.merge(
    nolan_for_merge,
    ground_truth_df,
    on=["slide_id", "patch_index"],
    how="inner",
    suffixes=("_nolan", "_gt"),
    validate="one_to_one"
)

if merged_df.empty:
    raise ValueError(
        "No matching patches found. Check that Nolan image paths "
        "and ground-truth slide/index identifiers refer to the same patches."
    )

print(f"Matched patches: {len(merged_df)}")
print(f"Unmatched Nolan patches: {len(nolan_df) - len(merged_df)}")


# ============================================================
# 9. SAVE PATCH-LEVEL PREDICTIONS AND GROUND TRUTH
# ============================================================

patch_results = merged_df[
    ["image", "slide_id", "patch_index"]
].copy()

for nolan_marker in available_markers:

    hex_marker = marker_mapping[nolan_marker]

    patch_results[f"{hex_marker}_Nolan_pred"] = (
        merged_df[f"{hex_marker}_nolan"]
    )

    patch_results[f"{hex_marker}_ground_truth"] = (
        merged_df[f"{hex_marker}_gt"]
    )

patch_results.to_csv(
    output_dir / "nolan_overlap_predictions_vs_ground_truth.csv",
    index=False
)

print("\nSaved matched predictions and ground truth.")


# ============================================================
# 10. CALCULATE PEARSON CORRELATION FOR EACH SHARED MARKER
# ============================================================

print("\nCalculating Pearson correlations...")

results = []

for nolan_marker in available_markers:

    hex_marker = marker_mapping[nolan_marker]

    predictions = pd.to_numeric(
        merged_df[f"{hex_marker}_nolan"],
        errors="coerce"
    )

    labels = pd.to_numeric(
        merged_df[f"{hex_marker}_gt"],
        errors="coerce"
    )

    valid = predictions.notna() & labels.notna()

    predictions = predictions[valid].to_numpy(dtype=float)
    labels = labels[valid].to_numpy(dtype=float)

    n = len(predictions)

    if (
        n < 2
        or np.unique(predictions).size < 2
        or np.unique(labels).size < 2
    ):
        r = np.nan
        p_value = np.nan
    else:
        r, p_value = pearsonr(labels, predictions)

    results.append({
        "Nolan_Marker": nolan_marker,
        "HEX40_Marker": hex_marker,
        "Pearson_R": r,
        "P_Value": p_value,
        "N_Patches": n
    })

    print(
        f"{nolan_marker:20s} "
        f"Pearson R = {r:.4f}" if np.isfinite(r)
        else f"{nolan_marker:20s} Pearson R = undefined"
    )


# ============================================================
# 11. SAVE CORRELATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Pearson_R",
    ascending=False,
    na_position="last"
)

results_df.to_csv(
    output_dir / "nolan_overlap_pearson_r.csv",
    index=False
)

print("\nSaved Pearson correlation results.")


# ============================================================
# 12. CREATE CORRELATION BAR CHART
# ============================================================

plot_df = results_df.dropna(subset=["Pearson_R"]).sort_values(
    "Pearson_R"
)

plt.figure(figsize=(11, 10))

plt.barh(
    plot_df["Nolan_Marker"],
    plot_df["Pearson_R"]
)

plt.axvline(
    x=0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.xlim(-1.05, 1.05)

plt.xlabel("Pearson Correlation (r)")
plt.ylabel("Shared Biomarker")

plt.title(
    "Nolan 48 Checkpoint: Shared Marker Correlations\n"
    "Nolan Predictions vs. CODEX Ground Truth"
)

plt.tight_layout()

plt.savefig(
    output_dir / "nolan_overlap_correlations.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. SUMMARY
# ============================================================

valid_r = results_df["Pearson_R"].dropna()

print("\n================ SUMMARY ================")

print(f"Shared markers analyzed: {len(results_df)}")
print(f"Matched H&E patches: {len(merged_df)}")
print(f"Markers with valid correlations: {len(valid_r)}")

if len(valid_r) > 0:
    print(f"Average Pearson R: {valid_r.mean():.4f}")
    print(f"Median Pearson R: {valid_r.median():.4f}")
    print(f"Minimum Pearson R: {valid_r.min():.4f}")
    print(f"Maximum Pearson R: {valid_r.max():.4f}")

print("\nTop 5 markers:")
print(results_df.head().to_string(index=False))

print("\nBottom 5 markers:")
print(results_df.tail().to_string(index=False))

print(f"\nAll results saved in: {output_dir.resolve()}")
