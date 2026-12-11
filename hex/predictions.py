
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr
import re

# Load predictions and ground truth
df = pd.read_csv("patch_predictions.csv")

# Create output directory
output_dir = Path("marker_visualizations")
output_dir.mkdir(exist_ok=True)

results = []

# Find all ground-truth biomarker columns
label_columns = [
    col for col in df.columns if col.endswith("_label")
]

for label_col in label_columns:

    biomarker = label_col.replace("_label", "")
    pred_col = f"{biomarker}_pred"

    actual = df[label_col].astype(float)
    predicted = df[pred_col].astype(float)

    # Remove missing values
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) < 2:
        continue

    # Calculate Pearson correlation
    if actual.nunique() > 1 and predicted.nunique() > 1:
        r, p = pearsonr(actual, predicted)
    else:
        r, p = np.nan, np.nan

    results.append({
        "Biomarker": biomarker,
        "Pearson_R": r,
        "P_value": p
    })

    # Create scatterplot
    plt.figure(figsize=(6, 5))

    plt.scatter(actual, predicted, s=65)

    # Annotate individual patches
    for x, y, idx in zip(
        actual, predicted, df.loc[valid].index
    ):
        plt.annotate(str(idx), (x, y))

    plt.xlabel("Actual CODEX Expression")
    plt.ylabel("HEX Predicted Expression")
    plt.title(f"{biomarker}\nPearson r = {r:.4f}")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save individual plot
    safe_name = re.sub(r'[^\w-]', '_', biomarker)

    plt.savefig(
        output_dir / f"{safe_name}.png",
        dpi=200
    )

    plt.close()

# Save correlation summary
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "Pearson_R",
    ascending=False
)

results_df.to_csv(
    output_dir / "correlation_summary.csv",
    index=False
)

# Create combined correlation plot
plt.figure(figsize=(10, 12))

plt.barh(
    results_df["Biomarker"],
    results_df["Pearson_R"]
)

plt.axvline(0, linestyle="--")
plt.xlabel("Pearson Correlation")
plt.title("HEX vs CODEX: 40 Biomarker Correlations")
plt.tight_layout()

plt.savefig(
    output_dir / "all_biomarker_correlations.png",
    dpi=200
)

plt.close()

print("Visualizations saved to:", output_dir)
python visualize_predictions.py