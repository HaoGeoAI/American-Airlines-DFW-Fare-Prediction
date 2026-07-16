from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "eda"
MODEL_DIR = PROJECT_ROOT / "reports" / "aa_dfw" / "models"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

horizon = pd.read_csv(EDA_DIR / "fare_by_booking_horizon.csv")

figure, axis = plt.subplots(figsize=(10, 5.5))
axis.plot(
    horizon["DAYS_UNTIL_DEPARTURE"],
    horizon["median_fare"],
    color="#2563EB",
    linewidth=2.8,
    label="Median fare",
)
axis.plot(
    horizon["DAYS_UNTIL_DEPARTURE"],
    horizon["mean_fare"],
    color="#F97316",
    linewidth=2.8,
    label="Mean fare",
)
axis.set_title("AA/DFW Fare by Booking Horizon", fontsize=16, pad=14)
axis.set_xlabel("Days until departure")
axis.set_ylabel("Quoted total fare ($)")
axis.legend(frameon=False)
axis.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(
    OUTPUT_DIR / "fare-by-booking-horizon.png",
    dpi=160,
    bbox_inches="tight",
)
plt.close(figure)

tree_metrics = pd.read_csv(MODEL_DIR / "tree_validation_metrics.csv")
tree_metrics = tree_metrics.sort_values("mae", ascending=True)

figure, axis = plt.subplots(figsize=(9, 4.8))
bars = axis.barh(
    tree_metrics["model"],
    tree_metrics["mae"],
    color=["#2563EB", "#60A5FA", "#93C5FD"][: len(tree_metrics)],
)
axis.set_title("Tree Model Validation MAE", fontsize=16, pad=14)
axis.set_xlabel("Validation MAE ($), lower is better")
axis.set_ylabel("")
axis.bar_label(
    bars,
    labels=[f"${value:.2f}" for value in tree_metrics["mae"]],
    padding=5,
)
axis.set_xlim(0, tree_metrics["mae"].max() * 1.18)
axis.spines[["top", "right", "left"]].set_visible(False)
figure.tight_layout()
figure.savefig(
    OUTPUT_DIR / "tree-model-validation-mae.png",
    dpi=160,
    bbox_inches="tight",
)
plt.close(figure)

print(f"Saved README figures to {OUTPUT_DIR}.")
