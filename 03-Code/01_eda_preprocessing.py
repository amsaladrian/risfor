"""
01_eda_preprocessing.py
Tahap 1 & Pra-pemrosesan Awal:
- Audit kualitas data otomatis pada water_quality_raw.csv
- Validasi skema & penyimpanan water_quality_clean.csv (pra-imputasi untuk mencegah data leakage)
- Stratified Split 70% Train / 15% Validation / 15% Test (random_state=42)
- Visualisasi fig1_class_distribution.png (300 DPI)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "02-Dataset"
RESULTS_DIR = BASE_DIR / "04-Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RAW_PATH = DATA_DIR / "water_quality_raw.csv"
CLEAN_PATH = DATA_DIR / "water_quality_clean.csv"
SPLIT_PATH = RESULTS_DIR / "split_indices.npz"
AUDIT_PATH = DATA_DIR / "audit_summary.json"

FEATURE_COLS = [
    "ph",
    "hardness",
    "tds",
    "chlorine",
    "sulfate",
    "conductivity",
    "organic_carbon",
    "trihalomethanes",
    "turbidity",
]
TARGET_COL = "potability"


def main():
    print("=" * 70)
    print("01_eda_preprocessing.py - Audit Data & Stratified Split (70/15/15)")
    print("=" * 70)

    df = pd.read_csv(RAW_PATH)
    print(f"Loaded raw dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 1. Automated Data Quality Audit
    n_rows_raw, n_cols_raw = df.shape
    n_duplicates = int(df.duplicated().sum())
    missing_counts = df.isnull().sum().to_dict()
    missing_pct = (df.isnull().mean() * 100).round(4).to_dict()
    class_counts = df[TARGET_COL].value_counts().sort_index().to_dict()
    class_ratio = (df[TARGET_COL].value_counts(normalize=True).sort_index() * 100).round(4).to_dict()
    imbalance_ratio = round(class_counts[0] / class_counts[1], 4)

    # 2. Schema validation & cleaning (NO imputation/scaling here to prevent leakage!)
    df_clean = df.copy()
    for col in FEATURE_COLS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean[TARGET_COL] = pd.to_numeric(df_clean[TARGET_COL], errors="raise").astype(int)

    if n_duplicates > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    # Verify target is strictly binary {0, 1}
    assert set(df_clean[TARGET_COL].unique()) == {0, 1}, "Target must be binary {0, 1}"
    assert len(df_clean) >= 10000, "Dataset must have >= 10,000 rows!"

    df_clean.to_csv(CLEAN_PATH, index=False)
    print(f"Saved clean dataset (pre-imputation): {CLEAN_PATH} ({len(df_clean):,} rows)")

    # 3. Stratified Split: 70% Train, 15% Validation, 15% Test
    indices = np.arange(len(df_clean))
    y = df_clean[TARGET_COL].values

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y[temp_idx],
        random_state=RANDOM_STATE,
    )

    np.savez(SPLIT_PATH, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    print(
        f"Saved stratified split indices: Train={len(train_idx):,} (70%), "
        f"Val={len(val_idx):,} (15%), Test={len(test_idx):,} (15%)"
    )

    # Verify stratification & simulate Train-only SMOTE count for Figure 1
    split_stats = {}
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        vc = pd.Series(y[idx]).value_counts().sort_index()
        split_stats[name] = {
            "total": int(len(idx)),
            "class_0": int(vc.get(0, 0)),
            "class_1": int(vc.get(1, 0)),
            "potable_pct": round(float(vc.get(1, 0) / len(idx) * 100), 4),
        }

    # Check exact SMOTE train counts (fit strictly on train only)
    X_train_raw = df_clean.loc[train_idx, FEATURE_COLS].values
    y_train = y[train_idx]
    imp = SimpleImputer(strategy="median")
    X_train_imp = imp.fit_transform(X_train_raw)
    smote = SMOTE(random_state=RANDOM_STATE)
    _, y_train_smote = smote.fit_resample(X_train_imp, y_train)
    smote_counts = pd.Series(y_train_smote).value_counts().sort_index().to_dict()
    split_stats["train_smote"] = {
        "total": int(len(y_train_smote)),
        "class_0": int(smote_counts[0]),
        "class_1": int(smote_counts[1]),
        "potable_pct": round(float(smote_counts[1] / len(y_train_smote) * 100), 4),
    }

    audit = {
        "source": "Kaggle developerghost/water-potability (Watera.csv)",
        "n_rows": int(n_rows_raw),
        "n_features": len(FEATURE_COLS),
        "n_duplicates": n_duplicates,
        "total_missing_cells": int(df.isnull().sum().sum()),
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "missing_pct": missing_pct,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "class_ratio_pct": {str(k): float(v) for k, v in class_ratio.items()},
        "imbalance_ratio": imbalance_ratio,
        "splits": split_stats,
    }
    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"Saved audit summary: {AUDIT_PATH}")

    # 4. Plot fig1_class_distribution.png (300 DPI)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    palette = ["#C0392B", "#1F77B4"]  # Red for Non-Potable (0), Blue for Potable (1)
    labels = ["Tidak Layak Minum (0)", "Layak Minum (1)"]

    # Panel A: Full Dataset (N = 100,000)
    full_vals = [class_counts[0], class_counts[1]]
    bars1 = axes[0].bar(labels, full_vals, color=palette, width=0.55, edgecolor="black", linewidth=0.8)
    axes[0].set_title("(a) Distribusi Kelas Dataset Keseluruhan\n(N = 100.000; Rasio 12,13 : 1)", fontweight="bold", pad=12)
    axes[0].set_ylabel("Jumlah Observasi")
    axes[0].set_ylim(0, max(full_vals) * 1.18)
    for bar, val in zip(bars1, full_vals):
        pct = val / sum(full_vals) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(full_vals) * 0.025,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Panel B: Train Set Before vs After SMOTE
    x = np.arange(2)
    width = 0.34
    before_vals = [split_stats["train"]["class_0"], split_stats["train"]["class_1"]]
    after_vals = [split_stats["train_smote"]["class_0"], split_stats["train_smote"]["class_1"]]

    b_before = axes[1].bar(
        x - width / 2, before_vals, width, label="Skenario A: Train Asli (n = 70.000)",
        color="#5D6D7E", edgecolor="black", linewidth=0.8
    )
    b_after = axes[1].bar(
        x + width / 2, after_vals, width, label=f"Skenario B: Train + SMOTE (n = {sum(after_vals):,})",
        color="#2E86C1", edgecolor="black", linewidth=0.8
    )
    axes[1].set_title("(b) Efek SMOTE pada Data Latih (70% Train Set)\n(Validasi & Uji Tetap Asli Tanpa SMOTE)", fontweight="bold", pad=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Jumlah Observasi")
    axes[1].set_ylim(0, max(after_vals) * 1.24)
    axes[1].legend(loc="upper right", frameon=True, fontsize=9)

    for bars in (b_before, b_after):
        for bar in bars:
            val = int(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + max(after_vals) * 0.02,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    fig1_path = RESULTS_DIR / "fig1_class_distribution.png"
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 1: {fig1_path}")
    print("Audit Summary:")
    print(json.dumps(split_stats, indent=2))


if __name__ == "__main__":
    main()
