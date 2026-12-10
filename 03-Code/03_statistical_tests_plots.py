"""
03_statistical_tests_plots.py
Tahap 2 (Lanjutan): Uji Signifikansi McNemar + Koreksi Holm-Bonferroni & Visualisasi 300 DPI
- Menghitung Uji McNemar untuk 8 perbandingan berpasangan (Model vs Baseline, Skenario A vs B, GB vs MLP)
- Menerapkan koreksi multiple testing Holm-Bonferroni pada alpha = 0.05
- Menyimpan mcnemar_results.csv
- Membuat grafik 300 DPI:
    * fig2_roc_curves.png
    * fig3_feature_importance.png
    * fig4_confusion_matrices.png
    * fig0_research_workflow.png (diagram alur metodologi untuk Proposal & Paper IEEE)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "04-Results"


def run_mcnemar_tests(preds):
    y_true = preds["y_test"]

    model_preds = {
        "Baseline (Dummy)": preds["pred_Baseline_Dummy"],
        "GB-A (Tanpa SMOTE)": preds["pred_GB_A_Tanpa_SMOTE"],
        "MLP-A (Tanpa SMOTE)": preds["pred_MLP_A_Tanpa_SMOTE"],
        "GB-B (Dengan SMOTE)": preds["pred_GB_B_Dengan_SMOTE"],
        "MLP-B (Dengan SMOTE)": preds["pred_MLP_B_Dengan_SMOTE"],
    }

    comparisons = [
        ("GB-A (Tanpa SMOTE)", "Baseline (Dummy)", "Model vs Baseline"),
        ("MLP-A (Tanpa SMOTE)", "Baseline (Dummy)", "Model vs Baseline"),
        ("GB-B (Dengan SMOTE)", "Baseline (Dummy)", "Model vs Baseline"),
        ("MLP-B (Dengan SMOTE)", "Baseline (Dummy)", "Model vs Baseline"),
        ("GB-B (Dengan SMOTE)", "GB-A (Tanpa SMOTE)", "Efek SMOTE (GB)"),
        ("MLP-B (Dengan SMOTE)", "MLP-A (Tanpa SMOTE)", "Efek SMOTE (MLP)"),
        ("GB-A (Tanpa SMOTE)", "MLP-A (Tanpa SMOTE)", "GB vs MLP (Skenario A)"),
        ("GB-B (Dengan SMOTE)", "MLP-B (Dengan SMOTE)", "GB vs MLP (Skenario B)"),
    ]

    rows = []
    for m1, m2, cat in comparisons:
        c1 = (model_preds[m1] == y_true)
        c2 = (model_preds[m2] == y_true)

        n11 = int(np.sum(c1 & c2))      # Both correct
        n10 = int(np.sum(c1 & (~c2)))   # M1 correct, M2 wrong
        n01 = int(np.sum((~c1) & c2))   # M1 wrong, M2 correct
        n00 = int(np.sum((~c1) & (~c2))) # Both wrong

        table = np.array([[n11, n10], [n01, n00]])
        discordant = n10 + n01
        use_exact = discordant < 25

        res = mcnemar(table, exact=use_exact, correction=not use_exact)
        rows.append(
            {
                "Perbandingan": f"{m1} vs {m2}",
                "Kategori": cat,
                "Model_1": m1,
                "Model_2": m2,
                "n11_Both_Correct": n11,
                "n10_M1_Only": n10,
                "n01_M2_Only": n01,
                "n00_Both_Wrong": n00,
                "Method": "Exact" if use_exact else "Chi2_Continuity",
                "Statistic": float(res.statistic),
                "p_value_raw": float(res.pvalue),
            }
        )

    df_mc = pd.DataFrame(rows)
    reject, p_holm, _, _ = multipletests(df_mc["p_value_raw"].values, alpha=0.05, method="holm")
    df_mc["p_value_holm"] = p_holm
    df_mc["Signifikan_0.05"] = np.where(reject, "Ya", "Tidak")

    out_csv = RESULTS_DIR / "mcnemar_results.csv"
    df_mc.to_csv(out_csv, index=False)
    print(f"Saved McNemar results: {out_csv}")
    print(
        df_mc[
            ["Perbandingan", "n10_M1_Only", "n01_M2_Only", "Statistic", "p_value_raw", "p_value_holm", "Signifikan_0.05"]
        ].to_string(index=False)
    )
    return df_mc


def plot_roc_curves(preds):
    y_true = preds["y_test"]
    entries = [
        ("GB-A (Tanpa SMOTE)", preds["prob_GB_A_Tanpa_SMOTE"], "#1F77B4", "-", 2.3),
        ("GB-B (Dengan SMOTE)", preds["prob_GB_B_Dengan_SMOTE"], "#0B5345", "--", 2.3),
        ("MLP-A (Tanpa SMOTE)", preds["prob_MLP_A_Tanpa_SMOTE"], "#D35400", "-", 2.1),
        ("MLP-B (Dengan SMOTE)", preds["prob_MLP_B_Dengan_SMOTE"], "#8E44AD", "-.", 2.1),
        ("Baseline (Dummy)", preds["prob_Baseline_Dummy"], "#7F8C8D", ":", 1.8),
    ]

    sns.set_theme(style="whitegrid", font_scale=1.08)
    fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=300)

    for label, probs, color, ls, lw in entries:
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], color="#BDC3C7", linestyle="--", linewidth=1.2, label="Acak / Random (AUC = 0.5000)")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Spesifisitas)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivitas)", fontweight="bold")
    ax.set_title("Perbandingan Kurva ROC pada Test Set (n = 15.000)", fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    plt.tight_layout()
    out_path = RESULTS_DIR / "fig2_roc_curves.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 2: {out_path}")


def plot_feature_importance():
    fi = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    best_model = fi["Best_Model"].iloc[0]

    label_map = {
        "ph": "pH (Derajat Keasaman)",
        "hardness": "Hardness (Kesadahan)",
        "tds": "TDS (Total Dissolved Solids)",
        "chlorine": "Chlorine (Klorin)",
        "sulfate": "Sulfate (Sulfat)",
        "conductivity": "Conductivity (Konduktivitas)",
        "organic_carbon": "Organic Carbon (TOC)",
        "trihalomethanes": "Trihalomethanes (THM)",
        "turbidity": "Turbidity (Kekeruhan)",
    }
    fi["Label"] = fi["Feature"].map(label_map).fillna(fi["Feature"])
    fi_sorted = fi.sort_values("Importance_F1_Mean", ascending=True)

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)

    colors = sns.color_palette("viridis", len(fi_sorted))
    bars = ax.barh(
        fi_sorted["Label"],
        fi_sorted["Importance_F1_Mean"],
        xerr=fi_sorted["Importance_F1_Std"],
        color=colors,
        edgecolor="black",
        linewidth=0.7,
        capsize=3.5,
    )

    max_val = (fi_sorted["Importance_F1_Mean"] + fi_sorted["Importance_F1_Std"]).max()
    ax.set_xlim(0, max_val * 1.18)
    for bar, mean_v, std_v in zip(bars, fi_sorted["Importance_F1_Mean"], fi_sorted["Importance_F1_Std"]):
        ax.text(
            mean_v + std_v + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_v:.4f} ± {std_v:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Penurunan F1-Score akibat Permutasi Fitur (Mean ± Std, 15 Ulangan)", fontweight="bold")
    ax.set_ylabel("Parameter Fisik-Kimia Air", fontweight="bold")
    ax.set_title(f"Permutation Feature Importance — Model Terbaik: {best_model}", fontweight="bold", pad=12)
    plt.tight_layout()
    out_path = RESULTS_DIR / "fig3_feature_importance.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 3: {out_path}")


def plot_confusion_matrices(preds):
    y_true = preds["y_test"]
    models = [
        ("GB-A (Tanpa SMOTE)", preds["pred_GB_A_Tanpa_SMOTE"], "Blues"),
        ("MLP-A (Tanpa SMOTE)", preds["pred_MLP_A_Tanpa_SMOTE"], "Oranges"),
        ("GB-B (Dengan SMOTE)", preds["pred_GB_B_Dengan_SMOTE"], "Greens"),
        ("MLP-B (Dengan SMOTE)", preds["pred_MLP_B_Dengan_SMOTE"], "Purples"),
    ]

    sns.set_theme(style="white", font_scale=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), dpi=300)
    class_names = ["Tidak Layak (0)", "Layak Minum (1)"]

    for ax, (title, y_pred, cmap) in zip(axes.ravel(), models):
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=cmap,
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Prediksi Model", fontweight="bold")
        ax.set_ylabel("Label Aktual", fontweight="bold")

    fig.suptitle("Matriks Kebingungan (Confusion Matrices) pada Test Set (n = 15.000)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = RESULTS_DIR / "fig4_confusion_matrices.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 4: {out_path}")


def plot_research_workflow():
    """Generate clean methodology diagram matching the academic style of the proposal & IEEE paper."""
    fig, ax = plt.subplots(figsize=(8.6, 8.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec="#2C3E50", fontsize=9.2, bold=False):
        box = mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#1B2631",
            linespacing=1.3,
        )

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#34495E", lw=1.4, mutation_scale=13),
        )

    # Nodes
    draw_box(5.0, 9.2, 6.4, 0.85, "Dataset Kualitas Air Minum (Kaggle Watera.csv)\n100.000 observasi, 9 parameter fisik-kimia, target biner (92,38% vs 7,62%)", "#D6EAF8", bold=True)
    draw_box(5.0, 7.85, 6.4, 0.78, "Audit Data & Stratified Split (random_state = 42)\nTrain 70% (70.000) | Validasi 15% (15.000) | Uji 15% (15.000)", "#D6EAF8")
    draw_box(5.0, 6.5, 6.4, 0.82, "Pra-pemrosesan Anti-Data Leakage (Fit HANYA pada Train Set)\nSimpleImputer(strategy='median') + StandardScaler()", "#FCF3CF")

    # 2x2 Scenarios
    draw_box(2.55, 4.95, 4.1, 0.92, "Skenario A (Tanpa SMOTE)\nTrain Asli: 70.000 baris\n(64.669 Tidak Layak | 5.331 Layak)", "#FDEBD0")
    draw_box(7.45, 4.95, 4.1, 0.92, "Skenario B (Dengan SMOTE)\nTrain Oversampled: 129.338 baris\n(64.669 Tidak Layak | 64.669 Layak)", "#FDEBD0")

    # Training
    draw_box(5.0, 3.45, 6.8, 0.85, "Pelatihan Model (Desain 2×2 + Baseline)\nHistGradientBoostingClassifier & MLPClassifier (2 Hidden Layer, ReLU, Adam)\n+ Baseline DummyClassifier (most_frequent)", "#D5F5E3")

    # Evaluation
    draw_box(5.0, 2.05, 6.8, 0.78, "Evaluasi pada Test Set Asli (n = 15.000, Tanpa SMOTE)\nAccuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix", "#D5F5E3")

    # Statistical & XAI
    draw_box(2.2, 0.7, 3.4, 0.75, "Uji Signifikansi McNemar\n(8 Uji + Koreksi Holm-Bonferroni)", "#E8DAEF")
    draw_box(7.8, 0.7, 3.4, 0.75, "Permutation Feature Importance\n(Korelasi Standar Kimia Air WHO)", "#E8DAEF")

    # Arrows
    draw_arrow(5.0, 8.65, 5.0, 8.37)
    draw_arrow(5.0, 7.33, 5.0, 7.04)
    draw_arrow(3.8, 5.96, 2.55, 5.54)
    draw_arrow(6.2, 5.96, 7.45, 5.54)
    draw_arrow(2.55, 4.36, 3.8, 4.00)
    draw_arrow(7.45, 4.36, 6.2, 4.00)
    draw_arrow(5.0, 2.90, 5.0, 2.57)
    draw_arrow(3.8, 1.53, 2.2, 1.20)
    draw_arrow(6.2, 1.53, 7.8, 1.20)

    plt.tight_layout()
    out_path = RESULTS_DIR / "fig0_research_workflow.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 0 (Workflow): {out_path}")


def main():
    print("=" * 70)
    print("03_statistical_tests_plots.py - Uji McNemar & Visualisasi 300 DPI")
    print("=" * 70)
    preds = np.load(RESULTS_DIR / "test_predictions.npz")
    run_mcnemar_tests(preds)
    plot_roc_curves(preds)
    plot_feature_importance()
    plot_confusion_matrices(preds)
    plot_research_workflow()
    print("All statistical tests and 300 DPI figures completed successfully!")


if __name__ == "__main__":
    main()
