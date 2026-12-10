"""
02_train_evaluate.py
Tahap 2: Pipeline Pelatihan & Evaluasi Model (Anti-Data Leakage)
- Memuat water_quality_clean.csv & split_indices.npz (70% Train / 15% Val / 15% Test)
- Fit SimpleImputer(strategy='median') & StandardScaler() HANYA pada Train Set
- Fit SMOTE(random_state=42) HANYA pada Train Set (Skenario B)
- Melatih Baseline (DummyClassifier) + Desain Eksperimen 2x2:
    * Skenario A (Tanpa SMOTE): HistGradientBoostingClassifier, MLPClassifier
    * Skenario B (Dengan SMOTE): HistGradientBoostingClassifier + SMOTE, MLPClassifier + SMOTE
- Evaluasi pada Validation & Test Set (Accuracy, Precision, Recall, F1-Score, ROC-AUC)
- Menghitung Permutation Feature Importance pada model terbaik
- Menyimpan hasil ke 04-Results/
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "02-Dataset"
RESULTS_DIR = BASE_DIR / "04-Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_PATH = DATA_DIR / "water_quality_clean.csv"
SPLIT_PATH = RESULTS_DIR / "split_indices.npz"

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


def evaluate_model(name, model, X, y):
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1_Score": f1_score(y, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, y_prob),
        "PR_AUC": average_precision_score(y, y_prob),
        "Balanced_Accuracy": balanced_accuracy_score(y, y_pred),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    return metrics, y_pred, y_prob


def main():
    print("=" * 70)
    print("02_train_evaluate.py - Training 2x2 Design + Baseline (Anti-Leakage)")
    print("=" * 70)

    df = pd.read_csv(CLEAN_PATH)
    splits = np.load(SPLIT_PATH)
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    X_train_raw = df.loc[train_idx, FEATURE_COLS].values
    y_train = df.loc[train_idx, TARGET_COL].values
    X_val_raw = df.loc[val_idx, FEATURE_COLS].values
    y_val = df.loc[val_idx, TARGET_COL].values
    X_test_raw = df.loc[test_idx, FEATURE_COLS].values
    y_test = df.loc[test_idx, TARGET_COL].values

    # 1. Anti-Leakage Preprocessing: Fit ONLY on Train Set
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)
    X_test_imp = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_imp)
    X_val_sc = scaler.transform(X_val_imp)
    X_test_sc = scaler.transform(X_test_imp)

    # 2. SMOTE ONLY on preprocessed Train Set (Scenario B)
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_sc, y_train)
    print(f"Train Set (Scenario A - Original): {X_train_sc.shape}, potable={y_train.sum():,}")
    print(f"Train Set (Scenario B - SMOTE)   : {X_train_sm.shape}, potable={y_train_sm.sum():,}")

    # 3. Define Models (2x2 + Baseline)
    gb_params = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )
    mlp_params = dict(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
    )

    experiments = [
        ("Baseline (Dummy)", DummyClassifier(strategy="most_frequent"), X_train_sc, y_train),
        ("GB-A (Tanpa SMOTE)", HistGradientBoostingClassifier(**gb_params), X_train_sc, y_train),
        ("MLP-A (Tanpa SMOTE)", MLPClassifier(**mlp_params), X_train_sc, y_train),
        ("GB-B (Dengan SMOTE)", HistGradientBoostingClassifier(**gb_params), X_train_sm, y_train_sm),
        ("MLP-B (Dengan SMOTE)", MLPClassifier(**mlp_params), X_train_sm, y_train_sm),
    ]

    val_results = []
    test_results = []
    trained_models = {}
    pred_store = {"y_test": y_test}
    train_meta = {}

    for name, model, X_tr, y_tr in experiments:
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        elapsed = time.perf_counter() - t0
        trained_models[name] = model

        val_m, _, _ = evaluate_model(name, model, X_val_sc, y_val)
        test_m, y_pred_te, y_prob_te = evaluate_model(name, model, X_test_sc, y_test)
        val_m["Train_Time_Sec"] = round(elapsed, 3)
        test_m["Train_Time_Sec"] = round(elapsed, 3)

        n_iter = getattr(model, "n_iter_", None)
        train_meta[name] = {
            "train_time_sec": round(elapsed, 3),
            "n_iter": int(n_iter) if n_iter is not None else None,
        }

        val_results.append(val_m)
        test_results.append(test_m)

        key_safe = (
            name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
        )
        pred_store[f"pred_{key_safe}"] = y_pred_te
        pred_store[f"prob_{key_safe}"] = y_prob_te

        print(
            f"[{name:21s}] Test Acc={test_m['Accuracy']:.4f} | "
            f"Prec={test_m['Precision']:.4f} | Rec={test_m['Recall']:.4f} | "
            f"F1={test_m['F1_Score']:.4f} | AUC={test_m['ROC_AUC']:.4f} | "
            f"Time={elapsed:.2f}s (iter={n_iter})"
        )

    df_val = pd.DataFrame(val_results)
    df_test = pd.DataFrame(test_results)

    val_csv = RESULTS_DIR / "val_metrics.csv"
    test_csv = RESULTS_DIR / "results_metrics.csv"
    df_val.to_csv(val_csv, index=False)
    df_test.to_csv(test_csv, index=False)
    np.savez(RESULTS_DIR / "test_predictions.npz", **pred_store)

    print(f"\nSaved Validation metrics: {val_csv}")
    print(f"Saved Test metrics      : {test_csv}")

    # 4. Identify Best Model (by Validation F1_Score among non-baseline models)
    df_val_ml = df_val[df_val["Model"] != "Baseline (Dummy)"]
    best_row = df_val_ml.loc[df_val_ml["F1_Score"].idxmax()]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]
    print(f"\nBest Model (selected via Validation F1-Score): {best_model_name}")

    # 5. Permutation Feature Importance on Test Set for Best Model
    print(f"Computing Permutation Feature Importance (n_repeats=15) for {best_model_name}...")
    perm_f1 = permutation_importance(
        best_model,
        X_test_sc,
        y_test,
        scoring="f1",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_auc = permutation_importance(
        best_model,
        X_test_sc,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    fi_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "Importance_F1_Mean": perm_f1.importances_mean,
            "Importance_F1_Std": perm_f1.importances_std,
            "Importance_AUC_Mean": perm_auc.importances_mean,
            "Importance_AUC_Std": perm_auc.importances_std,
            "Best_Model": best_model_name,
        }
    ).sort_values("Importance_F1_Mean", ascending=False).reset_index(drop=True)

    fi_csv = RESULTS_DIR / "feature_importance.csv"
    fi_df.to_csv(fi_csv, index=False)
    print(f"Saved Feature Importance: {fi_csv}")
    print(fi_df[["Feature", "Importance_F1_Mean", "Importance_F1_Std", "Importance_AUC_Mean"]].to_string(index=False))

    with open(RESULTS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "train_meta": train_meta,
                "imputer_medians": dict(zip(FEATURE_COLS, imputer.statistics_.round(4).tolist())),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
