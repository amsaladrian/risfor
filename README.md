# Klasifikasi Kelayakan Kualitas Air Minum Menggunakan Perbandingan Gradient Boosting dan Multi-Layer Perceptron dengan Uji Signifikansi McNemar

**Drinking Water Potability Classification Using a Comparative Analysis of Gradient Boosting and Multi-Layer Perceptron with McNemar’s Significance Test**

- **Penulis:** Amsal Adrian Ginting (`NPM 23081010151`)
- **Mata Kuliah:** Riset Informatika
- **Institusi:** Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jawa Timur, Surabaya, Indonesia (2026)

---

## Ringkasan Penelitian
Penelitian ini membandingkan kinerja **Histogram-based Gradient Boosting** (`HistGradientBoostingClassifier`) dan **Multi-Layer Perceptron** (`MLPClassifier`, 2 *hidden layer*, ReLU, Adam) dalam rancangan eksperimen faktorial **2 × 2** (Skenario A tanpa SMOTE vs. Skenario B dengan SMOTE pada data latih) beserta *baseline* `DummyClassifier(strategy='most_frequent')`.

- **Dataset:** Kaggle `developerghost/water-potability` (`Watera.csv`) — **100.000 observasi**, 9 parameter fisik-kimia air (`ph`, `hardness`, `tds`, `chlorine`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, `turbidity`), 0 duplikat, 7.916 sel *missing values*, dan rasio ketimpangan kelas **12,13 : 1** (92,38% tidak layak minum; 7,62% layak minum).
- **Anti-*Data Leakage*:** *Stratified Split* 70% Train (`70.000`) / 15% Validation (`15.000`) / 15% Test (`15.000`) dengan `random_state=42`. Seluruh `SimpleImputer(strategy='median')`, `StandardScaler()`, dan `SMOTE` di-*fit* ketat hanya pada Train Set.

---

## Ringkasan Hasil Eksperimen Aktual (Test Set, $n = 15.000$)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Waktu Latih |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`DummyClassifier`) | 0,9239 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,002 s |
| **GB-A (Tanpa SMOTE)** | **0,9961** | **0,9601** | **0,9904** | **0,9750** | **0,9998** | **0,514 s** |
| MLP-A (Tanpa SMOTE) | 0,9871 | 0,8983 | 0,9361 | 0,9168 | 0,9977 | 42,710 s |
| GB-B (Dengan SMOTE) | 0,9946 | 0,9500 | 0,9807 | 0,9651 | 0,9996 | 2,528 s |
| MLP-B (Dengan SMOTE) | 0,9875 | 0,8866 | 0,9588 | 0,9213 | 0,9978 | 57,747 s |

### Temuan Utama
1. **Keunggulan Signifikan Gradient Boosting:** Uji McNemar berkoreksi *Holm–Bonferroni* ($\alpha = 0,05$) mengonfirmasi `HistGradientBoostingClassifier` unggul signifikan atas `MLPClassifier` pada Skenario A ($\chi^2 = 111,13;\ p_{\text{Holm}} = 2,22 \times 10^{-25}$) maupun Skenario B ($\chi^2 = 68,91;\ p_{\text{Holm}} = 3,10 \times 10^{-16}$), dengan waktu latih **23× hingga 83× lebih cepat**.
2. **Efek Interaksi Asimetris SMOTE:** Pada Gradient Boosting, SMOTE justru menurunkan performa secara signifikan ($\chi^2 = 9,49;\ p_{\text{Holm}} = 0,0041$). Sebaliknya pada MLP, SMOTE menaikkan *Recall* minoritas (+2,27%, dari 93,61% menjadi 95,88%) dan *F1-Score* (+0,0045) tanpa perubahan akurasi total yang signifikan ($p_{\text{Holm}} = 0,5915$).
3. **Parameter Fisik-Kimia Paling Dominan (*Permutation Feature Importance* pada GB-A):** `conductivity` ($\Delta\text{F1} = 0,3781$), `tds` ($\Delta\text{F1} = 0,3153$), dan `trihalomethanes` ($\Delta\text{F1} = 0,2759$), selaras dengan pedoman kualitas air minum WHO.

---

## Struktur Repositori

```text
risfor/
├── 01-Proposal/
│   ├── Proposal_Penelitian_Water_Potability.md
│   └── Proposal_Penelitian_Water_Potability.docx
├── 02-Dataset/
│   ├── water_quality_raw.csv
│   ├── water_quality_clean.csv
│   ├── audit_summary.json
│   └── README.md
├── 03-Code/
│   ├── 01_eda_preprocessing.py
│   ├── 02_train_evaluate.py
│   └── 03_statistical_tests_plots.py
├── 04-Results/
│   ├── results_metrics.csv
│   ├── val_metrics.csv
│   ├── mcnemar_results.csv
│   ├── feature_importance.csv
│   ├── fig0_research_workflow.png
│   ├── fig1_class_distribution.png
│   ├── fig2_roc_curves.png
│   ├── fig3_feature_importance.png
│   └── fig4_confusion_matrices.png
├── 05-Paper-IEEE/
│   ├── Paper_IEEE_Water_Potability.md
│   ├── Paper_IEEE_Water_Potability.tex
│   └── Paper_IEEE_Water_Potability.docx
├── requirements.txt
└── README.md
```

---

## Cara Reproduksi Eksperimen

```bash
pip install -r requirements.txt
python 03-Code/01_eda_preprocessing.py
python 03-Code/02_train_evaluate.py
python 03-Code/03_statistical_tests_plots.py
```
