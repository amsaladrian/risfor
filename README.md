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
│   ├── PROPOSAL PENELITIAN.pdf
│   └── Research_Mind_Map_UTS.png
├── 02-Dataset/
│   ├── water_quality_raw.csv
│   ├── water_quality_clean.csv
│   ├── audit_summary.json
│   ├── download_dataset.py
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
│   ├── Klasifikasi Kelayakan Kualitas Air Minum Menggunakan Perbandingan Gradient Boosting dan Multi.pdf
│   └── Paper_IEEE_Water_Potability.md
├── Presentasi_Riset_Informatika_Amsal.pptx
├── requirements.txt
└── README.md
```

---

## Sumber Dataset & File Dataset

- **Sumber Publik Utama:** Kaggle — [developerghost/water-potability (`Watera.csv`)](https://www.kaggle.com/datasets/developerghost/water-potability)
- **Dataset Mentah (tersedia di repo):** [`02-Dataset/water_quality_raw.csv`](02-Dataset/water_quality_raw.csv) *(100.000 baris × 10 kolom, 0 duplikat)*
- **Dataset Bersih Pra-Imputasi (tersedia di repo):** [`02-Dataset/water_quality_clean.csv`](02-Dataset/water_quality_clean.csv)
- **Skrip Unduh Ulang Dataset:** [`02-Dataset/download_dataset.py`](02-Dataset/download_dataset.py)
- **Dokumentasi Audit Dataset:** [`02-Dataset/README.md`](02-Dataset/README.md)

---

## Cara Reproduksi Eksperimen

```bash
pip install -r requirements.txt
# (Opsional) Unduh ulang dataset mentah dari Kaggle:
python 02-Dataset/download_dataset.py

# Jalankan pipeline lengkap (Anti-Data Leakage):
python 03-Code/01_eda_preprocessing.py
python 03-Code/02_train_evaluate.py
python 03-Code/03_statistical_tests_plots.py
```

---

## Sumber Referensi (Daftar Pustaka — Format IEEE)

1. World Health Organization, *Guidelines for Drinking-Water Quality: Fourth Edition Incorporating the First and Second Addenda*. Geneva, Switzerland: World Health Organization, 2022.
2. N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002. DOI: [10.1613/jair.953](https://doi.org/10.1613/jair.953)
3. J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *Ann. Stat.*, vol. 29, no. 5, pp. 1189–1232, 2001. DOI: [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
4. Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947. DOI: [10.1007/BF02295996](https://doi.org/10.1007/BF02295996)
5. S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.
6. T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” *Neural Comput.*, vol. 10, no. 7, pp. 1895–1923, 1998. DOI: [10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197)
7. I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.
8. D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *Proc. 3rd Int. Conf. Learn. Represent. (ICLR)*, San Diego, CA, USA, 2015.
9. L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001. DOI: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
10. A. Fisher, C. Rudin, and F. Dominici, “All models are wrong, but many are useful: Learning a variable’s importance by studying an entire class of prediction models simultaneously,” *J. Mach. Learn. Res.*, vol. 20, no. 177, pp. 1–81, 2019.
11. J. Patel *et al.*, “A machine learning-based water potability prediction model by using synthetic minority oversampling technique and explainable AI,” *Comput. Intell. Neurosci.*, vol. 2022, Art. no. 9283293, 2022. DOI: [10.1155/2022/9283293](https://doi.org/10.1155/2022/9283293)
12. U. Ahmed, R. Mumtaz, H. Anwar, A. A. Shah, R. Irfan, and J. García-Nieto, “Efficient water quality prediction using supervised machine learning,” *Water*, vol. 11, no. 11, Art. no. 2210, 2019. DOI: [10.3390/w11112210](https://doi.org/10.3390/w11112210)
13. M. Zhu *et al.*, “A review of the application of machine learning in water quality evaluation,” *Eco-Environ. Health*, vol. 1, no. 2, pp. 107–116, 2022. DOI: [10.1016/j.eehl.2022.06.001](https://doi.org/10.1016/j.eehl.2022.06.001)
14. K. Chen *et al.*, “Comparative analysis of surface water quality prediction performance and identification of key water parameters using different machine learning models based on big data,” *Water Res.*, vol. 171, Art. no. 115454, 2020. DOI: [10.1016/j.watres.2019.115454](https://doi.org/10.1016/j.watres.2019.115454)
15. L. Grinsztajn, E. Oyallon, and G. Varoquaux, “Why do tree-based models still outperform deep learning on typical tabular data?” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, 2022, pp. 507–520.
16. K. Karthick, S. Krishnan, and R. Manikandan, “Water quality prediction: A data-driven approach exploiting advanced machine learning algorithms with data augmentation,” *J. Water Clim. Change*, vol. 15, no. 2, pp. 431–452, 2024. DOI: [10.2166/wcc.2023.403](https://doi.org/10.2166/wcc.2023.403)
17. E. Stepanova, V. Orlov, V. Kukartsev, I. Pinchuk, and E. Suprun, “Machine learning approaches for water potability prediction: Addressing class imbalance with SMOTE,” *BIO Web Conf.*, vol. 116, Art. no. 03024, 2024. DOI: [10.1051/bioconf/202411603024](https://doi.org/10.1051/bioconf/202411603024)
18. Y. Elor and H. Averbuch-Elor, “To SMOTE, or not to SMOTE?” *arXiv preprint arXiv:2201.08528*, 2022. DOI: [10.48550/arXiv.2201.08528](https://doi.org/10.48550/arXiv.2201.08528)
19. F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
20. DeveloperGhost, “Water Potability (`Watera.csv`),” Kaggle Dataset, 2024. Available: [https://www.kaggle.com/datasets/developerghost/water-potability](https://www.kaggle.com/datasets/developerghost/water-potability)
21. G. Lemaître, F. Nogueira, and C. K. Aridas, “Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning,” *J. Mach. Learn. Res.*, vol. 18, no. 17, pp. 1–5, 2017.
