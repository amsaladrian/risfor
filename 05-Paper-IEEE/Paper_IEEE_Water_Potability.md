# Klasifikasi Kelayakan Kualitas Air Minum Menggunakan Perbandingan Gradient Boosting dan Multi-Layer Perceptron dengan Uji Signifikansi McNemar

*(Drinking Water Potability Classification Using a Comparative Analysis of Gradient Boosting and Multi-Layer Perceptron with McNemar’s Significance Test)*

**Amsal Adrian Ginting**  
Program Studi Informatika, Fakultas Ilmu Komputer  
Universitas Pembangunan Nasional "Veteran" Jawa Timur  
Surabaya, Indonesia  
`23081010151@student.upnjatim.ac.id`

---

**Abstrak—** Penilaian kelayakan kualitas air minum berbasis parameter fisik-kimia secara otomatis menggunakan *machine learning* merupakan solusi strategis untuk mendukung pemantauan air sesuai pedoman *World Health Organization* (WHO). Meskipun demikian, sebagian besar penelitian terdahulu bertumpu pada dataset kecil (3.276 baris), belum melakukan uji ablasi terkontrol atas *Synthetic Minority Over-sampling Technique* (SMOTE), dan jarang menyertakan uji signifikansi statistik formal. Penelitian ini membandingkan *Histogram-based Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) dalam rancangan eksperimen $2 \times 2$ (Skenario A tanpa SMOTE dan Skenario B dengan SMOTE pada data latih) beserta *baseline* `DummyClassifier` pada dataset publik berskala besar sebanyak 100.000 observasi dengan 9 parameter fisik-kimia dan rasio ketimpangan kelas 12,13 : 1 (92,38% tidak layak minum; 7,62% layak minum). Seluruh pra-pemrosesan (*median imputation*, *standard scaling*, dan SMOTE) di-*fit* secara ketat hanya pada data latih (*stratified split* 70%/15%/15%) untuk mencegah *data leakage*. Pada data uji ($n = 15.000$), **GB-A (Tanpa SMOTE)** mencapai kinerja terbaik dengan *Accuracy* 99,61%, *Precision* 96,01%, *Recall* 99,04%, *F1-Score* 0,9750, dan *ROC-AUC* 0,9998 dalam waktu latih 0,51 detik—mengungguli GB-B (*F1-Score* 0,9651), MLP-B (*F1-Score* 0,9213), MLP-A (*F1-Score* 0,9168), serta *baseline* (*F1-Score* 0,0000). Uji McNemar dengan koreksi *Holm–Bonferroni* ($\alpha = 0,05$) mengonfirmasi bahwa keunggulan *Gradient Boosting* atas MLP signifikan secara statistik pada kedua skenario ($p_{\text{Holm}} < 10^{-15}$). Temuan kunci menunjukkan efek interaksi SMOTE yang asimetris: SMOTE menurunkan akurasi GB secara signifikan ($p_{\text{Holm}} = 0,0041$), sedangkan pada MLP meningkatkan *Recall* (+2,27%) dan *F1-Score* (+0,0045) meski perbedaan akurasi total tidak signifikan ($p_{\text{Holm}} = 0,5915$). Analisis *Permutation Feature Importance* mengidentifikasi konduktivitas listrik ($\Delta\text{F1} = 0,3781$), TDS ($\Delta\text{F1} = 0,3153$), dan trihalometana ($\Delta\text{F1} = 0,2759$) sebagai parameter paling menentukan.

**Kata Kunci—** *kualitas air minum, kelayakan air, Gradient Boosting, Multi-Layer Perceptron, SMOTE, uji McNemar, Permutation Feature Importance.*

---

**Abstract—** Automated drinking water potability classification from physicochemical parameters using machine learning offers a scalable decision-support tool aligned with World Health Organization (WHO) guidelines. However, prior studies predominantly rely on small datasets (3,276 samples), lack controlled ablation of the Synthetic Minority Over-sampling Technique (SMOTE), and seldom apply formal statistical significance testing. This study compares Histogram-based Gradient Boosting (`HistGradientBoostingClassifier`) and Multi-Layer Perceptron (`MLPClassifier`) under a $2 \times 2$ experimental design (Scenario A without SMOTE and Scenario B with SMOTE applied exclusively to the training set), benchmarked against a majority-class `DummyClassifier` baseline, using a large-scale public dataset of 100,000 water samples with 9 physicochemical features and a 12.13:1 class imbalance ratio (92.38% non-potable; 7.62% potable). To strictly eliminate data leakage, median imputation, standard scaling, and SMOTE are fitted exclusively on the training partition under a stratified 70%/15%/15% split. On the held-out test set ($n = 15{,}000$), **GB-A (without SMOTE)** achieves the highest performance with 99.61% Accuracy, 96.01% Precision, 99.04% Recall, 0.9750 F1-Score, and 0.9998 ROC-AUC in 0.51 s training time—outperforming GB-B (F1 = 0.9651), MLP-B (F1 = 0.9213), MLP-A (F1 = 0.9168), and the baseline (F1 = 0.0000). McNemar’s test with Holm–Bonferroni correction ($\alpha = 0.05$) confirms that Gradient Boosting significantly outperforms MLP across both scenarios ($p_{\text{Holm}} < 10^{-15}$). Crucially, SMOTE exhibits an asymmetric interaction: it significantly degrades Gradient Boosting ($p_{\text{Holm}} = 0.0041$), while boosting MLP minority-class Recall (+2.27%) and F1-Score (+0.0045) with a non-significant net accuracy shift ($p_{\text{Holm}} = 0.5915$). Permutation Feature Importance highlights electrical conductivity ($\Delta\text{F1} = 0.3781$), total dissolved solids ($\Delta\text{F1} = 0.3153$), and trihalomethanes ($\Delta\text{F1} = 0.2759$) as the most influential predictors.

**Keywords—** *drinking water quality, water potability, Gradient Boosting, Multi-Layer Perceptron, SMOTE, McNemar’s test, Permutation Feature Importance.*

---

## I. PENDAHULUAN

Akses terhadap air minum yang aman dan layak konsumsi merupakan prasyarat utama kesehatan masyarakat global. *World Health Organization* (WHO) menetapkan pedoman nilai ambang batas berbagai parameter fisik-kimia air minum—seperti derajat keasaman (*pH*), kesadahan, total padatan terlarut (*Total Dissolved Solids* / TDS), klorin, sulfat, konduktivitas listrik, karbon organik total, trihalometana (*trihalomethanes* / THM), dan kekeruhan (*turbidity*)—karena penyimpangan parameter tersebut berkorelasi langsung dengan risiko toksisitas maupun kegagalan proses disinfeksi [1]. Pengujian laboratorium secara manual memerlukan waktu dan biaya tinggi sehingga pendekatan *machine learning* banyak dikembangkan untuk mengotomatisasi klasifikasi kelayakan air minum secara cepat [12], [13].

Kendati studi klasifikasi kelayakan air berbasis *machine learning* berkembang pesat, tinjauan literatur menyingkap tiga celah penelitian (*research gap*) yang krusial. Pertama, sebagian besar penelitian bertumpu pada dataset publik berukuran kecil (3.276 baris) [11], [17], yang kurang merepresentasikan skala data pemantauan modern dan membatasi kapasitas generalisasi model jaringan saraf. Kedua, teknik penyeimbangan kelas *Synthetic Minority Over-sampling Technique* (SMOTE) [2] kerap diterapkan secara seragam tanpa desain eksperimen terkontrol untuk menguji apakah *oversampling* benar-benar meningkatkan kinerja pada pengklasifikasi berbasis pohon maupun jaringan saraf, padahal literatur mutakhir mengindikasikan bahwa SMOTE dapat menurunkan performa pengklasifikasi kuat pada data tabular berukuran besar [18]. Ketiga, mayoritas studi terdahulu hanya melaporkan perbandingan metrik deskriptif tanpa uji signifikansi statistik berpasangan seperti uji McNemar dengan koreksi *multiple testing* [4]–[6].

Untuk menjawab celah tersebut, kontribusi utama penelitian ini adalah:
1. **Evaluasi komparatif terkontrol berskala besar ($N = 100.000$)** antara *Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) dalam desain faktorial $2 \times 2$ (tanpa SMOTE vs. dengan SMOTE) disertai *baseline* `DummyClassifier` dan *pipeline* pra-pemrosesan bebas *data leakage* yang sepenuhnya dapat direproduksi.
2. **Validasi signifikansi statistik formal** menggunakan delapan uji McNemar berpasangan dengan koreksi *Holm–Bonferroni* ($\alpha = 0,05$) untuk membuktikan keunggulan antar algoritma serta mengungkap efek interaksi asimetris SMOTE terhadap model berbasis pohon dan jaringan saraf.
3. **Analisis interpretabilitas domain** melalui *Permutation Feature Importance* pada model terbaik guna mengidentifikasi parameter fisik-kimia paling dominan dan mengaitkannya secara langsung dengan standar kualitas air minum WHO.

---

## II. KAJIAN LITERATUR

### A. Klasifikasi Kualitas Air Minum Berbasis Machine Learning

Ahmed dkk. [12] mengevaluasi berbagai algoritma *supervised learning* untuk memprediksi indeks dan kelas kualitas air serta melaporkan bahwa *Gradient Boosting* dan *Multi-Layer Perceptron* memberikan hasil kompetitif. Pada skala data yang lebih besar (33.612 sampel air permukaan), Chen dkk. [14] menunjukkan bahwa model berbasis pohon keputusan lebih stabil dan efektif dalam mengidentifikasi parameter air kunci dibandingkan model non-pohon.

Pada tugas klasifikasi kelayakan air minum (*water potability*), Patel dkk. [11] menggabungkan SMOTE dan *Explainable AI* (LIME) pada dataset 3.276 sampel dan menemukan bahwa penyeimbangan kelas meningkatkan *recall* kelas minoritas. Temuan serupa dilaporkan oleh Karthick dkk. [16] pada dataset ~8.000 sampel menggunakan *XGBoost* dan *CatBoost* dengan augmentasi SMOTE, serta Stepanova dkk. [17] pada dataset 3.276 sampel. Namun, studi-studi tersebut belum menguji desain ablasi $2 \times 2$ pada dataset $\ge 10.000$ observasi dengan validasi uji McNemar.

### B. Gradient Boosting, Multi-Layer Perceptron, dan SMOTE

*Gradient Boosting* [3] membangun ansambel pohon keputusan secara sekuensial untuk meminimalkan gradien negatif fungsi kerugian (*log-loss*). Implementasi modern berbasis histogram (`HistGradientBoostingClassifier`) [19] mempercepat pelatihan secara substansial pada data tabular berukuran besar. Grinsztajn dkk. [15] menjelaskan bahwa model berbasis pohon unggul pada data tabular karena memiliki bias induktif *axis-aligned* yang secara alami mampu memodelkan fungsi tak mulus atau ambang batas tegas (*threshold-based boundaries*). Sebaliknya, *Multi-Layer Perceptron* (MLP) [7] dengan aktivasi ReLU dan optimizer Adam [8] mempelajari representasi non-linear yang halus melalui proyeksi linear berlapis, sehingga membutuhkan normalisasi fitur ketat dan waktu latih lebih besar.

Untuk menangani ketimpangan kelas, SMOTE [2] membentuk sampel sintetis kelas minoritas melalui interpolasi linear terhadap $k$-tetangga terdekat. Meskipun populer, Elor dan Averbuch-Elor [18] menunjukkan bahwa pada pengklasifikasi kuat dengan data besar, SMOTE tidak selalu menguntungkan karena interpolasi lintas batas keputusan dapat menciptakan derau sintetis. Untuk membandingkan kinerja dua pengklasifikasi pada himpunan uji yang identik secara sahih, Dietterich [6] merekomendasikan uji McNemar [4], yang dikombinasikan dengan koreksi *Holm–Bonferroni* [5] saat melakukan perbandingan berganda.

---

## III. METODOLOGI

### A. Desain Eksperimen dan Alur Penelitian

Penelitian menggunakan rancangan eksperimental kuantitatif $2 \times 2$ ditambah satu *baseline*: dua algoritma (`HistGradientBoostingClassifier` dan `MLPClassifier`) $\times$ dua skenario data latih (Skenario A tanpa SMOTE dan Skenario B dengan SMOTE), dibandingkan terhadap `DummyClassifier(strategy='most_frequent')`. Seluruh tahapan anti-*data leakage* diringkas pada diagram alur berikut (dan Gambar 1):

```mermaid
flowchart TD
    A["Dataset Publik Kaggle Watera.csv\n100.000 observasi, 9 parameter fisik-kimia"] --> B["Audit Kualitas Data & Validasi Skema\n(0 duplikat, 7.916 missing cells, rasio 12,13:1)"]
    B --> C["Stratified Split (random_state = 42)\nTrain 70% (70.000) | Val 15% (15.000) | Test 15% (15.000)"]
    C --> D["Pra-pemrosesan Anti-Leakage (Fit HANYA pada Train)\nSimpleImputer(median) + StandardScaler()"]
    D --> E1["Skenario A: Tanpa SMOTE\nTrain Asli (70.000 baris)"]
    D --> E2["Skenario B: Dengan SMOTE (Train Only)\nTrain Seimbang (129.338 baris)"]
    E1 --> F["Pelatihan 4 Model ML + Baseline DummyClassifier\nHistGradientBoosting & MLP (2 Hidden Layer, ReLU, Adam)"]
    E2 --> F
    F --> G["Evaluasi Test Set Asli (n = 15.000)\nAccuracy, Precision, Recall, F1-Score, ROC-AUC"]
    G --> H1["Uji McNemar + Koreksi Holm-Bonferroni\n(8 Perbandingan, alpha = 0,05)"]
    G --> H2["Permutation Feature Importance (15x)\nAnalisis Standar WHO"]
```

![Alur Penelitian](../04-Results/fig0_research_workflow.png)
*Gambar 1. Alur metodologi penelitian anti-data leakage dengan desain eksperimen $2 \times 2$ dan uji signifikansi McNemar.*

### B. Dataset dan Pembagian Data

Dataset publik berasal dari Kaggle (`developerghost/water-potability`, file `Watera.csv`) [20] yang memuat **100.000 observasi** dengan 9 fitur numerik (`ph`, `hardness`, `tds`, `chlorine`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, `turbidity`) dan target biner `potability` (`0` = Tidak Layak Minum, `1` = Layak Minum). Audit otomatis menunjukkan 0 baris duplikat, 7.916 sel *missing values* pada empat fitur (`ph`: 3.121 / 3,12%; `tds`: 2.384 / 2,38%; `conductivity`: 1.598 / 1,60%; `sulfate`: 813 / 0,81%), serta ketimpangan kelas tajam sebesar 92,38% (`92.384`) dibanding 7,62% (`7.616`) atau rasio **12,13 : 1**.

Pembagian data dilakukan menggunakan *Stratified Split* (70% latih, 15% validasi, 15% uji) dengan `random_state=42` sebagaimana Tabel I. Untuk mencegah *data leakage*, `SimpleImputer(strategy='median')`, `StandardScaler()`, dan `SMOTE(random_state=42)` [21] **di-*fit* hanya pada data latih**. Data validasi dan data uji tidak pernah dikenai SMOTE.

**TABEL I. Pembagian Data Terstratifikasi (70% / 15% / 15%) dan Dampak SMOTE**

| Partisi Data | Total | Kelas 0 (Tidak Layak) | Kelas 1 (Layak Minum) | Proporsi Kelas 1 |
|---|---:|---:|---:|---:|
| Train — Skenario A (70%) | 70.000 | 64.669 | 5.331 | 7,62% |
| Train — Skenario B (+ SMOTE) | 129.338 | 64.669 | 64.669 | 50,00% |
| Validation (15%, Asli) | 15.000 | 13.857 | 1.143 | 7,62% |
| Test (15%, Asli) | 15.000 | 13.858 | 1.142 | 7,61% |

![Distribusi Kelas](../04-Results/fig1_class_distribution.png)
*Gambar 2. Distribusi kelas dataset keseluruhan ($N = 100.000$) dan efek SMOTE pada data latih.*

### C. Konfigurasi Model dan Metrik Evaluasi

Konfigurasi hyperparameter dibuat identik pada Skenario A dan B (`random_state=42`):
- **Baseline:** `DummyClassifier(strategy='most_frequent')`.
- **Gradient Boosting (`HistGradientBoostingClassifier`):** `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=1.0`, `early_stopping=True` (`validation_fraction=0.1`, `n_iter_no_change=15`).
- **Multi-Layer Perceptron (`MLPClassifier`):** 2 *hidden layer* `(128, 64)`, aktivasi `relu`, optimizer `adam` (`learning_rate_init=1e-3`), `alpha=1e-4`, `batch_size=256`, `max_iter=200`, `early_stopping=True` (`validation_fraction=0.15`, `n_iter_no_change=15`).

Evaluasi pada Test Set ($n = 15.000$) diukur melalui *Accuracy*, *Precision*, *Recall*, *F1-Score* ($F_1 = \frac{2 \cdot \text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$), dan *ROC-AUC*. Perbedaan kesalahan prediksi antar pasangan model diuji dengan **Uji McNemar** [4] berkoreksi kontinuitas:

$$\chi^2 = \frac{(|n_{10} - n_{01}| - 1)^2}{n_{10} + n_{01}}$$

dengan koreksi *Holm–Bonferroni* [5] untuk $m = 8$ pengujian pada $\alpha = 0,05$. Kontribusi fitur diukur memakai **Permutation Feature Importance** [9], [10] (15 kali pengulangan) pada model terbaik berdasarkan penurunan *F1-Score* dan *ROC-AUC*.

---

## IV. HASIL DAN PEMBAHASAN

### A. Perbandingan Kinerja Model pada Test Set

Tabel II merangkum kinerja seluruh model pada Test Set ($n = 15.000$). Hasil menunjukkan keselarasan tinggi dengan Validation Set (selisih *F1-Score* $\le 0,005$), mengonfirmasi ketiadaan *overfitting* maupun *data leakage*.

**TABEL II. Perbandingan Kinerja Model pada Test Set ($n = 15.000$)**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Waktu Latih (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Dummy) | 0,9239 | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,0761 | 0,002 |
| **GB-A (Tanpa SMOTE)** | **0,9961** | **0,9601** | **0,9904** | **0,9750** | **0,9998** | **0,9970** | **0,514** |
| MLP-A (Tanpa SMOTE) | 0,9871 | 0,8983 | 0,9361 | 0,9168 | 0,9977 | 0,9631 | 42,710 |
| GB-B (Dengan SMOTE) | 0,9946 | 0,9500 | 0,9807 | 0,9651 | 0,9996 | 0,9945 | 2,528 |
| MLP-B (Dengan SMOTE) | 0,9875 | 0,8866 | 0,9588 | 0,9213 | 0,9978 | 0,9658 | 57,747 |

Model *baseline* meraih *Accuracy* 92,39% semata karena dominasi kelas mayoritas, tetapi gagal total mendeteksi air layak minum (*Precision* = 0, *Recall* = 0, *F1-Score* = 0,0000). Hal ini menegaskan bahwa *Accuracy* tunggal menyesatkan pada data timpang.

Di antara keempat model *machine learning*, **GB-A (Tanpa SMOTE)** mencatat kinerja tertinggi secara konsisten pada seluruh metrik: *Accuracy* **99,61%**, *Precision* **96,01%**, *Recall* **99,04%**, *F1-Score* **0,9750**, dan *ROC-AUC* **0,9998** (dengan hanya 47 *False Positive* dan 11 *False Negative* dari 15.000 sampel uji, Gambar 4). Selain unggul +0,0582 *F1-Score* di atas MLP-A dan +0,0438 di atas MLP-B, `HistGradientBoostingClassifier` juga melatih model **83 kali lebih cepat** pada Skenario A (0,514 detik vs. 42,710 detik) dan **23 kali lebih cepat** pada Skenario B (2,528 detik vs. 57,747 detik). Perbandingan kurva ROC seluruh model ditampilkan pada Gambar 3.

![Kurva ROC](../04-Results/fig2_roc_curves.png)
*Gambar 3. Perbandingan kurva ROC seluruh model pada Test Set ($n = 15.000$).*

![Confusion Matrices](../04-Results/fig4_confusion_matrices.png)
*Gambar 4. Matriks kebingungan (Confusion Matrices) empat model pada Test Set ($n = 15.000$).*

### B. Hasil Uji Signifikansi McNemar (Koreksi Holm–Bonferroni)

Tabel III menyajikan hasil delapan uji McNemar berpasangan dengan koreksi *Holm–Bonferroni* ($\alpha = 0,05$).

**TABEL III. Hasil Uji Signifikansi McNemar dengan Koreksi Holm–Bonferroni ($m = 8, \alpha = 0,05$)**

| Perbandingan Model | $n_{10}$ (M1 Benar) | $n_{01}$ (M2 Benar) | $\chi^2$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Signifikan? |
|---|---:|---:|---:|---:|---:|---|
| GB-A vs. Baseline | 1.131 | 47 | 995,66 | $1,58 \times 10^{-218}$ | $1,26 \times 10^{-217}$ | **Ya** |
| MLP-A vs. Baseline | 1.069 | 121 | 753,62 | $6,55 \times 10^{-166}$ | $3,93 \times 10^{-165}$ | **Ya** |
| GB-B vs. Baseline | 1.120 | 59 | 953,01 | $2,94 \times 10^{-209}$ | $2,06 \times 10^{-208}$ | **Ya** |
| MLP-B vs. Baseline | 1.095 | 140 | 736,94 | $2,78 \times 10^{-162}$ | $1,39 \times 10^{-161}$ | **Ya** |
| GB-B (SMOTE) vs. GB-A (Asli) | 14 | 37 | 9,49 | 0,0021 | **0,0041** | **Ya** (GB-A unggul) |
| MLP-B (SMOTE) vs. MLP-A (Asli) | 66 | 59 | 0,29 | 0,5915 | **0,5915** | **Tidak** |
| GB-A vs. MLP-A | 150 | 14 | 111,13 | $5,55 \times 10^{-26}$ | $2,22 \times 10^{-25}$ | **Ya** (GB-A unggul) |
| GB-B vs. MLP-B | 133 | 27 | 68,91 | $1,03 \times 10^{-16}$ | $3,10 \times 10^{-16}$ | **Ya** (GB-B unggul) |

Tiga kesimpulan statistik utama diperoleh dari Tabel III:
1. **Model vs. Baseline:** Keempat model *machine learning* menolak $H_0$ secara sangat kuat ($p_{\text{Holm}} < 10^{-160}$), membuktikan daya prediktif nyata jauh di atas tebakan mayoritas.
2. **Keunggulan Gradient Boosting atas MLP:** Pada Skenario A ($n_{10} = 150$ vs. $n_{01} = 14$, $\chi^2 = 111,13$, $p_{\text{Holm}} = 2,22 \times 10^{-25}$) maupun Skenario B ($n_{10} = 133$ vs. $n_{01} = 27$, $\chi^2 = 68,91$, $p_{\text{Holm}} = 3,10 \times 10^{-16}$), *Gradient Boosting* terbukti **unggul secara signifikan** dibandingkan MLP. Temuan ini selaras dengan Grinsztajn dkk. [15] bahwa partisi *axis-aligned* pada pohon keputusan jauh lebih cocok menangkap aturan ambang batas tajam pada data tabular fisik-kimia air dibandingkan batas halus jaringan saraf MLP.
3. **Efek Interaksi Asimetris SMOTE:** Pada *Gradient Boosting*, penerapan SMOTE justru menurunkan kinerja secara signifikan (GB-A menang pada 37 sampel vs. 14 sampel, $\chi^2 = 9,49$, $p_{\text{Holm}} = 0,0041$; *F1-Score* turun dari 0,9750 menjadi 0,9651). Hal ini mendukung temuan Elor dan Averbuch-Elor [18]: ketika jumlah sampel minoritas sudah memadai (5.331 observasi pada data latih) dan batas keputusan berbasis ambang batas cukup tegas, interpolasi linear SMOTE dapat membentuk titik sintetis di dekat atau melintasi zona batas non-layak sehingga mengaburkan partisi pohon. Sebaliknya, pada MLP, SMOTE mendorong lonjakan *Recall* kelas minoritas dari 93,61% menjadi 95,88% (+2,27%, memangkas *False Negative* dari 73 menjadi 47) dan menaikkan *F1-Score* dari 0,9168 menjadi 0,9213 dengan kompensasi sedikit penurunan *Precision* (89,83% $\rightarrow$ 88,66%), sehingga perbedaan kesalahan total pada uji McNemar tidak signifikan ($p_{\text{Holm}} = 0,5915$).

### C. Analisis Feature Importance dan Keterkaitan dengan Standar WHO

Hasil *Permutation Feature Importance* (15 kali pengulangan) pada model terbaik **GB-A (Tanpa SMOTE)** disajikan pada Tabel IV dan Gambar 5.

**TABEL IV. Permutation Feature Importance pada Model Terbaik (GB-A, 15 Ulangan)**

| Peringkat | Parameter Fisik-Kimia | Penurunan F1 (Mean $\pm$ Std) | Penurunan ROC-AUC (Mean) |
|---:|---|---:|---:|
| 1 | `conductivity` (Konduktivitas) | **0,3781 $\pm$ 0,0094** | **0,1994** |
| 2 | `tds` (*Total Dissolved Solids*) | **0,3153 $\pm$ 0,0064** | **0,0883** |
| 3 | `trihalomethanes` (THM) | **0,2759 $\pm$ 0,0107** | **0,0719** |
| 4 | `hardness` (Kesadahan) | 0,2600 $\pm$ 0,0071 | 0,0391 |
| 5 | `organic_carbon` (TOC) | 0,2362 $\pm$ 0,0070 | 0,0358 |
| 6 | `sulfate` (Sulfat) | 0,2173 $\pm$ 0,0066 | 0,0302 |
| 7 | `ph` (Derajat Keasaman) | 0,1539 $\pm$ 0,0054 | 0,0101 |
| 8 | `chlorine` (Klorin) | 0,1471 $\pm$ 0,0062 | 0,0140 |
| 9 | `turbidity` (Kekeruhan) | 0,1396 $\pm$ 0,0066 | 0,0123 |

![Feature Importance](../04-Results/fig3_feature_importance.png)
*Gambar 5. Permutation Feature Importance (penurunan F1-Score, 15 ulangan) pada model terbaik GB-A (Tanpa SMOTE).*

Seluruh sembilan parameter berkontribusi substansial terhadap klasifikasi ($\Delta\text{F1}$ berkisar 0,1396–0,3781), mencerminkan sifat multikriteria standar air minum WHO [1]. Tiga parameter paling dominan memiliki signifikansi kimia yang kuat:
1. **Konduktivitas listrik (`conductivity`, $\Delta\text{F1} = 0,3781$)** dan **TDS (`tds`, $\Delta\text{F1} = 0,3153$)** merupakan indikator langsung konsentrasi ion dan garam mineral terlarut; pada dataset ini nilai konduktivitas sangat bervariasi (0,04 hingga 39.961,99 $\mu\text{S/cm}$, jauh melampaui batas acuan WHO 400 $\mu\text{S/cm}$), sehingga menjadi pemisah paling tajam antara air layak dan tidak layak minum.
2. **Trihalometana (`trihalomethanes`, $\Delta\text{F1} = 0,2759$)** menempati peringkat ketiga karena merupakan produk samping disinfeksi berklorin yang bersifat karsinogenik jika melebihi batas WHO ($\le 80\ \mu\text{g/L}$), diikuti **kesadahan (`hardness`, 0,2600)**, **karbon organik (`organic_carbon`, 0,2362)** sebagai prekursor THM, dan **sulfat (`sulfate`, 0,2173)**.
3. Parameter `ph` (0,1539), `chlorine` (0,1471), dan `turbidity` (0,1396) tetap berkontribusi signifikan (> 0,139 penurunan F1 jika diacak), mengindikasikan bahwa tidak satu pun fitur bersifat redundan dalam menentukan potabilitas air.

---

## V. KESIMPULAN

Penelitian ini telah membandingkan *Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) pada klasifikasi kelayakan kualitas air minum berskala besar ($N = 100.000$, rasio ketimpangan kelas 12,13 : 1) dalam desain eksperimen $2 \times 2$ bebas *data leakage*. Hasil aktual pada Test Set ($n = 15.000$) menunjukkan bahwa **GB-A (Tanpa SMOTE)** merupakan model terbaik (*Accuracy* 99,61%, *Precision* 96,01%, *Recall* 99,04%, *F1-Score* 0,9750, *ROC-AUC* 0,9998) dengan waktu pelatihan hanya 0,514 detik. Uji signifikansi McNemar berkoreksi *Holm–Bonferroni* ($\alpha = 0,05$) membuktikan bahwa *Gradient Boosting* unggul secara signifikan atas MLP pada kedua skenario ($p_{\text{Holm}} < 10^{-15}$). Selain itu, SMOTE menunjukkan efek asimetris: secara signifikan menurunkan performa *Gradient Boosting* ($p_{\text{Holm}} = 0,0041$), namun meningkatkan *Recall* (+2,27%) dan *F1-Score* (+0,0045) pada MLP tanpa perubahan akurasi total yang signifikan ($p_{\text{Holm}} = 0,5915$). Analisis *Permutation Feature Importance* mengonfirmasi konduktivitas listrik, TDS, dan trihalometana sebagai tiga parameter fisik-kimia paling krusial sesuai pedoman WHO.

Keterbatasan penelitian ini meliputi belum tercakupnya parameter mikrobiologis (*E. coli* / koliform) dan logam berat spesifik, serta evaluasi menggunakan satu *hold-out split*. Penelitian selanjutnya disarankan mengintegrasikan data sensor IoT *real-time* multiparameter (termasuk indikator biologis), melakukan kalibrasi ambang batas probabilitas (*threshold tuning*) pada *Gradient Boosting*, serta menguji *nested cross-validation* dan metode *cost-sensitive learning*.

---

## UCAPAN TERIMA KASIH

Penulis mengucapkan terima kasih kepada dosen pengampu mata kuliah Riset Informatika, Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jawa Timur atas bimbingan dan arahan selama penyusunan penelitian ini.

---

## DAFTAR PUSTAKA

[1] World Health Organization, *Guidelines for Drinking-Water Quality: Fourth Edition Incorporating the First and Second Addenda*. Geneva, Switzerland: World Health Organization, 2022.

[2] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.

[3] J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *Ann. Stat.*, vol. 29, no. 5, pp. 1189–1232, 2001, doi: 10.1214/aos/1013203451.

[4] Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947, doi: 10.1007/BF02295996.

[5] S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.

[6] T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” *Neural Comput.*, vol. 10, no. 7, pp. 1895–1923, 1998, doi: 10.1162/089976698300017197.

[7] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.

[8] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *Proc. 3rd Int. Conf. Learn. Represent. (ICLR)*, San Diego, CA, USA, 2015.

[9] L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[10] A. Fisher, C. Rudin, and F. Dominici, “All models are wrong, but many are useful: Learning a variable’s importance by studying an entire class of prediction models simultaneously,” *J. Mach. Learn. Res.*, vol. 20, no. 177, pp. 1–81, 2019.

[11] J. Patel, C. Amipara, T. Ahanger, K. Ladhva, R. K. Gupta, H. O. Alsaab, Y. S. Althobaiti, and R. Ratna, “A machine learning-based water potability prediction model by using synthetic minority oversampling technique and explainable AI,” *Comput. Intell. Neurosci.*, vol. 2022, Art. no. 9283293, 2022, doi: 10.1155/2022/9283293.

[12] U. Ahmed, R. Mumtaz, H. Anwar, A. A. Shah, R. Irfan, and J. García-Nieto, “Efficient water quality prediction using supervised machine learning,” *Water*, vol. 11, no. 11, Art. no. 2210, 2019, doi: 10.3390/w11112210.

[13] M. Zhu, J. Wang, X. Yang, Y. Zhang, L. Zhang, H. Ren, B. Wu, and L. Ye, “A review of the application of machine learning in water quality evaluation,” *Eco-Environ. Health*, vol. 1, no. 2, pp. 107–116, 2022, doi: 10.1016/j.eehl.2022.06.001.

[14] K. Chen et al., “Comparative analysis of surface water quality prediction performance and identification of key water parameters using different machine learning models based on big data,” *Water Res.*, vol. 171, Art. no. 115454, 2020, doi: 10.1016/j.watres.2019.115454.

[15] L. Grinsztajn, E. Oyallon, and G. Varoquaux, “Why do tree-based models still outperform deep learning on typical tabular data?” in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, 2022, pp. 507–520.

[16] K. Karthick, S. Krishnan, and R. Manikandan, “Water quality prediction: A data-driven approach exploiting advanced machine learning algorithms with data augmentation,” *J. Water Clim. Change*, vol. 15, no. 2, pp. 431–452, 2024, doi: 10.2166/wcc.2023.403.

[17] E. Stepanova, V. Orlov, V. Kukartsev, I. Pinchuk, and E. Suprun, “Machine learning approaches for water potability prediction: Addressing class imbalance with SMOTE,” *BIO Web Conf.*, vol. 116, Art. no. 03024, 2024, doi: 10.1051/bioconf/202411603024.

[18] Y. Elor and H. Averbuch-Elor, “To SMOTE, or not to SMOTE?” *arXiv preprint arXiv:2201.08528*, 2022, doi: 10.48550/arXiv.2201.08528.

[19] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[20] DeveloperGhost, “Water Potability (`Watera.csv`),” Kaggle Dataset, 2024. [Online]. Available: https://www.kaggle.com/datasets/developerghost/water-potability

[21] G. Lemaître, F. Nogueira, and C. K. Aridas, “Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning,” *J. Mach. Learn. Res.*, vol. 18, no. 17, pp. 1–5, 2017.
