<div align="center">

# PROPOSAL PENELITIAN

<br>

## KLASIFIKASI KELAYAKAN KUALITAS AIR MINUM MENGGUNAKAN PERBANDINGAN GRADIENT BOOSTING DAN MULTI-LAYER PERCEPTRON DENGAN UJI SIGNIFIKANSI MCNEMAR

*(Drinking Water Potability Classification Using a Comparative Analysis of Gradient Boosting and Multi-Layer Perceptron with McNemar’s Significance Test)*

<br>

**Oleh:**  
**Amsal Adrian Ginting**  
**NPM 23081010151**

<br>

**PROGRAM STUDI INFORMATIKA**  
**FAKULTAS ILMU KOMPUTER**  
**UNIVERSITAS PEMBANGUNAN NASIONAL "VETERAN" JAWA TIMUR**  
**SURABAYA**  
**2026**

</div>

---

## ABSTRAK

Ketersediaan air minum yang aman dan layak konsumsi merupakan kebutuhan dasar kesehatan masyarakat yang ditetapkan dalam pedoman *World Health Organization* (WHO). Penilaian kelayakan air minum secara konvensional di laboratorium memerlukan waktu, biaya, dan tenaga ahli yang signifikan, sehingga pemanfaatan *machine learning* untuk klasifikasi otomatis berbasis parameter fisik-kimia air menjadi solusi strategis. Namun, sebagian besar studi terdahulu masih menggunakan dataset berukuran kecil (3.276 baris), belum mengevaluasi secara terkontrol dampak *Synthetic Minority Over-sampling Technique* (SMOTE) pada desain eksperimen faktorial, serta jarang menyertakan uji signifikansi statistik formal untuk membuktikan keunggulan antar model. Penelitian ini mengusulkan perbandingan sistematis antara *Histogram-based Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) dalam rancangan eksperimen $2 \times 2$ (dua model $\times$ dua skenario penanganan ketidakseimbangan kelas: Skenario A tanpa SMOTE dan Skenario B dengan SMOTE pada data latih) beserta *baseline* `DummyClassifier`. Dataset publik berskala besar yang digunakan mencakup 100.000 observasi dengan 9 parameter fisik-kimia air (`ph`, `hardness`, `tds`, `chlorine`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, dan `turbidity`) dengan rasio ketimpangan kelas sebesar 12,13 : 1 (92,38% tidak layak minum; 7,62% layak minum). Seluruh pra-pemrosesan (*median imputation*, *standard scaling*, dan SMOTE) diterapkan secara ketat hanya pada data latih (*stratified split* 70%/15%/15%) untuk menjamin bebas *data leakage*. Evaluasi kinerja mencakup *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *ROC-AUC*, diikuti uji signifikansi McNemar dengan koreksi *Holm–Bonferroni* ($\alpha = 0,05$) serta analisis *Permutation Feature Importance* guna mengaitkan parameter paling dominan dengan standar kualitas air WHO.

**Kata kunci:** kualitas air minum, kelayakan air, *Gradient Boosting*, *Multi-Layer Perceptron*, SMOTE, uji McNemar, *Permutation Feature Importance*.

---

## ABSTRACT

Access to safe and potable drinking water is a fundamental public health necessity governed by World Health Organization (WHO) guidelines. Conventional laboratory-based potability testing is time-consuming and resource-intensive, making automated machine learning classification based on physicochemical water parameters an attractive decision-support solution. Nevertheless, most prior studies rely on small benchmark datasets (3,276 samples), lack controlled factorial evaluation of the Synthetic Minority Over-sampling Technique (SMOTE), and rarely perform formal statistical significance testing to validate model superiority. This study proposes a systematic comparative analysis of Histogram-based Gradient Boosting (`HistGradientBoostingClassifier`) and Multi-Layer Perceptron (`MLPClassifier`) under a $2 \times 2$ experimental design (two models $\times$ two class-imbalance scenarios: Scenario A without SMOTE and Scenario B with SMOTE applied exclusively to the training set), benchmarked against a `DummyClassifier` majority-class baseline. A large-scale public dataset comprising 100,000 observations and 9 physicochemical features (`ph`, `hardness`, `tds`, `chlorine`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, and `turbidity`) is utilized, exhibiting a severe class imbalance ratio of 12.13:1 (92.38% non-potable vs. 7.62% potable). To eliminate data leakage, median imputation, standard scaling, and SMOTE are fitted strictly on the training set under a stratified 70%/15%/15% train–validation–test split. Model evaluation employs Accuracy, Precision, Recall, F1-Score, and ROC-AUC, complemented by McNemar’s test with Holm–Bonferroni correction ($\alpha = 0.05$) and Permutation Feature Importance linked to WHO drinking-water standards.

**Keywords:** drinking water quality, water potability, Gradient Boosting, Multi-Layer Perceptron, SMOTE, McNemar’s test, Permutation Feature Importance.

---

## DAFTAR ISI

- ABSTRAK
- ABSTRACT
- DAFTAR TABEL
- DAFTAR GAMBAR
- **BAB I PENDAHULUAN**
  - 1.1 Latar Belakang
  - 1.2 Rumusan Masalah
  - 1.3 Tujuan Penelitian
  - 1.4 Hipotesis Penelitian
  - 1.5 Batasan Masalah
  - 1.6 Manfaat Penelitian
  - 1.7 Sistematika Penulisan
- **BAB II TINJAUAN PUSTAKA**
  - 2.1 Standar Parameter Fisik-Kimia Kualitas Air Minum (WHO)
  - 2.2 Penanganan *Imbalanced Data* dengan SMOTE
  - 2.3 Algoritma *Gradient Boosting*
  - 2.4 *Multi-Layer Perceptron* (MLP)
  - 2.5 Tinjauan Penelitian Terdahulu dan *Research Gap*
- **BAB III METODOLOGI PENELITIAN**
  - 3.1 Desain Penelitian ($2 \times 2$ + *Baseline*)
  - 3.2 Spesifikasi dan Audit Dataset
  - 3.3 Pembagian Data dan Alur Pra-pemrosesan Anti-*Data Leakage*
  - 3.4 Konfigurasi Model dan Hyperparameter
  - 3.5 Metrik Evaluasi, Uji McNemar, dan *Permutation Feature Importance*
  - 3.6 Hasil Uji Kelayakan Pipeline (*Pilot Run*)
  - 3.7 Alat dan Lingkungan Penelitian
  - 3.8 Jadwal Penelitian (Minggu 9–16)
  - 3.9 Risiko dan Mitigasi
- **DAFTAR PUSTAKA**

---

## DAFTAR TABEL

- Tabel 1.1. Hipotesis Penelitian
- Tabel 2.1. Parameter Fisik-Kimia Kualitas Air Minum dan Acuan Standar WHO
- Tabel 2.2. Ringkasan Tinjauan Penelitian Terdahulu
- Tabel 3.1. Rancangan Eksperimen $2 \times 2$ dan *Baseline*
- Tabel 3.2. Ringkasan Audit Dataset Kualitas Air Minum
- Tabel 3.3. Pembagian Data (*Stratified Split* 70% / 15% / 15%) dan Efek SMOTE
- Tabel 3.4. Konfigurasi Hyperparameter Model
- Tabel 3.5. Daftar Delapan Perbandingan Berpasangan pada Uji McNemar
- Tabel 3.6. Jadwal Penelitian (Minggu 9–16)
- Tabel 3.7. Risiko Penelitian dan Strategi Mitigasinya

## DAFTAR GAMBAR

- Gambar 3.1. Diagram Alur Metodologi Penelitian (`04-Results/fig0_research_workflow.png`)
- Gambar 3.2. Distribusi Kelas Dataset Keseluruhan dan Efek SMOTE pada Data Latih (`04-Results/fig1_class_distribution.png`)

---

## BAB I PENDAHULUAN

### 1.1 Latar Belakang

Air minum yang aman dan layak konsumsi merupakan determinan utama kesehatan masyarakat serta bagian dari target pembangunan berkelanjutan (*Sustainable Development Goals* / SDG 6). *World Health Organization* (WHO) menetapkan pedoman ketat mengenai ambang batas parameter fisik dan kimia air minum—seperti derajat keasaman (*pH*), kesadahan (*hardness*), total padatan terlarut (*Total Dissolved Solids* / TDS), klorin/disinfektan, sulfat, konduktivitas listrik, karbon organik total, trihalometana (*trihalomethanes* / THM), dan kekeruhan (*turbidity*)—karena kontaminasi melampaui ambang batas dapat memicu gangguan kesehatan akut maupun kronis [1].

Pengujian kelayakan air minum secara konvensional di laboratorium umumnya membutuhkan prosedur kimia yang panjang, peralatan mahal, serta tenaga analis khusus, sehingga sulit diskalakan untuk pemantauan kualitas air secara cepat dan berkelanjutan. Pendekatan *machine learning* menawarkan alternatif klasifikasi otomatis berbasis data sensor maupun hasil pengukuran parameter fisik-kimia secara simultan [12], [13]. Berbagai studi terdahulu menunjukkan bahwa algoritma *tree-based ensemble* seperti *Gradient Boosting* dan jaringan saraf tiruan seperti *Multi-Layer Perceptron* (MLP) mampu memodelkan hubungan non-linear antar parameter kimia air secara efektif [11], [14], [15].

Meskipun demikian, evaluasi kritis terhadap literatur klasifikasi kelayakan air minum mengungkapkan tiga celah metodologis utama. Pertama, mayoritas penelitian terdahulu bertumpu pada dataset publik berukuran relatif kecil (3.276 sampel) [11], [16], [17], yang membatasi daya generalisasi model, khususnya bagi arsitektur jaringan saraf seperti MLP yang memerlukan volume data besar. Kedua, data kualitas air di dunia nyata kerap mengalami ketimpangan kelas (*class imbalance*) yang tajam, di mana sampel air layak minum jauh lebih sedikit dibandingkan sampel tidak layak minum. Teknik *Synthetic Minority Over-sampling Technique* (SMOTE) [2] sering diterapkan secara otomatis tanpa pengujian ablasi terkontrol, padahal studi mutakhir menunjukkan bahwa SMOTE tidak selalu meningkatkan kinerja pengklasifikasi kuat berbasis *gradient boosting* pada data tabular berukuran besar [18]. Selain itu, penerapan imputasi, standardisasi, atau SMOTE sebelum pemisahan data masih kerap ditemukan pada studi praktis, yang menimbulkan kebocoran data (*data leakage*) dan estimasi performa yang bias. Ketiga, banyak penelitian hanya membandingkan nilai akurasi atau *F1-Score* secara deskriptif tanpa membuktikan apakah perbedaan performa antar algoritma benar-benar signifikan secara statistik melalui uji hipotesis berpasangan seperti uji McNemar [4], [6].

Berdasarkan permasalahan dan celah tersebut, penelitian ini melakukan studi komparatif terkontrol antara *Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) pada dataset publik kualitas air minum berskala besar (100.000 observasi dengan rasio ketimpangan kelas 12,13 : 1). Penelitian menggunakan desain eksperimen $2 \times 2$ (tanpa SMOTE vs. dengan SMOTE) disertai *baseline* `DummyClassifier`, pencegahan *data leakage* secara ketat, uji signifikansi McNemar dengan koreksi *Holm–Bonferroni* [5], serta analisis *Permutation Feature Importance* [9], [10] untuk mengidentifikasi parameter kimia air paling menentukan berdasarkan standar WHO.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah penelitian ini adalah:
1. Bagaimana performa klasifikasi *Gradient Boosting* (`HistGradientBoostingClassifier`) dan *Multi-Layer Perceptron* (`MLPClassifier`) dalam memprediksi kelayakan kualitas air minum dibandingkan *baseline* kelas mayoritas (`DummyClassifier`) pada dataset berskala besar yang tidak seimbang?
2. Bagaimana pengaruh penerapan SMOTE pada data latih (Skenario B) dibandingkan tanpa SMOTE (Skenario A) terhadap metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *ROC-AUC* pada masing-masing algoritma?
3. Algoritma manakah yang menghasilkan kinerja lebih unggul antara *Gradient Boosting* dan *Multi-Layer Perceptron*, dan apakah perbedaan prediksi antar model tersebut signifikan secara statistik berdasarkan uji McNemar dengan koreksi *Holm–Bonferroni* pada $\alpha = 0,05$?
4. Parameter fisik-kimia air manakah yang paling dominan berkontribusi terhadap klasifikasi kelayakan air minum berdasarkan analisis *Permutation Feature Importance*, dan bagaimana keterkaitannya dengan pedoman kualitas air minum WHO?

### 1.3 Tujuan Penelitian

Tujuan dari penelitian ini adalah:
1. Membangun dan mengevaluasi *pipeline* klasifikasi kelayakan kualitas air minum berbasis *Gradient Boosting* dan *Multi-Layer Perceptron* yang bebas *data leakage* pada dataset 100.000 observasi dibandingkan terhadap *baseline*.
2. Mengukur secara objektif dampak penanganan ketidakseimbangan kelas menggunakan SMOTE melalui uji ablasi terkontrol (Skenario A tanpa SMOTE vs. Skenario B dengan SMOTE).
3. Membandingkan kinerja *Gradient Boosting* dan *Multi-Layer Perceptron* secara adil pada pembagian data dan pra-pemrosesan yang identik, serta memvalidasi signifikansi perbedaan prediksi menggunakan uji McNemar dengan koreksi *Holm–Bonferroni*.
4. Mengidentifikasi parameter fisik-kimia air paling berpengaruh melalui *Permutation Feature Importance* dan menafsirkan maknanya sesuai acuan standar air minum WHO.

### 1.4 Hipotesis Penelitian

Pengujian hipotesis dilakukan menggunakan uji McNemar dua sisi dengan koreksi *Holm–Bonferroni* pada tingkat signifikansi $\alpha = 0,05$. Rincian hipotesis nol ($H_0$) dan hipotesis alternatif ($H_1$) disajikan pada Tabel 1.1.

**Tabel 1.1. Hipotesis Penelitian**

| No | Fokus Pengujian | $H_0$ (Hipotesis Nol) | $H_1$ (Hipotesis Alternatif) |
|---|---|---|---|
| 1 | Model vs. *Baseline* | Proporsi kesalahan klasifikasi model *Gradient Boosting* maupun MLP tidak berbeda secara signifikan dari *baseline* `DummyClassifier`. | Proporsi kesalahan klasifikasi model *Gradient Boosting* dan MLP berbeda secara signifikan (lebih akurat) dibandingkan *baseline* `DummyClassifier`. |
| 2 | Efek SMOTE (Skenario A vs. B) | Penerapan SMOTE pada data latih (Skenario B) tidak memberikan perbedaan proporsi kesalahan klasifikasi yang signifikan dibandingkan tanpa SMOTE (Skenario A) pada model yang sama. | Penerapan SMOTE pada data latih (Skenario B) menghasilkan perbedaan proporsi kesalahan klasifikasi yang signifikan dibandingkan tanpa SMOTE (Skenario A). |
| 3 | *Gradient Boosting* vs. MLP | Tidak terdapat perbedaan proporsi kesalahan klasifikasi yang signifikan antara *Gradient Boosting* dan *Multi-Layer Perceptron* pada skenario yang sama. | Terdapat perbedaan proporsi kesalahan klasifikasi yang signifikan antara *Gradient Boosting* dan *Multi-Layer Perceptron* (salah satu model lebih unggul). |

Baik hasil yang menolak maupun yang gagal menolak $H_0$ akan dilaporkan secara transparan sebagai temuan ilmiah yang sah.

### 1.5 Batasan Masalah

1. Dataset yang digunakan adalah dataset tabular publik kualitas air minum (`Watera.csv`, Kaggle `developerghost/water-potability`) berjumlah 100.000 observasi dengan 9 parameter fisik-kimia numerik dan 1 target klasifikasi biner (`potability`: `0` = Tidak Layak Minum, `1` = Layak Minum).
2. Parameter biologis/mikrobiologis (seperti bakteri *E. coli* atau koliform total) serta logam berat spesifik (seperti arsenik atau timbal) tidak tercakup karena tidak tersedia dalam skema fitur dataset.
3. Algoritma yang dibandingkan dibatasi pada `HistGradientBoostingClassifier` (mewakili rumpun *Gradient Boosting*), `MLPClassifier` (mewakili *deep/neural tabular classifier* 2 *hidden layer*), dan `DummyClassifier` sebagai *baseline*.
4. Metode penyeimbangan kelas dibatasi pada SMOTE standar pada data latih (*Train Set*); varian *undersampling* atau *cost-sensitive learning* berada di luar cakupan eksperimen utama.
5. Validasi dilakukan secara *hold-out* terstratifikasi (70% latih, 15% validasi, 15% uji) dengan *random seed* tetap (`random_state=42`); integrasi sensor IoT waktu nyata berada di luar lingkup penelitian ini.

### 1.6 Manfaat Penelitian

- **Manfaat Akademik:** Menyediakan kerangka eksperimen klasifikasi kelayakan air minum berskala besar ($\ge 10.000$ baris) yang bebas *data leakage*, dapat direproduksi sepenuhnya, dan dilengkapi uji signifikansi McNemar–Holm serta analisis kritis terhadap efektivitas SMOTE pada model berbasis pohon vs. jaringan saraf.
- **Manfaat Praktis:** Memberikan rekomendasi empiris bagi pengembang sistem pemantauan kualitas air dan instansi penyedia air minum mengenai pemilihan algoritma terbaik, efisiensi waktu komputasi, serta prioritas sensor parameter fisik-kimia yang paling menentukan kelayakan air konsumsi.

### 1.7 Sistematika Penulisan

Proposal ini terdiri atas tiga bab. **Bab I Pendahuluan** menguraikan latar belakang, rumusan masalah, tujuan, hipotesis, batasan masalah, manfaat, dan sistematika penulisan. **Bab II Tinjauan Pustaka** membahas standar kualitas air minum WHO, penanganan ketidakseimbangan kelas dengan SMOTE, algoritma *Gradient Boosting*, *Multi-Layer Perceptron*, serta tinjauan penelitian terdahulu dan celah riset. **Bab III Metodologi Penelitian** menjelaskan desain eksperimen $2 \times 2$, spesifikasi dataset, pencegahan *data leakage*, konfigurasi model, metrik evaluasi, uji McNemar, hasil uji kelayakan *pipeline*, alat, jadwal, serta risiko dan mitigasinya.

---

## BAB II TINJAUAN PUSTAKA

### 2.1 Standar Parameter Fisik-Kimia Kualitas Air Minum (WHO)

*World Health Organization* (WHO) dalam *Guidelines for Drinking-Water Quality* (Edisi ke-4 dengan Adendum Pertama dan Kedua) [1] menetapkan pedoman nilai ambang batas parameter fisik dan kimia agar air aman dikonsumsi tanpa menimbulkan risiko kesehatan jangka pendek maupun jangka panjang. Sembilan parameter utama yang diukur dalam dataset penelitian ini dirangkum pada Tabel 2.1.

**Tabel 2.1. Parameter Fisik-Kimia Kualitas Air Minum dan Acuan Standar WHO [1]**

| No | Parameter | Satuan | Acuan WHO / Batas Aman | Dampak Jika Melampaui Batas |
|---|---|---|---|---|
| 1 | `ph` (Derajat Keasaman) | skala 0–14 | 6,5 – 8,5 | Korosi pipa (asam) atau kerak & efektivitas disinfeksi menurun (basa) |
| 2 | `hardness` (Kesadahan) | mg/L $\text{CaCO}_3$ | $\le 500$ mg/L | Pembentukan kerak mineral dan penurunan kualitas estetika air |
| 3 | `tds` (*Total Dissolved Solids*) | ppm (mg/L) | $\le 1.000$ mg/L (ideal $\le 600$) | Rasa asin/pahit, indikasi tingginya garam & mineral terlarut |
| 4 | `chlorine` (Klorin) | ppm (mg/L) | $\le 5$ mg/L (ideal $\le 4$) | Iritasi mukosa, bau menyengat, dan pemicu produk samping disinfeksi |
| 5 | `sulfate` (Sulfat) | mg/L | $\le 250$ mg/L | Efek pencahar (*laxative*) dan korosi sistem distribusi air |
| 6 | `conductivity` (Konduktivitas) | $\mu\text{S/cm}$ | $\le 400\ \mu\text{S/cm}$ | Indikator tingginya konsentrasi ion terlarut/salinitas |
| 7 | `organic_carbon` (TOC) | ppm (mg/L) | $\le 2$–4 mg/L (air olahan) | Prekursor terbentuknya senyawa karsinogenik saat klorinasi |
| 8 | `trihalomethanes` (THM) | $\mu\text{g/L}$ | $\le 80\ \mu\text{g/L}$ | Produk samping disinfeksi yang berpotensi karsinogenik |
| 9 | `turbidity` (Kekeruhan) | NTU | $\le 5$ NTU (ideal $\le 1$) | Melindungi mikroorganisme patogen dari proses disinfeksi |

### 2.2 Penanganan *Imbalanced Data* dengan SMOTE

Ketimpangan kelas (*class imbalance*) terjadi ketika distribusi sampel antar kelas sangat timpang, sehingga model klasifikasi konvensional cenderung memaksimalkan akurasi keseluruhan dengan memprediksi kelas mayoritas saja dan gagal mengenali kelas minoritas. *Synthetic Minority Over-sampling Technique* (SMOTE) yang diperkenalkan oleh Chawla dkk. [2] mengatasi masalah ini dengan membentuk sampel sintetis kelas minoritas melalui interpolasi linear antara suatu sampel minoritas $x_i$ dengan salah satu dari $k$-tetangga terdekatnya (*k-nearest neighbors*) $x_{zi}$ di ruang fitur:

$$x_{\text{baru}} = x_i + \lambda \cdot (x_{zi} - x_i), \quad \lambda \sim \mathcal{U}(0, 1)$$

Dalam praktik *machine learning* yang benar, SMOTE **wajib diterapkan hanya pada data latih** setelah proses pemisahan data; menerapkannya sebelum *split* akan menyebarkan sampel sintetis hasil interpolasi ke data uji sehingga menimbulkan *data leakage*. Selain itu, penelitian Elor dan Averbuch-Elor [18] menunjukkan bahwa pada pengklasifikasi kuat seperti *Gradient Boosting* dengan volume data besar, *oversampling* dengan SMOTE tidak selalu meningkatkan kinerja dan dapat menambah derau pada batas keputusan (*decision boundary*), sehingga pengujian ablasi (tanpa vs. dengan SMOTE) sangat diperlukan.

### 2.3 Algoritma *Gradient Boosting*

*Gradient Boosting* [3] adalah metode *ensemble* yang membangun rangkaian pohon keputusan (*decision trees*) secara sekuensial (*additive modeling*), di mana setiap pohon baru dilatih untuk meminimalkan gradien negatif (*pseudo-residuals*) dari fungsi kerugian (*loss function*) model sebelumnya:

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

dengan $\eta$ adalah *learning rate* dan $h_m(x)$ adalah pohon regresi ke-$m$ yang memprediksi gradien negatif *log-loss* untuk klasifikasi biner. Pada penelitian ini digunakan `HistGradientBoostingClassifier` dari `scikit-learn` [19], yang mengadopsi teknik *binning* histogram (serupa LightGBM) sehingga mempercepat pelatihan secara drastis pada dataset berkapasitas $\ge 10.000$ baris, mendukung regularisasi $L_2$, serta menyediakan mekanisme *early stopping* otomatis. Grinsztajn dkk. [15] membuktikan secara empiris pada 45 dataset bahwa model berbasis pohon seperti *Gradient Boosting* cenderung mengungguli *deep learning* pada data tabular karena mampu mempelajari batas keputusan tak mulus (*irregular / axis-aligned thresholds*) secara alami—karakteristik yang sangat sesuai dengan aturan ambang batas parameter kimia air.

### 2.4 *Multi-Layer Perceptron* (MLP)

*Multi-Layer Perceptron* (MLP) adalah arsitektur jaringan saraf tiruan *feedforward* yang terdiri atas lapisan masukan (*input layer*), satu atau lebih lapisan tersembunyi (*hidden layers*), dan lapisan keluaran (*output layer*) [7]. Setiap neuron pada lapisan tersembunyi menghitung kombinasi linear masukan diikuti fungsi aktivasi non-linear *Rectified Linear Unit* ($\text{ReLU}(z) = \max(0, z)$):

$$h^{(l)} = \text{ReLU}\!\left(W^{(l)} h^{(l-1)} + b^{(l)}\right)$$

Pelatihan bobot dilakukan melalui propagasi balik (*backpropagation*) dengan algoritma optimasi *Adaptive Moment Estimation* (Adam) [8] yang menggabungkan estimasi momen pertama dan kedua gradien untuk mempercepat konvergensi. Untuk klasifikasi biner, lapisan keluaran menggunakan fungsi aktivasi sigmoid yang menghasilkan probabilitas kelas positif, disertai mekanisme *early stopping* dan regularisasi $L_2$ untuk mencegah *overfitting*. Karena MLP sensitif terhadap skala fitur, normalisasi menggunakan `StandardScaler` menjadi prasyarat mutlak.

### 2.5 Tinjauan Penelitian Terdahulu dan *Research Gap*

Sejumlah penelitian telah menerapkan *machine learning* untuk klasifikasi kualitas air minum, sebagaimana dirangkum pada Tabel 2.2.

**Tabel 2.2. Ringkasan Tinjauan Penelitian Terdahulu**

| Peneliti (Tahun) | Dataset & Ukuran | Metode / Model | Penanganan Imbalance | Uji Statistik | Temuan Utama |
|---|---|---|---|---|---|
| Ahmed dkk. [12] (2019) | Data kualitas air sungai (663 sampel) | GB, MLP, RF, SVM | Tidak | Tidak | *Gradient Boosting* dan MLP unggul pada prediksi indeks & kelas kualitas air. |
| Chen dkk. [14] (2020) | Data kualitas air permukaan Tiongkok (33.612 sampel) | DT, RF, Deep Cascade Forest, MLP | Tidak | Tidak | Model berbasis pohon lebih stabil pada data berskala besar dan identifikasi parameter kunci. |
| Patel dkk. [11] (2022) | Kaggle Water Potability (3.276 sampel) | RF, GB, SVM, DT + LIME | SMOTE | Tidak | SMOTE meningkatkan *recall* kelas minoritas; GB dan RF unggul. |
| Karthick dkk. [16] (2024) | Kaggle Water Quality (~8.000 sampel) | XGBoost, CatBoost, RF | SMOTE + Yeo-Johnson | Tidak | Kombinasi *boosting* dan augmentasi data menghasilkan kinerja tertinggi. |
| Stepanova dkk. [17] (2024) | Kaggle Water Potability (3.276 sampel) | RF, LR, Ensemble | SMOTE | Tidak | SMOTE efektif mengurangi bias kelas mayoritas pada dataset kecil. |
| **Penelitian ini (2026)** | **Kaggle Watera.csv (100.000 sampel)** | **HistGradientBoosting vs. MLP + Dummy** | **Desain 2×2 (Tanpa vs. Dengan SMOTE, anti-leakage)** | **McNemar + Holm–Bonferroni ($\alpha = 0,05$)** | **Evaluasi komparatif terkontrol berskala besar + *Permutation Feature Importance* (WHO).** |

Dari pemetaan literatur di atas, teridentifikasi empat celah penelitian (*research gap*): **(G1) Skala Data** — mayoritas studi klasifikasi *water potability* masih menggunakan dataset 3.276 baris; **(G2) Evaluasi Terkontrol SMOTE** — sedikit studi yang membandingkan efek SMOTE secara faktorial ($2 \times 2$) pada model *tree-based* vs. *neural network* dengan pencegahan *data leakage* yang ketat; **(G3) Validasi Statistik Formal** — perbandingan model umumnya berhenti pada angka metrik tanpa uji signifikansi McNemar dan koreksi *multiple testing*; serta **(G4) Interpretabilitas Domain** — keterkaitan kuantitatif *Permutation Feature Importance* pada data skala besar dengan standar kimia air WHO masih perlu diperdalam.

---

## BAB III METODOLOGI PENELITIAN

### 3.1 Desain Penelitian ($2 \times 2$ + *Baseline*)

Penelitian ini merupakan studi eksperimental kuantitatif dengan desain faktorial $2 \times 2$: dua jenis algoritma (*Gradient Boosting* dan *Multi-Layer Perceptron*) $\times$ dua skenario penanganan ketimpangan kelas (Skenario A tanpa SMOTE dan Skenario B dengan SMOTE pada data latih), ditambah satu model *baseline* `DummyClassifier` (`strategy='most_frequent'`). Rancangan eksperimen dirangkum pada Tabel 3.1 dan alur penelitian secara menyeluruh ditunjukkan pada Gambar 3.1.

**Tabel 3.1. Rancangan Eksperimen $2 \times 2$ dan *Baseline***

| Kode Model | Algoritma | Skenario Data Latih | Jumlah Baris Train |
|---|---|---|---|
| Baseline | `DummyClassifier(most_frequent)` | Skenario A (Asli) | 70.000 |
| GB-A | `HistGradientBoostingClassifier` | Skenario A (Tanpa SMOTE) | 70.000 |
| MLP-A | `MLPClassifier` (2 *hidden layer*) | Skenario A (Tanpa SMOTE) | 70.000 |
| GB-B | `HistGradientBoostingClassifier` | Skenario B (Dengan SMOTE) | 129.338 |
| MLP-B | `MLPClassifier` (2 *hidden layer*) | Skenario B (Dengan SMOTE) | 129.338 |

![Alur Penelitian](../04-Results/fig0_research_workflow.png)
*Gambar 3.1. Diagram Alur Metodologi Penelitian Anti-Data Leakage.*

### 3.2 Spesifikasi dan Audit Dataset

Dataset publik diperoleh dari Kaggle (`developerghost/water-potability`, file `Watera.csv`) [20] dan disimpan pada `02-Dataset/water_quality_raw.csv`. Hasil audit kualitas data otomatis melalui `03-Code/01_eda_preprocessing.py` disajikan pada Tabel 3.2.

**Tabel 3.2. Ringkasan Audit Dataset Kualitas Air Minum**

| Atribut Audit | Nilai |
|---|---|
| Sumber Publik | Kaggle — `developerghost/water-potability` (`Watera.csv`) [20] |
| Total Baris | **100.000 observasi** (memenuhi syarat $\ge 10.000$ baris) |
| Jumlah Fitur Prediktor | 9 parameter numerik (`ph`, `hardness`, `tds`, `chlorine`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, `turbidity`) |
| Variabel Target | `potability` (`0` = Tidak Layak Minum, `1` = Layak Minum) |
| Duplikat Eksak | 0 baris (0,00%) |
| *Missing Values* | 7.916 sel (`ph`: 3.121 / 3,12%; `tds`: 2.384 / 2,38%; `conductivity`: 1.598 / 1,60%; `sulfate`: 813 / 0,81%) |
| Distribusi Kelas | Kelas `0`: 92.384 (92,38%) \| Kelas `1`: 7.616 (7,62%) |
| Rasio Ketimpangan Kelas | **12,13 : 1** |

### 3.3 Pembagian Data dan Alur Pra-pemrosesan Anti-*Data Leakage*

Untuk menjamin validitas evaluasi dan mencegah kebocoran informasi dari data validasi maupun data uji, seluruh tahapan mengikuti urutan ketat dengan *random seed* tetap (`random_state=42`):
1. **Stratified Split (70% / 15% / 15%):** Dataset dibagi secara terstratifikasi menjadi 70.000 baris Train Set, 15.000 baris Validation Set, dan 15.000 baris Test Set agar proporsi kelas minoritas (~7,62%) identik di seluruh partisi (Tabel 3.3).
2. **Imputasi Median (*Fit* hanya pada Train Set):** `SimpleImputer(strategy='median')` di-*fit* hanya pada Train Set, lalu digunakan untuk mentransformasi Train, Validation, dan Test Set.
3. **Standardisasi Fitur (*Fit* hanya pada Train Set):** `StandardScaler()` di-*fit* hanya pada Train Set hasil imputasi ($z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$), lalu diterapkan pada seluruh partisi.
4. **SMOTE (*Fit* hanya pada Train Set untuk Skenario B):** `SMOTE(random_state=42)` [2], [21] hanya diterapkan pada Train Set terstandardisasi sehingga jumlah sampel latih seimbang (64.669 : 64.669 = 129.338 baris), sedangkan Validation Set dan Test Set dipertahankan pada distribusi asli.

**Tabel 3.3. Pembagian Data (*Stratified Split* 70% / 15% / 15%) dan Efek SMOTE**

| Partisi Data | Jumlah Total | Kelas 0 (Tidak Layak) | Kelas 1 (Layak Minum) | Proporsi Kelas 1 |
|---|---:|---:|---:|---:|
| Train Set — Skenario A (70%) | 70.000 | 64.669 | 5.331 | 7,62% |
| Train Set — Skenario B (+ SMOTE) | 129.338 | 64.669 | 64.669 | 50,00% |
| Validation Set (15%, Asli) | 15.000 | 13.857 | 1.143 | 7,62% |
| Test Set (15%, Asli) | 15.000 | 13.858 | 1.142 | 7,61% |

![Distribusi Kelas](../04-Results/fig1_class_distribution.png)
*Gambar 3.2. Distribusi Kelas Dataset Keseluruhan dan Efek SMOTE pada Data Latih.*

### 3.4 Konfigurasi Model dan Hyperparameter

Konfigurasi hyperparameter tiap model disusun secara konsisten pada kedua skenario agar perbandingan antar algoritma dan efek SMOTE berlangsung adil (Tabel 3.4).

**Tabel 3.4. Konfigurasi Hyperparameter Model**

| Model | Implementasi (`scikit-learn`) | Konfigurasi Hyperparameter |
|---|---|---|
| Baseline | `DummyClassifier` | `strategy='most_frequent'` |
| Gradient Boosting (GB-A, GB-B) | `HistGradientBoostingClassifier` | `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=1.0`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=15`, `random_state=42` |
| Multi-Layer Perceptron (MLP-A, MLP-B) | `MLPClassifier` | `hidden_layer_sizes=(128, 64)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `batch_size=256`, `learning_rate_init=1e-3`, `max_iter=200`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=15`, `random_state=42` |

### 3.5 Metrik Evaluasi, Uji McNemar, dan *Permutation Feature Importance*

Evaluasi pada Test Set ($n = 15.000$) menggunakan lima metrik utama:
- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$
- **Precision:** $\frac{TP}{TP + FP}$
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$
- **F1-Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **ROC-AUC:** Luas di bawah kurva *Receiver Operating Characteristic* (*True Positive Rate* vs. *False Positive Rate*).

Untuk menguji signifikansi perbedaan prediksi antar model pada Test Set yang identik, digunakan **Uji McNemar** [4], [6] dengan koreksi kontinuitas Edwards pada matriks kontingensi $2 \times 2$ pasangan diskordan ($n_{10}$: model 1 benar & model 2 salah; $n_{01}$: model 1 salah & model 2 benar):

$$\chi^2_{\text{McNemar}} = \frac{(|n_{10} - n_{01}| - 1)^2}{n_{10} + n_{01}}$$

Karena dilakukan $m = 8$ perbandingan berpasangan secara simultan (Tabel 3.5), seluruh nilai-$p$ dikoreksi menggunakan prosedur **Holm–Bonferroni** [5] pada tingkat signifikansi $\alpha = 0,05$ guna mengendalikan *Family-Wise Error Rate* (FWER).

**Tabel 3.5. Daftar Delapan Perbandingan Berpasangan pada Uji McNemar**

| No | Pasangan Model | Tujuan Pengujian |
|---|---|---|
| 1–4 | GB-A, MLP-A, GB-B, MLP-B vs. Baseline | Membuktikan model ML lebih baik dari tebakan mayoritas |
| 5 | GB-B (SMOTE) vs. GB-A (Tanpa SMOTE) | Mengukur efek SMOTE pada *Gradient Boosting* |
| 6 | MLP-B (SMOTE) vs. MLP-A (Tanpa SMOTE) | Mengukur efek SMOTE pada *Multi-Layer Perceptron* |
| 7 | GB-A vs. MLP-A | Membandingkan GB vs. MLP pada Skenario A |
| 8 | GB-B vs. MLP-B | Membandingkan GB vs. MLP pada Skenario B |

Analisis interpretabilitas dilakukan dengan **Permutation Feature Importance** [9], [10] pada model terbaik (dipilih berdasarkan *F1-Score* tertinggi pada Validation Set) dengan 15 kali pengulangan permutasi (`n_repeats=15`) menggunakan metrik penurunan *F1-Score* dan *ROC-AUC* pada Test Set.

### 3.6 Hasil Uji Kelayakan Pipeline (*Pilot Run*)

*Pipeline* eksperimen telah diuji secara menyeluruh pada 100.000 observasi (`03-Code/01_eda_preprocessing.py`, `02_train_evaluate.py`, dan `03_statistical_tests_plots.py`). Seluruh proses berjalan tanpa kesalahan dan tanpa kebocoran data, ditunjukkan oleh konsistensi kinerja antara Validation Set dan Test Set: pada Test Set ($n = 15.000$), *baseline* memperoleh *Accuracy* 92,39% tetapi *F1-Score* 0,0000; **GB-A (Tanpa SMOTE)** mencapai *F1-Score* tertinggi sebesar **0,9750** (*Accuracy* 99,61%, *ROC-AUC* 0,9998), diikuti **GB-B (Dengan SMOTE)** (*F1-Score* 0,9651), **MLP-B (Dengan SMOTE)** (*F1-Score* 0,9213), dan **MLP-A (Tanpa SMOTE)** (*F1-Score* 0,9168). Analisis kuantitatif lengkap beserta uji McNemar dan *Permutation Feature Importance* disajikan secara rinci pada naskah publikasi (`05-Paper-IEEE/`).

### 3.7 Alat dan Lingkungan Penelitian

- **Bahasa & Pustaka:** Python 3.11, `pandas` 2.3.0, `numpy` 2.3.0, `scikit-learn` 1.7.0 [19], `imbalanced-learn` [21], `statsmodels`, `matplotlib` 3.10.3, `seaborn`.
- **Struktur Reproduksibilitas:** Seluruh skrip modular tersimpan di `03-Code/`, dataset di `02-Dataset/`, hasil tabel dan grafik 300 DPI di `04-Results/`, serta naskah proposal dan paper IEEE di `01-Proposal/` dan `05-Paper-IEEE/`.

### 3.8 Jadwal Penelitian (Minggu 9–16)

**Tabel 3.6. Jadwal Penelitian (Minggu 9–16)**

| Minggu | Kegiatan Utama | Luaran (*Deliverables*) |
|---|---|---|
| 9 | Pencarian, pengunduhan, dan audit kualitas dataset $\ge 10.000$ baris | `water_quality_raw.csv`, `02-Dataset/README.md` |
| 10 | Implementasi *stratified split* 70/15/15 dan *pipeline* pra-pemrosesan anti-*leakage* | `01_eda_preprocessing.py`, `fig1_class_distribution.png` |
| 11 | Pelatihan desain eksperimen $2 \times 2$ (GB & MLP, tanpa/dengan SMOTE) + *baseline* | `02_train_evaluate.py`, `results_metrics.csv` |
| 12 | Uji McNemar + koreksi Holm–Bonferroni, *Permutation Feature Importance*, grafik 300 DPI | `03_statistical_tests_plots.py`, `mcnemar_results.csv`, `fig2–fig4` |
| 13 | Presentasi 1: Latar belakang, *research gap*, metodologi, dan audit dataset | Proposal Penelitian (`01-Proposal/`) |
| 14 | Presentasi 2: Hasil eksperimen utama dan validasi uji signifikansi McNemar | Laporan hasil eksperimen (`04-Results/`) |
| 15 | Presentasi 3: Pembahasan interaksi SMOTE–algoritma dan analisis standar WHO | Revisi draft artikel ilmiah |
| 16 | Presentasi final dan penyerahan draft paper jurnal berformat IEEE | `Paper_IEEE_Water_Potability.md/.tex/.docx` |

### 3.9 Risiko dan Mitigasi

**Tabel 3.7. Risiko Penelitian dan Strategi Mitigasinya**

| Risiko | Dampak | Strategi Mitigasi |
|---|---|---|
| Kebocoran data (*data leakage*) | Metrik evaluasi terlalu optimistis dan tidak valid | *Stratified split* dilakukan paling awal; *imputer*, *scaler*, dan SMOTE di-*fit* ketat hanya pada Train Set. |
| Akurasi semu akibat *class imbalance* (92,38% vs. 7,62%) | Model tampak akurat padahal gagal mendeteksi air layak minum | Menggunakan *baseline* `DummyClassifier`, memprioritaskan *F1-Score*, *Precision*, *Recall*, *ROC-AUC*, dan *Confusion Matrix*. |
| Inflasi galat tipe I pada pengujian berulang | Kesimpulan signifikansi palsu antar pasangan model | Menerapkan koreksi *Holm–Bonferroni* pada seluruh 8 uji McNemar ($\alpha = 0,05$). |
| Konvergensi lambat / *overfitting* pada MLP | Waktu latih lama dan generalisasi menurun | Normalisasi `StandardScaler`, optimizer Adam, regularisasi $L_2$, serta *early stopping* (`n_iter_no_change=15`). |
| Keterbatasan generalisasi ke parameter biologis | Model tidak menilai kontaminasi mikroba (*E. coli*) | Menyatakan batasan secara eksplisit dan merekomendasikan integrasi sensor mikrobiologis pada riset lanjutan. |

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
